use std::{
    ffi::{c_char, c_void},
    ptr::NonNull,
    sync::{Arc, Mutex},
};

use onnx_runtime_ep_api::{EpError, Kernel, Result, TensorMut, TensorView};
use onnx_runtime_ir::{
    DataType, Node, Shape, linear_classifier as classifier, linear_regressor as regressor,
    svm_classifier as svm_class, svm_regressor as svm,
};

use super::{
    Backend, DeviceGraph, diagnostic,
    word_buffer::{WordInput, with_word_output},
};

pub(super) type Compile = unsafe extern "C" fn(
    i32,
    i32,
    i32,
    i32,
    i32,
    *const f32,
    *const f32,
    *mut c_char,
    usize,
) -> *mut c_void;

pub(super) type CompileClassifier = unsafe extern "C" fn(
    i32,
    i32,
    i32,
    i32,
    i32,
    *const f32,
    *const f32,
    *const i64,
    *mut c_char,
    usize,
) -> *mut c_void;

pub(super) type CompileSvm = unsafe extern "C" fn(
    *const i32,
    *const f32,
    *const f32,
    *const f32,
    f32,
    *mut c_char,
    usize,
) -> *mut c_void;

pub(super) type CompileSvmClassifier = unsafe extern "C" fn(
    *const i32,
    *const f32,
    *const f32,
    *const f32,
    *const i32,
    *const i64,
    *const f32,
    *const f32,
    *mut c_char,
    usize,
) -> *mut c_void;

pub(super) fn matches(node: &Node, opset: u64) -> bool {
    node.domain == regressor::DOMAIN
        && matches!(
            node.op_type.as_str(),
            regressor::OP | classifier::OP | svm::OP | svm_class::OP
        )
        && opset >= 1
}

fn error(detail: impl std::fmt::Display) -> EpError {
    EpError::KernelFailed(format!("ML Drift ONNX-ML linear model: {detail}"))
}

struct ModelAttributes<'a> {
    coefficients: &'a [f32],
    intercepts: Option<&'a [f32]>,
    features: usize,
    targets: usize,
    labels: Option<&'a [i64]>,
    svm: Option<svm::Attributes<'a>>,
    svm_classifier: Option<svm_class::Attributes<'a>>,
    transform: regressor::Transform,
}

impl<'a> ModelAttributes<'a> {
    fn parse(node: &'a Node) -> Result<Self> {
        let model = if node.op_type == classifier::OP {
            let attrs = classifier::Attributes::parse(node).map_err(error)?;
            let classifier::Labels::Ints(labels) = attrs.labels else {
                return Err(error(
                    "LinearClassifier requires numeric INT64 class labels",
                ));
            };
            if !cfg!(target_endian = "little") {
                return Err(error(
                    "LinearClassifier labels require a little-endian device host",
                ));
            }
            let (Some(intercepts), Some(features)) = (attrs.intercepts, attrs.features) else {
                return Err(error("LinearClassifier requires one intercept per score"));
            };
            Self {
                coefficients: attrs.coefficients,
                intercepts: Some(intercepts),
                features,
                targets: intercepts.len(),
                labels: Some(labels),
                svm: None,
                svm_classifier: None,
                transform: attrs.transform,
            }
        } else if node.op_type == svm_class::OP {
            let attrs = svm_class::Attributes::parse(node).map_err(error)?;
            let classifier::Labels::Ints(labels) = attrs.labels else {
                return Err(error("SVMClassifier requires numeric INT64 class labels"));
            };
            if !cfg!(target_endian = "little")
                || attrs.supports > LIMIT
                || attrs.support_vectors.len() > LIMIT
                || attrs.score_count > LIMIT
                || (attrs.supports > 0 && attrs.score_count > LIMIT / 4)
            {
                return Err(error(
                    "SVMClassifier geometry exceeds GPU limits or host is not little-endian",
                ));
            }
            Self {
                coefficients: attrs.coefficients,
                intercepts: None,
                features: attrs.features,
                targets: labels.len(),
                labels: Some(labels),
                transform: attrs.transform,
                svm: None,
                svm_classifier: Some(attrs),
            }
        } else if node.op_type == svm::OP {
            let attrs = svm::Attributes::parse(node).map_err(error)?;
            if attrs.supports > LIMIT || attrs.support_vectors.len() > LIMIT {
                return Err(error(
                    "SVMRegressor support vectors exceed GPU indexing capacity",
                ));
            }
            Self {
                coefficients: attrs.coefficients,
                intercepts: None,
                features: attrs.features,
                targets: 1,
                labels: None,
                transform: attrs.transform,
                svm: Some(attrs),
                svm_classifier: None,
            }
        } else {
            let attrs = regressor::Attributes::parse(node).map_err(error)?;
            Self {
                coefficients: attrs.coefficients,
                intercepts: attrs.intercepts,
                features: attrs.features,
                targets: attrs.targets,
                labels: None,
                transform: attrs.transform,
                svm: None,
                svm_classifier: None,
            }
        };
        if model.targets > LIMIT
            || model.coefficients.len() > LIMIT
            || model.labels.is_some_and(|labels| labels.len() > LIMIT / 4)
        {
            return Err(error(
                "model coefficients or target count exceed GPU indexing capacity",
            ));
        }
        Ok(model)
    }

    fn width(&self) -> usize {
        self.svm_classifier.as_ref().map_or_else(
            || self.labels.map_or(self.targets, <[i64]>::len),
            |model| model.score_count,
        )
    }
}

fn storage(dtype: DataType) -> Result<i32> {
    match dtype {
        DataType::Float32 => Ok(0),
        DataType::Int32 => Ok(1),
        DataType::Int64 if cfg!(target_endian = "little") => Ok(2),
        _ => Err(error(format_args!(
            "requires FP32, INT32, or INT64 input, got {dtype:?}"
        ))),
    }
}

const LIMIT: usize = (i32::MAX - 3) as usize;

pub(super) fn admit(node: &Node, shapes: &[Shape], dtypes: &[DataType]) -> Result<()> {
    let attrs = ModelAttributes::parse(node)?;
    let ([shape], [dtype]) = (shapes, dtypes) else {
        return Err(error("requires one numeric input"));
    };
    let code = storage(*dtype)?;
    let (rows, features) = match shape.as_slice() {
        [features] => (Some(1), features),
        [rows, features] => (rows.as_static(), features),
        _ => {
            return Err(error(
                "requires rank-one [features] or rank-two [batch,features] input",
            ));
        }
    };
    if features.as_static().is_some_and(|n| n != attrs.features) {
        return Err(error(format_args!(
            "model requires {} feature values per row",
            attrs.features
        )));
    }
    if let Some(rows) = rows {
        validate_geometry(rows, attrs.features, attrs.width(), code)?;
        validate_labels(rows, attrs.labels.is_some())?;
        if let Some(svm) = attrs.svm_classifier.as_ref() {
            validate_geometry(rows, attrs.features, svm.supports, code)?;
        }
        if let Some(svm) = attrs.svm.as_ref() {
            validate_geometry(rows, attrs.features, svm.supports, code)?;
        }
    }
    Ok(())
}

fn validate_geometry(rows: usize, features: usize, targets: usize, storage: i32) -> Result<()> {
    let input_limit = if storage == 2 { LIMIT / 4 } else { LIMIT };
    if rows.checked_mul(features).is_none_or(|n| n > input_limit)
        || rows.checked_mul(targets).is_none_or(|n| n > LIMIT)
    {
        return Err(error(
            "input or output exceeds GPU indexing capacity; reduce batch size",
        ));
    }
    Ok(())
}

fn validate_labels(rows: usize, classifier: bool) -> Result<()> {
    if classifier && rows > LIMIT / 4 {
        return Err(error("label output exceeds GPU indexing capacity"));
    }
    Ok(())
}

pub(super) fn prepare(node: &Node, backend: Arc<Backend>) -> Result<Box<dyn Kernel>> {
    let attrs = ModelAttributes::parse(node)?;
    Ok(Box::new(LinearModel {
        coefficients: attrs.coefficients.to_vec(),
        intercepts: attrs.intercepts.map(<[f32]>::to_vec),
        features: attrs.features,
        targets: attrs.targets,
        labels: attrs.labels.map(<[i64]>::to_vec),
        svm_classifier: attrs
            .svm_classifier
            .as_ref()
            .map(|model| SvmClassifierModel {
                supports: model.supports,
                scores: model.score_count,
                vectors: model.support_vectors.to_vec(),
                counts: if model.supports != 0 {
                    model
                        .vectors_per_class
                        .iter()
                        .map(|&count| count as i32)
                        .collect()
                } else {
                    Vec::new()
                },
                rho: model.rho.to_vec(),
                kind: model.kind as i32,
                parameters: model.parameters,
                probability: model.probability,
            }),
        svm: attrs.svm.as_ref().map(|model| SvmModel {
            supports: model.supports,
            vectors: model.support_vectors.to_vec(),
            kind: model.kind as i32,
            parameters: model.parameters,
            rho: model.rho,
            one_class: model.one_class,
        }),
        transform: attrs.transform as i32,
        backend,
        cache: Mutex::new(None),
    }))
}

struct SvmModel {
    supports: usize,
    vectors: Vec<f32>,
    kind: i32,
    parameters: [f32; 3],
    rho: f32,
    one_class: bool,
}

struct SvmClassifierModel {
    supports: usize,
    scores: usize,
    vectors: Vec<f32>,
    counts: Vec<i32>,
    rho: Vec<f32>,
    kind: i32,
    parameters: [f32; 3],
    probability: Option<[f32; 2]>,
}

struct LinearModel {
    coefficients: Vec<f32>,
    intercepts: Option<Vec<f32>>,
    features: usize,
    targets: usize,
    labels: Option<Vec<i64>>,
    svm: Option<SvmModel>,
    svm_classifier: Option<SvmClassifierModel>,
    transform: i32,
    backend: Arc<Backend>,
    cache: Mutex<Option<((i32, i32), DeviceGraph)>>,
}

impl Kernel for LinearModel {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let [input] = inputs else {
            return Err(error("requires one numeric input"));
        };
        let (labels, output) = match outputs {
            [output] if self.labels.is_none() => (None, output),
            [labels, output] if self.labels.is_some() => (Some(labels), output),
            _ => return Err(error("bind the model's label and prediction outputs")),
        };
        let width = self.svm_classifier.as_ref().map_or_else(
            || self.labels.as_ref().map_or(self.targets, Vec::len),
            |model| model.scores,
        );
        let code = storage(input.dtype)?;
        let (rows, features) = match *input.shape {
            [features] => (1, features),
            [rows, features] => (rows, features),
            _ => {
                return Err(error(
                    "requires rank-one [features] or rank-two [batch,features] input",
                ));
            }
        };
        if features != self.features
            || output.shape != [rows, width]
            || output.dtype != DataType::Float32
            || input.is_absent()
            || output.is_absent()
            || !input.is_contiguous()
            || !input.device.is_host_accessible()
            || !output.is_contiguous()
            || !output.device.is_host_accessible()
        {
            return Err(error(format_args!(
                "bind a dense host input with {} feature values per row and FP32 output [{rows},{}]",
                self.features, width,
            )));
        }
        let count = input.validate()?;
        output.validate()?;
        validate_geometry(rows, features, width, code)?;
        if let Some(svm) = self.svm_classifier.as_ref() {
            validate_geometry(rows, features, svm.supports, code)?;
        }
        if let Some(svm) = self.svm.as_ref() {
            validate_geometry(rows, features, svm.supports, code)?;
        }
        validate_labels(rows, labels.is_some())?;
        if let Some(labels) = labels.as_ref() {
            if labels.shape != [rows]
                || labels.dtype != DataType::Int64
                || labels.is_absent()
                || !labels.is_contiguous()
                || !labels.device.is_host_accessible()
            {
                return Err(error(format_args!(
                    "bind contiguous host INT64 labels [{rows}]"
                )));
            }
            labels.validate()?;
        }
        if rows == 0 {
            return Ok(());
        }
        let bytes = if count == 0 {
            &[]
        } else {
            // SAFETY: validation established the full host byte extent.
            unsafe { std::slice::from_raw_parts(input.data_ptr::<u8>(), input.byte_size()) }
        };
        let source = WordInput::new(bytes);
        let key = (rows as i32, code);
        let mut error_buffer = [0; 1024];
        let mut cache = self
            .cache
            .lock()
            .map_err(|_| error("compiled graph lock was poisoned"))?;
        let graph = match cache.as_ref() {
            Some((cached, graph)) if *cached == key => graph,
            _ => {
                // SAFETY: dimensions and attribute arrays meet the native ABI.
                let handle = unsafe {
                    let intercepts = self
                        .intercepts
                        .as_ref()
                        .map_or(std::ptr::null(), |values| values.as_ptr());
                    if let (Some(svm), Some(labels)) =
                        (self.svm_classifier.as_ref(), self.labels.as_ref())
                    {
                        let geometry = [
                            key.0,
                            self.features as i32,
                            labels.len() as i32,
                            svm.supports as i32,
                            key.1,
                            self.transform,
                            svm.kind,
                        ];
                        (self.backend.compile_svm_classifier)(
                            geometry.as_ptr(),
                            self.coefficients.as_ptr(),
                            svm.vectors.as_ptr(),
                            svm.rho.as_ptr(),
                            svm.counts.as_ptr(),
                            labels.as_ptr(),
                            svm.parameters.as_ptr(),
                            svm.probability
                                .as_ref()
                                .map_or(std::ptr::null(), |v| v.as_ptr()),
                            error_buffer.as_mut_ptr(),
                            error_buffer.len(),
                        )
                    } else if let Some(svm) = self.svm.as_ref() {
                        let geometry = [
                            key.0,
                            self.features as i32,
                            svm.supports as i32,
                            key.1,
                            self.transform,
                            svm.kind,
                            i32::from(svm.one_class),
                        ];
                        (self.backend.compile_svm_regressor)(
                            geometry.as_ptr(),
                            self.coefficients.as_ptr(),
                            svm.vectors.as_ptr(),
                            svm.parameters.as_ptr(),
                            svm.rho,
                            error_buffer.as_mut_ptr(),
                            error_buffer.len(),
                        )
                    } else if let Some(labels) = self.labels.as_ref() {
                        (self.backend.compile_linear_classifier)(
                            key.0,
                            self.features as i32,
                            self.targets as i32,
                            key.1,
                            self.transform,
                            self.coefficients.as_ptr(),
                            intercepts,
                            labels.as_ptr(),
                            error_buffer.as_mut_ptr(),
                            error_buffer.len(),
                        )
                    } else {
                        (self.backend.compile_linear_regressor)(
                            key.0,
                            self.features as i32,
                            self.targets as i32,
                            key.1,
                            self.transform,
                            self.coefficients.as_ptr(),
                            intercepts,
                            error_buffer.as_mut_ptr(),
                            error_buffer.len(),
                        )
                    }
                };
                &cache
                    .insert((
                        key,
                        DeviceGraph {
                            handle: NonNull::new(handle).ok_or_else(|| {
                                diagnostic("compile ONNX-ML linear model", &error_buffer)
                            })?,
                            backend: Arc::clone(&self.backend),
                        },
                    ))
                    .1
            }
        };
        let mut run = |destinations: &[*mut c_void]| -> Result<()> {
            // SAFETY: all validated, contiguous buffers cover their compiled ports.
            let status = unsafe {
                (graph.backend.run)(
                    graph.handle.as_ptr(),
                    [source.as_ptr().cast()].as_ptr(),
                    destinations.as_ptr(),
                    error_buffer.as_mut_ptr(),
                    error_buffer.len(),
                )
            };
            if status == 0 {
                Ok(())
            } else {
                Err(diagnostic("execute ONNX-ML linear model", &error_buffer))
            }
        };
        let output_bytes = output.byte_size();
        // SAFETY: the output views are validated and their buffers are distinct.
        unsafe {
            with_word_output(output.data_ptr_mut::<u8>(), output_bytes, |destination| {
                if let Some(labels) = labels {
                    let bytes = labels.byte_size();
                    with_word_output(labels.data_ptr_mut::<u8>(), bytes, |label_destination| {
                        run(&[label_destination.cast(), destination.cast()])
                    })
                } else {
                    run(&[destination.cast()])
                }
            })
        }
    }
}
