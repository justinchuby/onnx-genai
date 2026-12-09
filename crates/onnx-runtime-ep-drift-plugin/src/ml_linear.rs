use std::{
    ffi::c_void,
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
    lowering_binary::{ElementwiseOperation as Binary, Operation as BinaryOperation},
    ml_preprocess::feature_input,
    region::builder::{Builder, ReductionPrimitive as Reduce, UnaryPrimitive as Unary, Value},
    word_buffer::{WordInput, with_word_output},
};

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
                let handle = self.compile(key.0, key.1)?;
                &cache
                    .insert((
                        key,
                        DeviceGraph {
                            handle,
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

const PROBIT: &str = r#"
  uint bits = ucl::Reinterpret<float, uint>(probability);
  uint magnitude = bits & 0x7fffffffu;
  float quantile;
  if (magnitude == 0u) {
    quantile = ucl::Reinterpret<uint, float>(0xff800000u);
  } else if (bits == 0x3f800000u) {
    quantile = ucl::Reinterpret<uint, float>(0x7f800000u);
  } else if ((bits & 0x80000000u) != 0u || magnitude > 0x3f800000u) {
    quantile = ucl::Reinterpret<uint, float>(0x7fc00000u);
  } else {
    float z = 2.0f * probability - 1.0f;
    float logarithm = log(1.0f - z * z);
    float v = 2.0f / (3.141592653589793f * 0.147f) + 0.5f * logarithm;
    float offset = -logarithm / 0.147f;
    float root = sqrt(v * v + offset);
    // Rationalize the subtraction when v is nonnegative to retain small quantiles.
    float square = v >= 0.0f ? offset / (root + v) : root - v;
    quantile = 1.414213562373095f * sqrt(square);
    if (z < 0.0f) quantile = -quantile;
  }
"#;

const LABEL_START: &str = r#"
MAIN_FUNCTION($0) {
  int row = ucl::GetGlobalId<0>();
  if (row >= args.output.Width()) return;
  int selected = 0;
  float maximum = args.scores.Read(row, 0, 0, 0).x;
"#;

const LABEL_ARGMAX: &str = r#"
  for (int candidate = 1; candidate < args.scores.Channels(); ++candidate) {
    float4 block = args.scores.Read(row, 0, candidate / 4, 0);
    float score = block[candidate % 4];
    if (score > maximum) {
      maximum = score;
      selected = candidate;
    }
  }
"#;

const LABEL_FINISH: &str = r#"
  args.output.Write(args.labels.Read(selected, 0, 0, 0), row, 0, 0, 0);
}
"#;

const BINARY_START: &str = r#"
MAIN_FUNCTION($0) {
  int row = ucl::GetGlobalId<0>();
  if (row >= args.output.Width()) return;
  float raw = args.src.Read(row, 0, 0, 0).x;
  float4 result = ucl::Init<float4>(0.0f);
"#;

const BINARY_LOGISTIC: &str = r#"
  result.x = 1.0f / (1.0f + exp(raw));
  result.y = 1.0f / (1.0f + exp(-raw));
"#;

const BINARY_COMPLEMENT: &str = r#"
  result.x = 1.0f - raw;
  result.y = raw;
"#;

const BINARY_FINISH: &str = r#"
  args.output.Write(result, row, 0, 0, 0);
}
"#;

impl LinearModel {
    fn compile(&self, rows: i32, storage: i32) -> Result<NonNull<crate::NxrtDriftExecutable>> {
        let mut builder = Builder::new(&self.backend.builder_api)?;
        let features = self.features as i32;
        let input = if features == 0 {
            builder.float_input([1; 4])?
        } else {
            feature_input(&mut builder, rows, features, storage)?
        };
        if let (Some(svm), Some(labels)) = (&self.svm_classifier, &self.labels) {
            let (chosen, scores) =
                self.compile_svm_classifier(&mut builder, input, rows, svm, labels)?;
            return builder.finish(&[chosen, scores]);
        }
        if let Some(svm) = &self.svm {
            let (source, width) = if svm.supports == 0 {
                (input, features)
            } else {
                (
                    kernel_scores(
                        &mut builder,
                        input,
                        rows,
                        features,
                        &svm.vectors,
                        svm.supports as i32,
                        svm.kind,
                        svm.parameters,
                    )?,
                    svm.supports as i32,
                )
            };
            let scores = project(
                &mut builder,
                source,
                rows,
                width,
                1,
                &self.coefficients,
                Some(&[svm.rho]),
            )?;
            let scores = if svm.one_class {
                row_shader(
                    &mut builder,
                    scores,
                    None,
                    "result[lane] = value[lane] > 0.0f ? 1.0f : -1.0f;",
                )?
            } else {
                transform(&mut builder, scores, self.transform)?
            };
            return builder.finish(&[scores]);
        }
        let targets = self.targets as i32;
        let raw = project(
            &mut builder,
            input,
            rows,
            features,
            targets,
            &self.coefficients,
            self.intercepts.as_deref(),
        )?;
        let Some(labels) = self.labels.as_deref() else {
            let scores = transform(&mut builder, raw, self.transform)?;
            return builder.finish(&[scores]);
        };
        let selected = select_labels(&mut builder, raw, labels, targets, "")?;
        let scores = if targets == 1 {
            binary_scores(&mut builder, raw, self.transform, false)?
        } else {
            transform(&mut builder, raw, self.transform)?
        };
        builder.finish(&[selected, scores])
    }

    fn compile_svm_classifier(
        &self,
        builder: &mut Builder<'_>,
        input: Value,
        rows: i32,
        svm: &SvmClassifierModel,
        labels: &[i64],
    ) -> Result<(Value, Value)> {
        let classes = labels.len() as i32;
        let features = self.features as i32;
        if svm.supports == 0 {
            let biases = vec![svm.rho[0]; labels.len()];
            let raw = project(
                builder,
                input,
                rows,
                features,
                classes,
                &self.coefficients,
                Some(&biases),
            )?;
            let threshold = if classes != 2 {
                ""
            } else if self.coefficients.iter().all(|&weight| weight >= 0.0) {
                "if (maximum >= 0.5f) selected = 1;\n"
            } else {
                "if (maximum > 0.0f) selected = 1;\n"
            };
            let selected = select_labels(builder, raw, labels, classes, threshold)?;
            return Ok((selected, transform(builder, raw, self.transform)?));
        }
        let kernel = kernel_scores(
            builder,
            input,
            rows,
            features,
            &svm.vectors,
            svm.supports as i32,
            svm.kind,
            svm.parameters,
        )?;
        let (selected, margins) = pairwise_votes(
            builder,
            kernel,
            &svm.counts,
            &self.coefficients,
            &svm.rho,
            labels,
        )?;
        let scores = if let Some([a, b]) = svm.probability {
            let literal = |v: f32| format!("ucl::Reinterpret<uint, float>(0x{:08x}u)", v.to_bits());
            let shader = PROBABILITY
                .replace("args.a", &literal(a))
                .replace("args.b", &literal(b));
            let calibrated = builder.named_shader([(c"src", margins)], [1, 1, rows, 2], &shader)?;
            transform(builder, calibrated, self.transform)?
        } else if classes == 2 {
            binary_scores(builder, margins, self.transform, true)?
        } else {
            transform(builder, margins, self.transform)?
        };
        Ok((selected, scores))
    }
}

fn transform(builder: &mut Builder<'_>, data: Value, kind: i32) -> Result<Value> {
    match kind {
        1 => builder.unary(data, Unary::Sigmoid),
        2 => builder.softmax(data),
        3 => {
            let maximum = builder.reduce(data, Reduce::Maximum, 8)?;
            let exp = row_shader(
                builder,
                data,
                Some((c"stat", maximum)),
                "result[lane] = fabs(value[lane]) > 1.0e-7f ? exp(value[lane] - stat) : 0.0f;",
            )?;
            let sum = builder.reduce(exp, Reduce::Sum, 8)?;
            row_shader(
                builder,
                exp,
                Some((c"stat", sum)),
                "result[lane] = stat == 0.0f ? ucl::Reinterpret<uint, float>(0x7fc00000u) : value[lane] / stat;",
            )
        }
        4 => {
            let code =
                format!("float probability = value[lane];\n{PROBIT}\nresult[lane] = quantile;");
            row_shader(builder, data, None, &code)
        }
        _ => Ok(data),
    }
}

fn row_shader(
    builder: &mut Builder<'_>,
    data: Value,
    stat: Option<(&'static std::ffi::CStr, Value)>,
    expression: &str,
) -> Result<Value> {
    let mut inputs = vec![(c"data", data)];
    let mut shader = String::from(TRANSFORM_START);
    if let Some(stat) = stat {
        inputs.push(stat);
        shader.push_str("float stat = args.stat.Read(row, 0, 0).x;\n");
    }
    shader.push_str("for (int lane = 0; lane < 4; ++lane) {\n");
    shader.push_str(expression);
    shader.push_str("\n}\nargs.output.Write(result, row, 0, s);\n}\n");
    builder.named_shader(inputs, data.shape(), &shader)
}

const TRANSFORM_START: &str = r#"
MAIN_FUNCTION($0) {
  int row = ucl::GetGlobalId<0>();
  int s = ucl::GetGlobalId<2>();
  if (row >= args.output.Width() || s >= args.output.Slices()) return;
  float4 value = args.data.Read(row, 0, s);
  float4 result = ucl::Init<float4>(0.0f);
"#;

const SQUARED_DISTANCES: &str = r#"
MAIN_FUNCTION($0) {
  int row = ucl::GetGlobalId<0>();
  int slice_id = ucl::GetGlobalId<2>();
  if (row >= args.output.Width() || slice_id >= args.output.Slices()) return;
  float4 result = ucl::Init<float4>(0.0f);
  for (int lane = 0; lane < 4; ++lane) {
    int prototype = 4 * slice_id + lane;
    if (prototype >= args.output.Channels()) continue;
    float distance = 0.0f;
    for (int channel = 0; channel < args.input.Channels(); ++channel) {
      float4 input_part = args.input.Read(row, 0, channel / 4, 0);
      float4 vector_part = args.vectors.Read(prototype, 0, channel / 4, 0);
      float diff = input_part[channel % 4] - vector_part[channel % 4];
      distance += diff * diff;
    }
    result[lane] = distance;
  }
  args.output.Write(result, row, 0, slice_id, 0);
}
"#;

const PAIRWISE: &str = r#"
MAIN_FUNCTION($0) {
  int row = ucl::GetGlobalId<0>();
  int slice_id = ucl::GetGlobalId<2>();
  if (row >= args.output.Width() || slice_id >= args.output.Slices()) return;
  float4 result = ucl::Init<float4>(0.0f);
  float4 offsets = args.rho.Read(0, 0, slice_id, 0);
  for (int lane = 0; lane < 4; ++lane) {
    int pair_index = slice_id * 4 + lane;
    if (pair_index >= args.output.Channels()) continue;
    int4 pair_ids = args.pairs.Read(pair_index, 0, 0, 0);
    int4 first = args.ranges.Read(pair_ids.x, 0, 0, 0);
    int4 second = args.ranges.Read(pair_ids.y, 0, 0, 0);
    float left = 0.0f;
    for (int k = first.x; k < first.y; ++k) {
      float4 values = args.kernel.Read(row, 0, k / 4, 0);
      float4 coeff = args.coefficients.Read(pair_ids.y - 1, 0, k / 4, 0);
      left += values[k % 4] * coeff[k % 4];
    }
    float right = 0.0f;
    for (int k = second.x; k < second.y; ++k) {
      float4 values = args.kernel.Read(row, 0, k / 4, 0);
      float4 coeff = args.coefficients.Read(pair_ids.x, 0, k / 4, 0);
      right += values[k % 4] * coeff[k % 4];
    }
    result[lane] = (left + right) + offsets[lane];
  }
  args.output.Write(result, row, 0, slice_id, 0);
}
"#;

const VOTE: &str = r#"
MAIN_FUNCTION($0) {
  int row = ucl::GetGlobalId<0>();
  if (row >= args.output.Width()) return;
  int selected = 0;
  int best = -1;
  for (int candidate = 0; candidate < args.ranges.Width(); ++candidate) {
    int votes = 0;
    for (int other = 0; other < args.ranges.Width(); ++other) {
      if (other == candidate) continue;
      int first = min(candidate, other);
      int second = max(candidate, other);
      int start = args.ranges.Read(first, 0, 0, 0).z;
      int pair_index = start + (second - first - 1);
      float4 scores = args.scores.Read(row, 0, pair_index / 4, 0);
      bool first_won = scores[pair_index % 4] > 0.0f;
      if (first_won == (candidate == first)) votes += 1;
    }
    if (votes > best) {
      best = votes;
      selected = candidate;
    }
  }
  args.output.Write(args.names.Read(selected, 0, 0, 0), row, 0, 0, 0);
}
"#;

const PROBABILITY: &str = r#"
MAIN_FUNCTION($0) {
  int row = ucl::GetGlobalId<0>();
  if (row >= args.output.Width()) return;
  float margin = args.src.Read(row, 0, 0, 0).x;
  float r01 = clamp(1.0f - 1.0f / (1.0f + exp(-(args.a * margin + args.b))),
                    1.0e-7f, 1.0f - 1.0e-7f);
  float r10 = 1.0f - r01;
  float q00 = r10 * r10;
  float q11 = r01 * r01;
  float q01 = -r10 * r01;
  float p0 = 0.5f;
  float p1 = 0.5f;
  for (int iteration = 0; iteration < 100; ++iteration) {
    float qp0 = q00 * p0 + q01 * p1;
    float qp1 = q01 * p0 + q11 * p1;
    float pqp = p0 * qp0 + p1 * qp1;
    if (max(fabs(qp0 - pqp), fabs(qp1 - pqp)) < 0.0025f) break;
    for (int coordinate = 0; coordinate < 2; ++coordinate) {
      float qii = coordinate == 0 ? q00 : q11;
      float qpi = coordinate == 0 ? qp0 : qp1;
      float diff = (pqp - qpi) / qii;
      if (coordinate == 0) {
        p0 += diff;
      } else {
        p1 += diff;
      }
      float denominator = 1.0f + diff;
      pqp = (pqp + diff * (diff * qii + 2.0f * qpi)) / (denominator * denominator);
      float qi0 = coordinate == 0 ? q00 : q01;
      float qi1 = coordinate == 0 ? q01 : q11;
      qp0 = (qp0 + diff * qi0) / denominator;
      qp1 = (qp1 + diff * qi1) / denominator;
      p0 /= denominator;
      p1 /= denominator;
    }
  }
  float4 result = ucl::Init<float4>(0.0f);
  result.x = p0;
  result.y = p1;
  args.output.Write(result, row, 0, 0, 0);
}
"#;

fn project(
    builder: &mut Builder<'_>,
    input: Value,
    rows: i32,
    features: i32,
    columns: i32,
    weights: &[f32],
    bias: Option<&[f32]>,
) -> Result<Value> {
    let shape = [1, 1, rows, columns];
    if features == 0 {
        let fallback = vec![0.0; columns as usize];
        let bias = builder.float_constant([1, 1, 1, columns], bias.unwrap_or(&fallback))?;
        let bias = builder.tile(bias, shape)?;
        let input = builder.tile(input, shape)?;
        return builder.elementwise(Binary::Add, bias, input, shape);
    }
    let output = builder.fully_connected_ohwi(input, columns, weights)?;
    if let Some(bias) = bias {
        let bias = builder.float_constant([1, 1, 1, columns], bias)?;
        let bias = builder.tile(bias, shape)?;
        builder.elementwise(Binary::Add, output, bias, shape)
    } else {
        Ok(output)
    }
}

fn label_table(builder: &mut Builder<'_>, labels: &[i64]) -> Result<Value> {
    let words: Vec<_> = labels
        .iter()
        .flat_map(|&label| [label as i32, (label >> 32) as i32])
        .collect();
    builder.word_constant([1, 1, labels.len() as i32, 2], &words)
}

fn select_labels(
    builder: &mut Builder<'_>,
    scores: Value,
    labels: &[i64],
    targets: i32,
    threshold: &str,
) -> Result<Value> {
    let labels = label_table(builder, labels)?;
    let shader = [
        LABEL_START,
        if targets == 1 {
            "if (maximum > 0.0f) selected = 1;\n"
        } else {
            LABEL_ARGMAX
        },
        threshold,
        LABEL_FINISH,
    ]
    .concat();
    builder.named_word_shader(
        [(c"scores", scores), (c"labels", labels)],
        [1, 1, scores.shape()[2], 2],
        None,
        &shader,
    )
}

fn binary_scores(builder: &mut Builder<'_>, data: Value, kind: i32, svm: bool) -> Result<Value> {
    let pair = match kind {
        1 => BINARY_LOGISTIC,
        0 if svm => "result.x = -raw;\nresult.y = raw;\n",
        _ => BINARY_COMPLEMENT,
    };
    builder.named_shader(
        [(c"src", data)],
        [1, 1, data.shape()[2], 2],
        &[BINARY_START, pair, BINARY_FINISH].concat(),
    )
}

fn kernel_scores(
    builder: &mut Builder<'_>,
    input: Value,
    rows: i32,
    features: i32,
    vectors: &[f32],
    supports: i32,
    kind: i32,
    [gamma, offset, degree]: [f32; 3],
) -> Result<Value> {
    let shape = [1, 1, rows, supports];
    let scores = if kind == 2 && features > 0 {
        let support = builder.float_constant([1, 1, supports, features], vectors)?;
        builder.named_shader(
            [(c"input", input), (c"vectors", support)],
            shape,
            SQUARED_DISTANCES,
        )?
    } else {
        project(builder, input, rows, features, supports, vectors, None)?
    };
    if kind == 0 {
        return Ok(scores);
    }
    let gamma = if kind == 2 { -gamma } else { gamma };
    let gamma = builder.float_constant([1; 4], &[gamma])?;
    let gamma = builder.tile(gamma, shape)?;
    let scores = builder.elementwise(Binary::Mul, scores, gamma, shape)?;
    if kind == 2 {
        return builder.unary(scores, Unary::Exp);
    }
    let offset = builder.float_constant([1; 4], &[offset])?;
    let offset = builder.tile(offset, shape)?;
    let scores = builder.elementwise(Binary::Add, scores, offset, shape)?;
    if kind == 1 {
        let exponent = builder.float_constant([1; 4], &[degree])?;
        builder.broadcast_binary(
            BinaryOperation::from_opcode(3).map_err(error)?,
            scores,
            exponent,
            shape,
        )
    } else {
        builder.unary(scores, Unary::Tanh)
    }
}

fn pairwise_votes(
    builder: &mut Builder<'_>,
    kernel: Value,
    counts: &[i32],
    coefficients: &[f32],
    biases: &[f32],
    labels: &[i64],
) -> Result<(Value, Value)> {
    let [_, _, rows, supports] = kernel.shape();
    let classes = labels.len() as i32;
    let pair_count = biases.len() as i32;
    let mut ranges = Vec::with_capacity(labels.len() * 3);
    let mut pairs = Vec::with_capacity(biases.len() * 2);
    let mut start = 0;
    for (first, &count) in counts.iter().enumerate() {
        let first = first as i32;
        let next = start + count;
        ranges.extend([start, next, (pairs.len() / 2) as i32]);
        start = next;
        for second in first + 1..classes {
            pairs.extend([first, second]);
        }
    }
    let ranges = builder.word_constant([1, 1, classes, 3], &ranges)?;
    let pairs = builder.word_constant([1, 1, pair_count, 2], &pairs)?;
    let coefficients = builder.float_constant([1, 1, classes - 1, supports], coefficients)?;
    let biases = builder.float_constant([1, 1, 1, pair_count], biases)?;
    let names = label_table(builder, labels)?;
    let margins = builder.named_shader(
        [
            (c"kernel", kernel),
            (c"ranges", ranges),
            (c"pairs", pairs),
            (c"coefficients", coefficients),
            (c"rho", biases),
        ],
        [1, 1, rows, pair_count],
        PAIRWISE,
    )?;
    let choices = builder.named_word_shader(
        [(c"scores", margins), (c"ranges", ranges), (c"names", names)],
        [1, 1, rows, 2],
        None,
        VOTE,
    )?;
    Ok((choices, margins))
}
