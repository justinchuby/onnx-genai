//! Portable numeric TfIdfVectorizer. Only vocabulary metadata is processed on
//! the host. Runtime token matching and weight accumulation run on the device.

use std::{
    collections::HashSet,
    ffi::{c_char, c_void},
    ptr::NonNull,
    sync::{Arc, Mutex},
};

use onnx_runtime_ep_api::{EpError, Kernel, Result, TensorMut, TensorView};
use onnx_runtime_ir::{Attribute, DataType, Node, Shape};

use super::{Backend, DeviceGraph, as_static_shape, diagnostic, word_buffer::with_word_buffers};

pub(super) const OP: &str = "TfIdfVectorizer";
const MAX_INDEX: usize = (i32::MAX - 3) as usize;

#[repr(i32)]
#[derive(Clone, Copy)]
enum Mode {
    Tf,
    Idf,
    TfIdf,
}

struct Vocabulary {
    mode: Mode,
    max_skip: u64,
    width: usize,
    // Two INT32 words per pool token. Groups and grams are vec4 records.
    pool: Vec<i32>,
    groups: Vec<[i32; 4]>,
    grams: Vec<[i32; 4]>,
}

struct Gram {
    start: usize,
    length: usize,
    output: usize,
    weight: f32,
}

pub(super) type Compile = unsafe extern "C" fn(
    *const i32,
    i32,
    *const i32,
    *const i32,
    *const i32,
    *mut c_char,
    usize,
) -> *mut c_void;

fn failure(reason: impl std::fmt::Display) -> EpError {
    EpError::KernelFailed(format!("ML Drift {OP}: {reason}"))
}

impl Vocabulary {
    fn parse(node: &Node) -> Result<Self> {
        let mode = match node.attr("mode").and_then(|attr| attr.as_str()) {
            Some("TF") => Mode::Tf,
            Some("IDF") => Mode::Idf,
            Some("TFIDF") => Mode::TfIdf,
            _ => return Err(failure("mode must be TF, IDF, or TFIDF")),
        };
        let integer = |name| {
            node.attr(name)
                .and_then(|attr| attr.as_int())
                .and_then(|value| usize::try_from(value).ok())
                .ok_or_else(|| failure(format_args!("{name} must be a nonnegative integer")))
        };
        let integer_list = |name| {
            node.attr(name)
                .and_then(|attr| attr.as_ints())
                .filter(|values| !values.is_empty())
                .ok_or_else(|| failure(format_args!("{name} must be a nonempty integer list")))
        };
        let min_length = integer("min_gram_length")?;
        let max_length = integer("max_gram_length")?;
        let max_skip = node
            .attr("max_skip_count")
            .and_then(|attr| attr.as_int())
            .and_then(|value| u64::try_from(value).ok())
            .ok_or_else(|| failure("max_skip_count must be a nonnegative integer"))?;
        let offsets = integer_list("ngram_counts")?;
        if min_length == 0 || min_length > max_length || max_length > offsets.len() {
            return Err(failure(format_args!(
                "expected 1 <= min_gram_length ({min_length}) <= max_gram_length ({max_length}) <= ngram_counts length ({})",
                offsets.len()
            )));
        }
        if node.attr("pool_strings").is_some() {
            return Err(failure(
                "numeric token matching requires pool_int64s without pool_strings",
            ));
        }
        let pool = integer_list("pool_int64s")?;
        let indexes = integer_list("ngram_indexes")?;
        let width = indexes.iter().try_fold(0usize, |width, &index| {
            usize::try_from(index)
                .ok()
                .and_then(|value| value.checked_add(1))
                .filter(|&extent| extent <= MAX_INDEX)
                .map(|extent| width.max(extent))
                .ok_or_else(|| {
                    failure(format_args!(
                        "ngram_indexes contains {index}, outside the GPU output index range"
                    ))
                })
        })?;
        if pool.len() > MAX_INDEX / 2 || indexes.len() > MAX_INDEX / 4 {
            return Err(failure(
                "vocabulary exceeds the GPU index range; reduce the pool size",
            ));
        }
        let weights = node
            .attr("weights")
            .map(|attr| match attr {
                Attribute::Floats(values) if values.len() == indexes.len() => Ok(values.as_slice()),
                _ => Err(failure(format_args!(
                    "weights must be a float list of length {}",
                    indexes.len()
                ))),
            })
            .transpose()?;

        let mut active = Vec::new();
        let mut seen = HashSet::new();
        let mut ordinal = 0;
        for (depth, &offset) in offsets.iter().enumerate() {
            let length = depth + 1;
            let end = offsets.get(length).copied().unwrap_or(pool.len() as i64);
            let (start, end) = match (usize::try_from(offset), usize::try_from(end)) {
                (Ok(start), Ok(end)) if start <= end && end <= pool.len() => (start, end),
                _ => {
                    return Err(failure(format_args!(
                        "ngram_counts has invalid bounds for {length}-grams"
                    )));
                }
            };
            if (end - start) % length != 0 {
                return Err(failure(format_args!(
                    "pool range {start}..{end} does not contain whole {length}-grams"
                )));
            }
            for start in (start..end).step_by(length) {
                let Some(&output) = indexes.get(ordinal) else {
                    return Err(failure(
                        "ngram_indexes has fewer entries than the number of pooled grams",
                    ));
                };
                if (min_length..=max_length).contains(&length) {
                    if !seen.insert(&pool[start..start + length]) {
                        return Err(failure(format_args!(
                            "pool_int64s contains a duplicate {length}-gram at token {start}"
                        )));
                    }
                    active.push(Gram {
                        start,
                        length,
                        output: output as usize,
                        weight: weights.map_or(1.0, |values| values[ordinal]),
                    });
                }
                ordinal += 1;
            }
        }
        if ordinal != indexes.len() {
            return Err(failure(format_args!(
                "vocabulary contains {ordinal} grams but ngram_indexes has {} entries",
                indexes.len()
            )));
        }

        // Each output coordinate owns a sparse, length-ordered slice of grams.
        // Distinct grams of the same length cannot match the same start/step.
        active.sort_unstable_by_key(|gram| (gram.output, gram.length));
        let mut groups = Vec::new();
        let mut grams = Vec::new();
        let mut tokens = Vec::new();
        for group in active.chunk_by(|a, b| a.output == b.output) {
            let first = grams.len() as i32;
            for gram in group {
                let offset = tokens.len() as i32 / 2;
                for &word in &pool[gram.start..gram.start + gram.length] {
                    tokens.extend([word as i32, (word >> 32) as i32]);
                }
                grams.push([offset, gram.length as i32, gram.weight.to_bits() as i32, 0]);
            }
            // A zero here indicates the group contains only unigrams.
            let shortest_skipping = group
                .iter()
                .find(|gram| gram.length > 1)
                .map_or(0, |gram| gram.length as i32);
            groups.push([
                group[0].output as i32,
                first,
                grams.len() as i32,
                shortest_skipping,
            ]);
        }
        Ok(Self {
            mode,
            max_skip,
            width,
            pool: tokens,
            groups,
            grams,
        })
    }

    fn geometry(&self, batch: usize, row_size: usize, words: usize) -> Result<[i32; 8]> {
        if [batch, row_size]
            .into_iter()
            .any(|extent| extent > MAX_INDEX)
            || batch
                .checked_mul(row_size)
                .and_then(|n| n.checked_mul(words))
                .is_none_or(|n| n > MAX_INDEX)
            || batch.checked_mul(self.width).is_none_or(|n| n > MAX_INDEX)
        {
            return Err(failure(format_args!(
                "batch {batch}, row length {row_size}, or output width {} exceed GPU indexing limits",
                self.width
            )));
        }
        let stride = self
            .max_skip
            .saturating_add(1)
            .min(row_size.saturating_sub(1).max(1) as u64);
        Ok([
            batch as i32,
            row_size as i32,
            self.width as i32,
            words as i32,
            stride as i32,
            self.groups.len() as i32,
            self.grams.len() as i32,
            self.pool.len() as i32,
        ])
    }
}

pub(super) fn admit(node: &Node, opset: u64, shapes: &[Shape], dtypes: &[DataType]) -> Result<()> {
    if opset < 9
        || !matches!(node.inputs.as_slice(), [Some(_)])
        || !matches!(node.outputs.as_slice(), [Some(_)])
        || !matches!(dtypes, [DataType::Int32 | DataType::Int64])
        || !matches!(shapes, [shape] if (1..=2).contains(&shape.len()))
    {
        return Err(failure(
            "requires opset 9+, one rank-1 or rank-2 INT32/INT64 token input, and one FP32 output",
        ));
    }
    let vocab = Vocabulary::parse(node)?;
    if let Some(dimensions) = as_static_shape(&shapes[0]) {
        let row_size = dimensions[dimensions.len() - 1];
        let batch = if dimensions.len() == 2 {
            dimensions[0]
        } else {
            1
        };
        let words = 1 + usize::from(dtypes[0] == DataType::Int64);
        vocab.geometry(batch, row_size, words)?;
    }
    Ok(())
}

pub(super) fn prepare(node: &Node, backend: Arc<Backend>) -> Result<Box<dyn Kernel>> {
    Ok(Box::new(TfIdfKernel {
        vocab: Vocabulary::parse(node)?,
        backend,
        cache: Mutex::new(None),
    }))
}

struct TfIdfKernel {
    vocab: Vocabulary,
    backend: Arc<Backend>,
    cache: Mutex<Option<([i32; 8], DeviceGraph)>>,
}

impl Kernel for TfIdfKernel {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let ([tokens], [result]) = (inputs, outputs) else {
            return Err(failure("expects one token input and one output"));
        };
        let (batch, row_size, batched) = match *tokens.shape {
            [row_size] => (1, row_size, false),
            [batch, row_size] => (batch, row_size, true),
            ref shape => {
                return Err(failure(format_args!(
                    "tokens must have rank 1 or 2, got {shape:?}"
                )));
            }
        };
        let result_shape = [batch, self.vocab.width];
        let expected = &result_shape[usize::from(!batched)..];
        let words = match tokens.dtype {
            DataType::Int32 => 1,
            DataType::Int64 => 2,
            dtype => {
                return Err(failure(format_args!(
                    "tokens must be INT32 or INT64, got {dtype:?}"
                )));
            }
        };
        if tokens.is_absent()
            || result.is_absent()
            || !tokens.device.is_host_accessible()
            || !result.device.is_host_accessible()
            || !tokens.is_contiguous()
            || !result.is_contiguous()
            || result.dtype != DataType::Float32
            || result.shape != expected
        {
            return Err(failure(format_args!(
                "expected dense host tokens and FP32 output of shape {expected:?}, got {:?} {:?}",
                result.dtype, result.shape
            )));
        }
        tokens.validate()?;
        result.validate()?;
        if batch == 0 {
            return Ok(());
        }
        let geometry = self.vocab.geometry(batch, row_size, words)?;
        let mut error = [0; 1024];
        let mut cache = self
            .cache
            .lock()
            .map_err(|_| failure("compiled graph cache lock is poisoned"))?;
        let graph = match cache.as_ref() {
            Some((cached, graph)) if *cached == geometry => graph,
            _ => {
                // SAFETY: geometry, immutable attributes, and diagnostics
                // describe all ABI buffers for synchronous compilation.
                let handle = unsafe {
                    (self.backend.compile_tfidf)(
                        geometry.as_ptr(),
                        self.vocab.mode as i32,
                        self.vocab.groups.as_ptr().cast(),
                        self.vocab.grams.as_ptr().cast(),
                        self.vocab.pool.as_ptr(),
                        error.as_mut_ptr(),
                        error.len(),
                    )
                };
                &cache
                    .insert((
                        geometry,
                        DeviceGraph {
                            handle: NonNull::new(handle)
                                .ok_or_else(|| diagnostic("compile TfIdfVectorizer", &error))?,
                            backend: Arc::clone(&self.backend),
                        },
                    ))
                    .1
            }
        };
        // Zero-token or inactive-vocabulary graphs use a dummy input word.
        let input = if row_size == 0 || self.vocab.grams.is_empty() {
            &[]
        } else {
            // SAFETY: the validated contiguous host view covers all input bytes.
            unsafe { std::slice::from_raw_parts(tokens.data_ptr::<u8>(), tokens.byte_size()) }
        };
        let run = |source: *const u32, destination: *mut u32| {
            // SAFETY: both pointers span the compiled buffers through synchronous dispatch.
            let status = unsafe {
                (graph.backend.run)(
                    graph.handle.as_ptr(),
                    [source.cast()].as_ptr(),
                    [destination.cast()].as_ptr(),
                    error.as_mut_ptr(),
                    error.len(),
                )
            };
            if status != 0 {
                return Err(diagnostic("execute TfIdfVectorizer", &error));
            }
            Ok(())
        };
        // SAFETY: the validated destination is dense host storage and does not alias the input.
        unsafe { with_word_buffers(input, result.data_ptr_mut::<u8>(), result.byte_size(), run) }
    }
}
