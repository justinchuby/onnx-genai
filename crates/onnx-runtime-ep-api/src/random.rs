//! Shared ONNX schema and node-local stream for the native random generators.

use std::any::Any;
use std::sync::{Arc, Mutex};

use onnx_runtime_ir::{Attribute, DataType, Node, checked_numel};

use crate::{EpError, Result, TensorMut, TensorView};

pub const OPS: [&str; 4] = [
    "RandomNormal",
    "RandomNormalLike",
    "RandomUniform",
    "RandomUniformLike",
];
pub const VERSIONS: [u64; 2] = [1, 22];
// The standalone executor retains node run state across kernel variants; the
// ORT plugin does not bind that lifecycle.
pub fn is_native_only(op: &str, domain: &str) -> bool {
    onnx_runtime_ir::is_default_domain(domain) && OPS.contains(&op)
}

pub const OUTPUT_TYPES: &[DataType] = &[
    DataType::Float16,
    DataType::Float32,
    DataType::Float64,
    DataType::BFloat16,
];

#[derive(Clone, Copy)]
pub enum Distribution {
    Normal { mean: f64, scale: f64 },
    Uniform { low: f64, high: f64 },
}

impl Distribution {
    pub fn words_per_sample(self) -> u64 {
        match self {
            Self::Normal { .. } => 2,
            Self::Uniform { .. } => 1,
        }
    }

    pub fn sample(self, key: u64, counter: u64) -> f64 {
        match self {
            Self::Uniform { low, high } => {
                let u = (word(key, counter) >> 11) as f64 * (1.0 / (1_u64 << 53) as f64);
                u.mul_add(high - low, low)
            }
            Self::Normal { mean, scale } => {
                let open = |counter| {
                    ((word(key, counter) >> 12) as f64 + 0.5) * (1.0 / (1_u64 << 52) as f64)
                };
                let radius = (-2.0 * open(counter).ln()).sqrt();
                let angle = std::f64::consts::TAU * open(counter + 1);
                (radius * angle.cos()).mul_add(scale, mean)
            }
        }
    }
}

// SplitMix64's counter permutation; the CUDA kernel uses the same mapping.
fn word(key: u64, counter: u64) -> u64 {
    let mut z = key.wrapping_add(counter.wrapping_mul(0x9e3779b97f4a7c15));
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
    z ^ (z >> 31)
}

#[derive(Default)]
struct Stream(Mutex<Option<(u64, u64)>>);

// Fixed-size v1 encoding: presence byte, key, next word counter. The empty
// representation is canonical all-zero, so malformed unused fields cannot hide.
impl crate::NodeRunState for Stream {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn portable_schema(&self) -> &'static str {
        "onnx.random.counter-stream.le.v1"
    }

    fn portable_len(&self) -> usize {
        17
    }

    fn write_portable(&self, destination: &mut [u8]) -> Result<()> {
        if destination.len() != 17 {
            return Err(invalid(
                "random state",
                "expected a pre-admitted17-byte destination",
            ));
        }
        let state = self
            .0
            .lock()
            .map_err(|_| invalid("random state", "stream lock poisoned; reload the owner"))?;
        destination.fill(0);
        if let Some((key, counter)) = *state {
            destination[0] = 1;
            destination[1..9].copy_from_slice(&key.to_le_bytes());
            destination[9..17].copy_from_slice(&counter.to_le_bytes());
        }
        Ok(())
    }

    fn validate_portable(&self, source: &[u8]) -> Result<()> {
        if source.len() != 17
            || source[0] > 1
            || (source[0] == 0 && source[1..].iter().any(|&byte| byte != 0))
        {
            return Err(invalid(
                "random state",
                "invalid counter-stream v1 payload; restore an intact file from the same model",
            ));
        }
        Ok(())
    }

    fn restore_portable(&self, source: &[u8]) -> Result<()> {
        self.validate_portable(source)?;
        let state = if source[0] == 0 {
            None
        } else {
            Some((
                u64::from_le_bytes(source[1..9].try_into().expect("validated length")),
                u64::from_le_bytes(source[9..17].try_into().expect("validated length")),
            ))
        };
        let mut destination = self
            .0
            .lock()
            .map_err(|_| invalid("random state", "stream lock poisoned; reload the owner"))?;
        *destination = state;
        Ok(())
    }
}

pub struct Generator {
    version: u64,
    // None means the input supplies the shape. A missing dtype is allowed
    // only in that case and also comes from the input.
    shape: Option<Vec<usize>>,
    dtype: Option<DataType>,
    pub distribution: Distribution,
    stream: CounterStream,
}

fn invalid(op: &str, detail: impl std::fmt::Display) -> EpError {
    EpError::KernelFailed(format!("{op}: {detail}"))
}

impl Generator {
    /// Initial owner for the executor's pre-specialization state inventory.
    pub fn initial_node_run_state() -> Box<dyn crate::NodeRunState> {
        Box::<Stream>::default()
    }

    pub fn from_node(node: &Node, version: u64) -> Result<Self> {
        let op = node.op_type.as_str();
        let (normal, like) = match op {
            "RandomNormal" => (true, false),
            "RandomNormalLike" => (true, true),
            "RandomUniform" => (false, false),
            "RandomUniformLike" => (false, true),
            _ => return Err(invalid(op, "expected a standard random generator")),
        };
        if node.inputs().len() != usize::from(like)
            || node.inputs().iter().any(Option::is_none)
            || node.outputs().len() != 1
            || node.outputs()[0].is_none()
        {
            return Err(invalid(
                op,
                format!(
                    "provide {} input(s) and exactly one output",
                    usize::from(like)
                ),
            ));
        }
        let shape = if like {
            None
        } else {
            let Some(Attribute::Ints(dims)) = node.attr("shape") else {
                return Err(invalid(op, "provide the required INTS `shape` attribute"));
            };
            Some(
                dims.iter()
                    .map(|&dim| {
                        usize::try_from(dim).map_err(|_| {
                            invalid(op, format!("`shape` dimension {dim} must be a nonnegative addressable extent"))
                        })
                    })
                    .collect::<Result<Vec<_>>>()?,
            )
        };
        let dtype = match node.attr("dtype") {
            None if like => None,
            None => Some(DataType::Float32),
            Some(Attribute::Int(id)) => Some(
                i32::try_from(*id)
                    .ok()
                    .and_then(DataType::from_onnx)
                    .ok_or_else(|| {
                        invalid(op, format!("`dtype` {id} is not a valid ONNX tensor dtype"))
                    })?,
            ),
            _ => return Err(invalid(op, "`dtype` must be an ONNX tensor type ID (INT)")),
        };
        let read_float = |name, default| match node.attr(name) {
            None => Ok(default),
            Some(Attribute::Float(value)) if value.is_finite() => Ok(f64::from(*value)),
            _ => Err(invalid(op, format!("`{name}` must be a finite FLOAT"))),
        };
        let distribution = if normal {
            let mean = read_float("mean", 0.0)?;
            let scale = read_float("scale", 1.0)?;
            if scale < 0.0 {
                return Err(invalid(
                    op,
                    format!("`scale` must be nonnegative, got {scale}"),
                ));
            }
            Distribution::Normal { mean, scale }
        } else {
            let low = read_float("low", 0.0)?;
            let high = read_float("high", 1.0)?;
            if low > high {
                return Err(invalid(
                    op,
                    format!("`low` ({low}) must not exceed `high` ({high})"),
                ));
            }
            Distribution::Uniform { low, high }
        };
        let generator = Self {
            version,
            shape,
            dtype,
            distribution,
            stream: CounterStream::from_node(node)?,
        };
        generator.resolve_dtype(None)?;
        Ok(generator)
    }

    /// Resolve the output type from the operator attribute and Like input metadata.
    pub fn resolve_dtype(&self, input: Option<DataType>) -> Result<Option<DataType>> {
        if self.shape.is_none()
            && let Some(input) = input
            && !matches!(
                input,
                DataType::Float16
                    | DataType::Float32
                    | DataType::Float64
                    | DataType::Int8
                    | DataType::Int16
                    | DataType::Int32
                    | DataType::Int64
                    | DataType::Uint8
                    | DataType::Uint16
                    | DataType::Uint32
                    | DataType::Uint64
                    | DataType::Bool
                    | DataType::String
                    | DataType::Complex64
                    | DataType::Complex128
            )
            && !(input == DataType::BFloat16 && self.version >= 22)
        {
            return Err(invalid(
                &self.stream.op,
                format!(
                    "opset {} cannot take {input:?} as its Like input; use an opset-compatible tensor dtype (BF16 requires opset 22)",
                    self.version
                ),
            ));
        }
        let dtype = self.dtype.or(input);
        if let Some(dtype) = dtype
            && (!OUTPUT_TYPES.contains(&dtype)
                || (dtype == DataType::BFloat16 && self.version < 22))
        {
            return Err(invalid(
                &self.stream.op,
                format!(
                    "opset {} cannot generate {dtype:?}; choose a float `dtype` (FP16, FP32, FP64, or BF16 starting at opset 22)",
                    self.version
                ),
            ));
        }
        Ok(dtype)
    }

    pub fn check_output(&self, inputs: &[TensorView], outputs: &[TensorMut]) -> Result<usize> {
        let like = self.shape.is_none();
        if inputs.len() != usize::from(like) || outputs.len() != 1 {
            return Err(invalid(
                &self.stream.op,
                "bind the schema's required inputs and single output",
            ));
        }
        let shape = self.shape.as_deref().unwrap_or_else(|| inputs[0].shape);
        let dtype = self.resolve_dtype(inputs.first().map(|input| input.dtype))?;
        let out = &outputs[0];
        if Some(out.dtype) != dtype || out.shape != shape {
            return Err(invalid(
                &self.stream.op,
                format!(
                    "expected output {dtype:?} {shape:?}, got {:?} {:?}; bind the inferred shape and dtype",
                    out.dtype, out.shape
                ),
            ));
        }
        self.checked_output_count(shape, out.dtype)
    }

    pub fn host_string_output(&self, shape: &[usize]) -> Result<(DataType, usize)> {
        let dtype = self.resolve_dtype(Some(DataType::String))?.ok_or_else(|| {
            invalid(
                &self.stream.op,
                "a string Like input needs an explicit float `dtype`",
            )
        })?;
        if self.shape.is_some() {
            return Err(invalid(
                &self.stream.op,
                "only Like generators accept a shape input",
            ));
        }
        Ok((dtype, self.checked_output_count(shape, dtype)?))
    }

    fn checked_output_count(&self, shape: &[usize], dtype: DataType) -> Result<usize> {
        checked_numel(shape)
            .filter(|&n| dtype.checked_storage_bytes(n).is_some())
            .ok_or_else(|| {
                invalid(
                    &self.stream.op,
                    format!(
                        "output shape {shape:?} exceeds addressable storage; reduce the extents"
                    ),
                )
            })
    }

    pub fn bind_node_run_state(
        &mut self,
        bind: &mut dyn FnMut(Arc<dyn crate::NodeRunState>) -> Arc<dyn crate::NodeRunState>,
    ) -> Result<()> {
        self.stream.bind_node_run_state(bind)
    }

    /// Reserve a disjoint span of words without tying state to a concrete shape.
    pub fn reserve(&self, samples: usize) -> Result<(u64, u64)> {
        let exhausted = || invalid(&self.stream.op, "RNG stream exhausted; start a new session");
        let words = u64::try_from(samples)
            .ok()
            .and_then(|n| n.checked_mul(self.distribution.words_per_sample()))
            .ok_or_else(exhausted)?;
        self.stream.reserve_words(words)
    }
}

/// A node-local stream of SplitMix64 words. Consumers reserve disjoint spans
/// without coupling initialization or progression to a concrete tensor shape.
pub struct CounterStream {
    op: String,
    seed: Option<u64>,
    state: Arc<dyn crate::NodeRunState>,
}

impl CounterStream {
    pub fn from_node(node: &Node) -> Result<Self> {
        let op = node.op_type.as_str();
        let seed = match node.attr("seed") {
            None => None,
            Some(Attribute::Float(seed)) if seed.is_nan() => None,
            Some(Attribute::Float(seed)) if seed.is_finite() => {
                // Preserve distinct fractional and negative seeds. Signed zero
                // is one numeric seed, and an explicit zero is not auto-seeding.
                Some(if *seed == 0.0 {
                    0
                } else {
                    u64::from(seed.to_bits())
                })
            }
            _ => {
                return Err(invalid(
                    op,
                    "`seed` must be a finite FLOAT or omitted for automatic seeding",
                ));
            }
        };
        Ok(Self {
            op: op.into(),
            seed,
            state: Arc::new(Stream::default()),
        })
    }

    fn bind_node_run_state(
        &mut self,
        bind: &mut dyn FnMut(Arc<dyn crate::NodeRunState>) -> Arc<dyn crate::NodeRunState>,
    ) -> Result<()> {
        let owner = bind(self.state.clone());
        if !owner.as_any().is::<Stream>() {
            return Err(invalid(
                &self.op,
                "executor supplied incompatible RNG state; recreate the session",
            ));
        }
        self.state = owner;
        Ok(())
    }

    pub fn reserve_words(&self, words: u64) -> Result<(u64, u64)> {
        let exhausted = || invalid(&self.op, "RNG stream exhausted; start a new session");
        let stream = self
            .state
            .as_any()
            .downcast_ref::<Stream>()
            .ok_or_else(|| {
                invalid(
                    &self.op,
                    "bound random state has an incompatible concrete type; recreate the session",
                )
            })?;
        let mut state = stream.0.lock().map_err(|_| {
            invalid(
                &self.op,
                "RNG state lock was poisoned; recreate the session",
            )
        })?;
        if state.is_none() {
            let key = match self.seed {
                Some(seed) => word(0xa0761d6478bd642f, seed),
                None => getrandom::u64().map_err(|err| {
                    invalid(
                        &self.op,
                        format!(
                            "OS random seed unavailable ({err}); supply a finite `seed` attribute"
                        ),
                    )
                })?,
            };
            *state = Some((key, 0));
        }
        let (key, counter) = state.as_mut().expect("stream was just initialized");
        let start = *counter;
        *counter = start.checked_add(words).ok_or_else(exhausted)?;
        Ok((*key, start))
    }
}

pub fn unsupported_reason(node: &Node, opset: u64, input_dtypes: &[DataType]) -> Option<String> {
    if !is_native_only(&node.op_type, node.domain()) {
        return None;
    }
    Generator::from_node(node, opset)
        .and_then(|spec| spec.resolve_dtype(input_dtypes.first().copied()))
        .err()
        .map(|err| err.to_string())
}

#[cfg(test)]
mod portable_tests {
    use super::*;
    use crate::NodeRunState;

    fn generator() -> Generator {
        Generator {
            version: 1,
            shape: Some(vec![4]),
            dtype: Some(DataType::Float64),
            distribution: Distribution::Uniform {
                low: -2.0,
                high: 3.0,
            },
            stream: CounterStream {
                op: "RandomUniform".into(),
                seed: Some(123),
                state: Arc::new(Stream::default()),
            },
        }
    }

    #[test]
    fn portable_random_stream_resumes_a_fresh_owner_at_the_exact_word_counter() {
        let source = generator();
        source.reserve(7).unwrap();
        let mut saved = [0; 17];
        source.stream.state.write_portable(&mut saved).unwrap();
        let fresh = generator();
        assert_ne!(source.reserve(3).unwrap(), fresh.reserve(3).unwrap());
        fresh.stream.state.restore_portable(&saved).unwrap();
        let (key, start) = fresh.reserve(3).unwrap();
        assert_eq!(start, 7);
        assert_eq!(u64::from_le_bytes(saved[1..9].try_into().unwrap()), key);
        let actual: Vec<_> = (start..start + 3)
            .map(|counter| fresh.distribution.sample(key, counter))
            .collect();
        let expected: Vec<_> = (7..10)
            .map(|counter| source.distribution.sample(key, counter))
            .collect();
        assert_eq!(actual, expected);
        assert_eq!(source.reserve(4).unwrap(), fresh.reserve(4).unwrap());
    }

    #[test]
    fn portable_random_binding_retains_the_outer_allocation_owner() {
        use std::sync::atomic::{AtomicBool, Ordering};
        struct Owner(Arc<AtomicBool>);
        impl Drop for Owner {
            fn drop(&mut self) {
                self.0.store(true, Ordering::SeqCst);
            }
        }
        struct Retained {
            state: Box<dyn NodeRunState>,
            _owner: Owner,
        }
        impl NodeRunState for Retained {
            fn as_any(&self) -> &dyn Any {
                self.state.as_any()
            }
            fn portable_schema(&self) -> &'static str {
                self.state.portable_schema()
            }
            fn portable_len(&self) -> usize {
                self.state.portable_len()
            }
            fn write_portable(&self, bytes: &mut [u8]) -> Result<()> {
                self.state.write_portable(bytes)
            }
            fn validate_portable(&self, bytes: &[u8]) -> Result<()> {
                self.state.validate_portable(bytes)
            }
            fn restore_portable(&self, bytes: &[u8]) -> Result<()> {
                self.state.restore_portable(bytes)
            }
        }
        let released = Arc::new(AtomicBool::new(false));
        let owner: Arc<dyn NodeRunState> = Arc::new(Retained {
            state: Generator::initial_node_run_state(),
            _owner: Owner(released.clone()),
        });
        let mut generator = generator();
        generator
            .bind_node_run_state(&mut |_| owner.clone())
            .unwrap();
        drop(owner);
        assert!(!released.load(Ordering::SeqCst));
        assert_eq!(generator.reserve(3).unwrap().1, 0);
        let mut snapshot = [0; 17];
        generator
            .stream
            .state
            .write_portable(&mut snapshot)
            .unwrap();
        assert_eq!(u64::from_le_bytes(snapshot[9..].try_into().unwrap()), 3);
        drop(generator);
        assert!(released.load(Ordering::SeqCst));
    }

    #[test]
    fn portable_random_stream_rejects_invalid_bytes_without_advancing_the_owner() {
        let owner = generator();
        owner.reserve(5).unwrap();
        let mut baseline = [0; 17];
        owner.stream.state.write_portable(&mut baseline).unwrap();
        for invalid in [vec![], vec![0; 16], vec![0; 18], vec![2; 17], {
            let mut invalid = vec![0; 17];
            invalid[9] = 1;
            invalid
        }] {
            assert!(owner.stream.state.restore_portable(&invalid).is_err());
            let mut after = [0; 17];
            owner.stream.state.write_portable(&mut after).unwrap();
            assert_eq!(after, baseline);
        }
        let mut empty = [0; 17];
        Stream::default().write_portable(&mut empty).unwrap();
        owner.stream.state.restore_portable(&empty).unwrap();
        assert_eq!(owner.reserve(1).unwrap().1, 0);
    }
}
