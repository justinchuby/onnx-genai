//! Shared ONNX recurrent-network attribute and tensor contracts for native providers.

use onnx_runtime_ir::{Attribute, DataType, Node};

use crate::{EpError, Result, TensorMut, TensorView};

// RNN-22 added BF16 without changing the RNN-14 computation. Standalone nxrt
// supports it for both revisions; this does not change ONNX schema conformance.
pub const DTYPES: &[DataType] = &[
    DataType::Float16,
    DataType::Float32,
    DataType::Float64,
    DataType::BFloat16,
    DataType::Int32,
];

const INPUT_NAMES: [&str; 8] = [
    "X",
    "W",
    "R",
    "B",
    "sequence_lens",
    "initial_h",
    "initial_c",
    "P",
];

pub fn error(reason: impl std::fmt::Display) -> EpError {
    cell_error(CellKind::Rnn, reason)
}

pub fn cell_error(cell: CellKind, reason: impl std::fmt::Display) -> EpError {
    EpError::KernelFailed(format!("{}: {reason}", cell.name()))
}

#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(i32)]
pub enum CellKind {
    Rnn,
    Gru,
    Lstm,
}

impl CellKind {
    pub fn from_node(node: &Node) -> Option<Self> {
        if !node.is_default_domain() {
            return None;
        }
        match node.op_type.as_str() {
            "RNN" => Some(Self::Rnn),
            "GRU" => Some(Self::Gru),
            "LSTM" => Some(Self::Lstm),
            _ => None,
        }
    }

    pub const fn name(self) -> &'static str {
        match self {
            Self::Rnn => "RNN",
            Self::Gru => "GRU",
            Self::Lstm => "LSTM",
        }
    }

    pub const fn gates(self) -> usize {
        match self {
            Self::Rnn => 1,
            Self::Gru => 3,
            Self::Lstm => 4,
        }
    }

    pub const fn outputs(self) -> usize {
        match self {
            Self::Rnn | Self::Gru => 2,
            Self::Lstm => 3,
        }
    }

    const fn inputs(self) -> usize {
        match self {
            Self::Rnn | Self::Gru => 6,
            Self::Lstm => 8,
        }
    }

    const fn default_activations(self) -> &'static [&'static [u8]] {
        match self {
            Self::Rnn => &[b"Tanh"],
            Self::Gru => &[b"Sigmoid", b"Tanh"],
            Self::Lstm => &[b"Sigmoid", b"Tanh", b"Tanh"],
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(i32)]
pub enum ActivationKind {
    Tanh,
    Relu,
    Sigmoid,
    Affine,
    LeakyRelu,
    ThresholdedRelu,
    ScaledTanh,
    HardSigmoid,
    Elu,
    Softsign,
    Softplus,
}

#[derive(Clone, Copy)]
pub struct Activation {
    pub kind: ActivationKind,
    pub alpha: f32,
    pub beta: f32,
}

pub struct Config {
    pub cell: CellKind,
    pub batch_first: bool,
    pub directions: usize,
    pub reverse_first: bool,
    activations: [[Activation; 3]; 2],
    pub linear_before_reset: bool,
    pub input_forget: bool,
    pub clip: Option<f32>,
    hidden: Option<usize>,
}

impl Config {
    pub fn parse(node: &Node) -> Result<Self> {
        let cell = CellKind::from_node(node)
            .ok_or_else(|| error("expected an ONNX RNN, GRU, or LSTM node"))?;
        let (directions, reverse_first) = match node.attr("direction") {
            None => (1, false),
            Some(attr) => match attr.as_str() {
                Some("forward") => (1, false),
                Some("reverse") => (1, true),
                Some("bidirectional") => (2, false),
                _ => {
                    return Err(cell_error(
                        cell,
                        "direction must be forward, reverse, or bidirectional",
                    ));
                }
            },
        };
        let batch_first = match node.attr("layout") {
            None | Some(Attribute::Int(0)) => false,
            Some(Attribute::Int(1)) => true,
            _ => {
                return Err(cell_error(
                    cell,
                    "layout must be 0 (time-first) or 1 (batch-first)",
                ));
            }
        };
        let hidden = match node.attr("hidden_size") {
            None if cell == CellKind::Rnn => None,
            Some(Attribute::Int(size)) if *size > 0 => Some(
                usize::try_from(*size)
                    .map_err(|_| cell_error(cell, "hidden_size exceeds usize"))?,
            ),
            _ => {
                return Err(cell_error(
                    cell,
                    "hidden_size must be positive (optional only for RNN)",
                ));
            }
        };
        let clip = match node.attr("clip") {
            None => None,
            Some(Attribute::Float(value)) if *value >= 0.0 => Some(*value),
            _ => return Err(cell_error(cell, "clip must be a nonnegative float")),
        };
        if node.attr("layout").is_some() && node.local_opset().is_some_and(|opset| opset < 14) {
            return Err(cell_error(cell, "layout requires opset 14 or later"));
        }
        let mode = |name| match node.attr(name) {
            None => Ok(false),
            Some(Attribute::Int(value)) => Ok(*value != 0),
            _ => Err(cell_error(cell, format_args!("{name} must be an integer"))),
        };
        let linear_before_reset = cell == CellKind::Gru && mode("linear_before_reset")?;
        let input_forget = cell == CellKind::Lstm && mode("input_forget")?;
        let defaults = cell.default_activations();
        let total = defaults.len() * directions;
        let names = match node.attr("activations") {
            None => None,
            Some(Attribute::Strings(names)) if names.len() == total => Some(names),
            _ => {
                return Err(cell_error(
                    cell,
                    format!("activations must contain exactly {total} activation names"),
                ));
            }
        };
        let parameters = |name| match node.attr(name) {
            None => Ok(&[][..]),
            Some(Attribute::Floats(values)) if values.len() <= total => Ok(values.as_slice()),
            _ => Err(cell_error(
                cell,
                format!("{name} must contain at most {total} floats"),
            )),
        };
        // The lists contain coefficients for activations that consume them,
        // not placeholders for parameterless activations.
        let mut alphas = parameters("activation_alpha")?.iter().copied();
        let mut betas = parameters("activation_beta")?.iter().copied();
        use ActivationKind::*;
        let mut activations = [[Activation {
            kind: Tanh,
            alpha: 0.0,
            beta: 0.0,
        }; 3]; 2];
        for (dir, direction) in activations.iter_mut().take(directions).enumerate() {
            for (index, (&default, activation)) in defaults.iter().zip(direction).enumerate() {
                let slot = dir * defaults.len() + index;
                let name = names.map_or(default, |names| names[slot].as_slice());
                let (kind, alpha, beta) = match name {
                    b"Tanh" => (Tanh, 0.0, 0.0),
                    b"Relu" => (Relu, 0.0, 0.0),
                    b"Sigmoid" => (Sigmoid, 0.0, 0.0),
                    // Neither Affine nor ScaledTanh has a standalone ONNX
                    // schema defining defaults; match ORT's zero coefficients.
                    b"Affine" => (Affine, 0.0, 0.0),
                    b"LeakyRelu" => (LeakyRelu, 0.01, 0.0),
                    b"ThresholdedRelu" => (ThresholdedRelu, 1.0, 0.0),
                    b"ScaledTanh" => (ScaledTanh, 0.0, 0.0),
                    b"HardSigmoid" => (HardSigmoid, 0.2, 0.5),
                    b"Elu" => (Elu, 1.0, 0.0),
                    b"Softsign" => (Softsign, 0.0, 0.0),
                    b"Softplus" => (Softplus, 0.0, 0.0),
                    _ => {
                        return Err(cell_error(
                            cell,
                            format!(
                                "activations[{slot}] is not an ONNX recurrent activation: {:?}",
                                String::from_utf8_lossy(name)
                            ),
                        ));
                    }
                };
                *activation = Activation {
                    kind,
                    alpha: if matches!(
                        kind,
                        Affine | LeakyRelu | ThresholdedRelu | ScaledTanh | HardSigmoid | Elu
                    ) {
                        alphas.next().unwrap_or(alpha)
                    } else {
                        alpha
                    },
                    beta: if matches!(kind, Affine | ScaledTanh | HardSigmoid) {
                        betas.next().unwrap_or(beta)
                    } else {
                        beta
                    },
                };
            }
        }
        Ok(Self {
            cell,
            batch_first,
            directions,
            reverse_first,
            activations,
            linear_before_reset,
            input_forget,
            clip,
            hidden,
        })
    }

    pub fn activation(&self, direction: usize, slot: usize) -> Activation {
        self.activations[direction][slot]
    }

    pub fn geometry(&self, x: &[usize], r: &[usize]) -> Result<Geometry> {
        let &[first, second, input] = x else {
            return Err(cell_error(
                self.cell,
                format!("X must be rank 3; got {x:?}"),
            ));
        };
        let &[_, _, inferred_hidden] = r else {
            return Err(cell_error(
                self.cell,
                format!("R must be rank 3; got {r:?}"),
            ));
        };
        let (batch, time) = if self.batch_first {
            (first, second)
        } else {
            (second, first)
        };
        let hidden = self.hidden.unwrap_or(inferred_hidden);
        Ok(Geometry {
            batch,
            time,
            input,
            hidden,
            directions: self.directions,
            batch_first: self.batch_first,
        })
    }

    pub fn validate(&self, inputs: &[TensorView], outputs: &[TensorMut]) -> Result<Geometry> {
        self.validate_types(inputs.iter().map(|t| {
            if t.is_absent() {
                DataType::Undefined
            } else {
                t.dtype
            }
        }))?;
        if outputs.len() > self.cell.outputs() {
            return Err(cell_error(
                self.cell,
                format_args!("expected at most {} output slots", self.cell.outputs()),
            ));
        }
        let g = self.geometry(inputs[0].shape, inputs[2].shape)?;
        let expected = self.input_shapes(&g)?;
        let state = g.state_shape();
        let check = |name: &str, got: &[usize], expected: &[usize], dtype: DataType| {
            if got != expected {
                return Err(cell_error(
                    self.cell,
                    format!("{name} shape must be {expected:?}; got {got:?}"),
                ));
            }
            if !got.contains(&0)
                && got
                    .iter()
                    .try_fold(dtype.byte_size(), |p, &d| p.checked_mul(d))
                    .is_none()
            {
                return Err(cell_error(
                    self.cell,
                    format!("{name} byte size overflows for shape {got:?}"),
                ));
            }
            Ok(())
        };
        for (i, tensor) in inputs.iter().enumerate().filter(|(_, t)| !t.is_absent()) {
            check(INPUT_NAMES[i], tensor.shape, &expected[i], tensor.dtype)?;
        }
        for (i, tensor) in outputs.iter().enumerate().filter(|(_, t)| !t.is_absent()) {
            let (name, shape): (_, &[usize]) = if i == 0 {
                ("Y", &g.sequence_shape())
            } else {
                (if i == 1 { "Y_h" } else { "Y_c" }, &state)
            };
            if tensor.dtype != inputs[0].dtype {
                return Err(cell_error(
                    self.cell,
                    format!(
                        "{name} dtype {:?} must match X dtype {:?}",
                        tensor.dtype, inputs[0].dtype
                    ),
                ));
            }
            check(name, tensor.shape, shape, tensor.dtype)?;
        }
        Ok(g)
    }

    pub fn input_shapes(&self, g: &Geometry) -> Result<[Vec<usize>; 8]> {
        let gates = g
            .hidden
            .checked_mul(self.cell.gates())
            .ok_or_else(|| cell_error(self.cell, "hidden_size times gate count overflows"))?;
        let bias = gates
            .checked_mul(2)
            .ok_or_else(|| cell_error(self.cell, "bias shape overflows"))?;
        let peepholes = g
            .hidden
            .checked_mul(3)
            .ok_or_else(|| cell_error(self.cell, "peephole shape overflows"))?;
        let x = if g.batch_first {
            vec![g.batch, g.time, g.input]
        } else {
            vec![g.time, g.batch, g.input]
        };
        Ok([
            x,
            vec![g.directions, gates, g.input],
            vec![g.directions, gates, g.hidden],
            vec![g.directions, bias],
            vec![g.batch],
            g.state_shape().to_vec(),
            g.state_shape().to_vec(),
            vec![g.directions, peepholes],
        ])
    }

    pub fn validate_types(&self, dtypes: impl ExactSizeIterator<Item = DataType>) -> Result<()> {
        if !(3..=self.cell.inputs()).contains(&dtypes.len()) {
            return Err(cell_error(
                self.cell,
                format_args!(
                    "expected X, W, R and at most {} optional inputs",
                    self.cell.inputs() - 3
                ),
            ));
        }
        let mut x = DataType::Undefined;
        for (i, dtype) in dtypes.enumerate() {
            if i == 0 {
                x = dtype;
                if !matches!(
                    x,
                    DataType::Float16 | DataType::BFloat16 | DataType::Float32 | DataType::Float64
                ) {
                    return Err(cell_error(
                        self.cell,
                        format!("X must be Float16, BFloat16, Float32, or Float64; got {x:?}"),
                    ));
                }
            } else if i < 3 || dtype != DataType::Undefined {
                let expected = if i == 4 { DataType::Int32 } else { x };
                if dtype != expected {
                    return Err(cell_error(
                        self.cell,
                        format!(
                            "{} dtype must be {expected:?}; got {dtype:?}",
                            INPUT_NAMES[i]
                        ),
                    ));
                }
            }
        }
        Ok(())
    }
}

pub fn unsupported_reason(node: &Node, dtypes: &[DataType]) -> Option<String> {
    CellKind::from_node(node)?;
    Config::parse(node)
        .and_then(|config| config.validate_types(dtypes.iter().copied()))
        .err()
        .map(|err| err.to_string())
}

pub fn sequence_length(time: usize, batch: usize, length: i32) -> Result<usize> {
    usize::try_from(length)
        .ok()
        .filter(|&n| n <= time)
        .ok_or_else(|| {
            error(format!(
                "sequence_lens[{batch}] is {length}; expected a value in 0..={time}"
            ))
        })
}

pub struct Geometry {
    pub batch: usize,
    pub time: usize,
    pub input: usize,
    pub hidden: usize,
    pub directions: usize,
    pub batch_first: bool,
}

impl Geometry {
    pub fn state_shape(&self) -> [usize; 3] {
        if self.batch_first {
            [self.batch, self.directions, self.hidden]
        } else {
            [self.directions, self.batch, self.hidden]
        }
    }

    pub fn sequence_shape(&self) -> [usize; 4] {
        if self.batch_first {
            [self.batch, self.time, self.directions, self.hidden]
        } else {
            [self.time, self.directions, self.batch, self.hidden]
        }
    }
}
