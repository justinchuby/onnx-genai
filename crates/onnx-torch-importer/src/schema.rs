//! Typed `serde::Deserialize` mirror of PyTorch 2.15's ExportedProgram JSON schema
//! (`torch/_export/serde/schema.py`, schema v8.x).

use std::collections::BTreeMap;

use onnx_runtime_ir::DataType;
use serde::de::{self, Deserializer, Visitor};
use serde::{Deserialize, Serialize};

use crate::error::{ImportError, Result};

/// PyTorch serialized `ScalarType` (`torch/_export/serde/schema.py`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize)]
#[repr(i32)]
pub enum ScalarType {
    Unknown = 0,
    Byte = 1,
    Char = 2,
    Short = 3,
    Int = 4,
    Long = 5,
    Half = 6,
    Float = 7,
    Double = 8,
    ComplexHalf = 9,
    ComplexFloat = 10,
    ComplexDouble = 11,
    Bool = 12,
    BFloat16 = 13,
    Uint16 = 28,
    Float8E4M3FN = 29,
    Float8E5M2 = 30,
    Float8E4M3FNUZ = 31,
    Float8E5M2FNUZ = 32,
    Float8E8M0FNU = 33,
    Uint32 = 34,
    Uint64 = 35,
}

impl ScalarType {
    /// Convert from raw schema integer discriminant.
    pub fn from_i32(raw: i32) -> Option<Self> {
        Some(match raw {
            0 => Self::Unknown,
            1 => Self::Byte,
            2 => Self::Char,
            3 => Self::Short,
            4 => Self::Int,
            5 => Self::Long,
            6 => Self::Half,
            7 => Self::Float,
            8 => Self::Double,
            9 => Self::ComplexHalf,
            10 => Self::ComplexFloat,
            11 => Self::ComplexDouble,
            12 => Self::Bool,
            13 => Self::BFloat16,
            28 => Self::Uint16,
            29 => Self::Float8E4M3FN,
            30 => Self::Float8E5M2,
            31 => Self::Float8E4M3FNUZ,
            32 => Self::Float8E5M2FNUZ,
            33 => Self::Float8E8M0FNU,
            34 => Self::Uint32,
            35 => Self::Uint64,
            _ => return None,
        })
    }

    /// Raw integer code in `torch._export.serde.schema.ScalarType`.
    pub const fn as_i32(self) -> i32 {
        self as i32
    }

    /// Whether this is a complex floating-point type.
    pub const fn is_complex(self) -> bool {
        matches!(
            self,
            Self::ComplexHalf | Self::ComplexFloat | Self::ComplexDouble
        )
    }

    /// Byte size per element in raw PyTorch storage.
    pub const fn element_byte_size(self) -> Option<usize> {
        Some(match self {
            Self::Byte
            | Self::Char
            | Self::Bool
            | Self::Float8E4M3FN
            | Self::Float8E5M2
            | Self::Float8E4M3FNUZ
            | Self::Float8E5M2FNUZ
            | Self::Float8E8M0FNU => 1,
            Self::Short | Self::Half | Self::BFloat16 | Self::Uint16 => 2,
            Self::Int | Self::Float | Self::Uint32 | Self::ComplexHalf => 4,
            Self::Long | Self::Double | Self::Uint64 | Self::ComplexFloat => 8,
            Self::ComplexDouble => 16,
            Self::Unknown => return None,
        })
    }

    /// Byte size of one scalar component when byte-swapping big-endian payloads.
    /// Complex values swap each real/imag lane independently.
    pub const fn swap_lane_bytes(self) -> usize {
        match self {
            Self::ComplexHalf => 2,
            Self::ComplexFloat => 4,
            Self::ComplexDouble => 8,
            other => match other.element_byte_size() {
                Some(n) => n,
                None => 1,
            },
        }
    }

    /// Map to ONNX IR [`DataType`] using the unpacked real-component representation
    /// for complex tensors (`[..., 2]` of `Float16`/`Float32`/`Float64`).
    pub fn to_onnx_storage_dtype(self, context: &str) -> Result<DataType> {
        Ok(match self {
            Self::Byte => DataType::Uint8,
            Self::Char => DataType::Int8,
            Self::Short => DataType::Int16,
            Self::Int => DataType::Int32,
            Self::Long => DataType::Int64,
            Self::Half | Self::ComplexHalf => DataType::Float16,
            Self::Float | Self::ComplexFloat => DataType::Float32,
            Self::Double | Self::ComplexDouble => DataType::Float64,
            Self::Bool => DataType::Bool,
            Self::BFloat16 => DataType::BFloat16,
            Self::Uint16 => DataType::Uint16,
            Self::Uint32 => DataType::Uint32,
            Self::Uint64 => DataType::Uint64,
            Self::Float8E4M3FN => DataType::Float8E4M3FN,
            Self::Float8E5M2 => DataType::Float8E5M2,
            Self::Float8E4M3FNUZ => DataType::Float8E4M3FNUZ,
            Self::Float8E5M2FNUZ => DataType::Float8E5M2FNUZ,
            Self::Float8E8M0FNU => DataType::Float8E8M0,
            Self::Unknown => {
                return Err(ImportError::UnsupportedDtype {
                    context: context.to_string(),
                    scalar_type: self.as_i32(),
                });
            }
        })
    }
}

impl<'de> Deserialize<'de> for ScalarType {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        let raw = i32::deserialize(deserializer)?;
        ScalarType::from_i32(raw).ok_or_else(|| {
            de::Error::custom(format!(
                "unknown PyTorch ScalarType discriminant {raw}; expected a schema v8.x ScalarType integer"
            ))
        })
    }
}

/// PyTorch serialized `Layout`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize)]
#[repr(i32)]
pub enum Layout {
    #[default]
    Unknown = 0,
    SparseCoo = 1,
    SparseCsr = 2,
    SparseCsc = 3,
    SparseBsr = 4,
    SparseBsc = 5,
    Mkldnn = 6,
    Strided = 7,
}

impl<'de> Deserialize<'de> for Layout {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        let raw = i32::deserialize(deserializer)?;
        Ok(match raw {
            0 => Self::Unknown,
            1 => Self::SparseCoo,
            2 => Self::SparseCsr,
            3 => Self::SparseCsc,
            4 => Self::SparseBsr,
            5 => Self::SparseBsc,
            6 => Self::Mkldnn,
            7 => Self::Strided,
            other => {
                return Err(de::Error::custom(format!(
                    "unknown PyTorch Layout discriminant {other}"
                )));
            }
        })
    }
}

/// PyTorch serialized `MemoryFormat`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize)]
#[repr(i32)]
pub enum MemoryFormat {
    #[default]
    Unknown = 0,
    ContiguousFormat = 1,
    ChannelsLast = 2,
    ChannelsLast3d = 3,
    PreserveFormat = 4,
}

impl<'de> Deserialize<'de> for MemoryFormat {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        let raw = i32::deserialize(deserializer)?;
        Ok(match raw {
            0 => Self::Unknown,
            1 => Self::ContiguousFormat,
            2 => Self::ChannelsLast,
            3 => Self::ChannelsLast3d,
            4 => Self::PreserveFormat,
            other => {
                return Err(de::Error::custom(format!(
                    "unknown PyTorch MemoryFormat discriminant {other}"
                )));
            }
        })
    }
}

/// PyTorch serialized `ArgumentKind`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize)]
#[repr(i32)]
pub enum ArgumentKind {
    #[default]
    Unknown = 0,
    Positional = 1,
    Keyword = 2,
}

impl<'de> Deserialize<'de> for ArgumentKind {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        let raw = i32::deserialize(deserializer)?;
        Ok(match raw {
            0 => Self::Unknown,
            1 => Self::Positional,
            2 => Self::Keyword,
            other => {
                return Err(de::Error::custom(format!(
                    "unknown PyTorch ArgumentKind discriminant {other}"
                )));
            }
        })
    }
}

/// Deserialize a JSON float that may also be PyTorch's `"Infinity"`, `"-Infinity"`, or `"NaN"`.
fn deserialize_py_f64<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> std::result::Result<f64, D::Error> {
    struct PyFloatVisitor;
    impl Visitor<'_> for PyFloatVisitor {
        type Value = f64;
        fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("a JSON number or one of \"Infinity\", \"-Infinity\", \"NaN\"")
        }
        fn visit_f64<E: de::Error>(self, v: f64) -> std::result::Result<f64, E> {
            Ok(v)
        }
        fn visit_i64<E: de::Error>(self, v: i64) -> std::result::Result<f64, E> {
            Ok(v as f64)
        }
        fn visit_u64<E: de::Error>(self, v: u64) -> std::result::Result<f64, E> {
            Ok(v as f64)
        }
        fn visit_str<E: de::Error>(self, v: &str) -> std::result::Result<f64, E> {
            match v {
                "Infinity" | "inf" | "+inf" => Ok(f64::INFINITY),
                "-Infinity" | "-inf" => Ok(f64::NEG_INFINITY),
                "NaN" | "nan" => Ok(f64::NAN),
                other => other.parse::<f64>().map_err(de::Error::custom),
            }
        }
    }
    deserializer.deserialize_any(PyFloatVisitor)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
#[serde(transparent)]
pub struct PyFloat(pub f64);

impl<'de> Deserialize<'de> for PyFloat {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        deserialize_py_f64(deserializer).map(PyFloat)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize)]
pub struct Device {
    #[serde(rename = "type")]
    pub device_type: String,
    #[serde(default)]
    pub index: Option<i64>,
}

#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum SymExprHint {
    AsInt(i64),
    AsBool(bool),
    AsFloat(PyFloat),
}

#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
pub struct SymExpr {
    pub expr_str: String,
    #[serde(default)]
    pub hint: Option<SymExprHint>,
}

#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum SymInt {
    AsExpr(SymExpr),
    AsInt(i64),
}

impl SymInt {
    pub fn as_concrete(&self) -> Option<i64> {
        match self {
            Self::AsInt(v) => Some(*v),
            Self::AsExpr(_) => None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum SymFloat {
    AsExpr(SymExpr),
    AsFloat(PyFloat),
}

#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum SymBool {
    AsExpr(SymExpr),
    AsBool(bool),
}

#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
pub struct TensorMeta {
    pub dtype: ScalarType,
    pub sizes: Vec<SymInt>,
    #[serde(default)]
    pub requires_grad: bool,
    pub device: Device,
    #[serde(default)]
    pub strides: Vec<SymInt>,
    #[serde(default = "default_zero_symint")]
    pub storage_offset: SymInt,
    #[serde(default)]
    pub layout: Layout,
}

fn default_zero_symint() -> SymInt {
    SymInt::AsInt(0)
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum SymIntArgument {
    AsName(String),
    AsInt(i64),
}

#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum SymFloatArgument {
    AsName(String),
    AsFloat(PyFloat),
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum SymBoolArgument {
    AsName(String),
    AsBool(bool),
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize)]
pub struct TensorArgument {
    pub name: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize)]
pub struct TokenArgument {
    pub name: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum OptionalTensorArgument {
    AsTensor(TensorArgument),
    AsNone(bool),
}

#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
pub struct GraphArgument {
    pub name: String,
    pub graph: Box<Graph>,
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize)]
pub struct CustomObjArgument {
    pub name: String,
    pub class_fqn: String,
}

#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
pub struct ComplexValue {
    pub real: PyFloat,
    pub imag: PyFloat,
}

#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Argument {
    AsNone(bool),
    AsTensor(TensorArgument),
    AsTensors(Vec<TensorArgument>),
    AsInt(i64),
    AsInts(Vec<i64>),
    AsFloat(PyFloat),
    AsFloats(Vec<PyFloat>),
    AsString(String),
    AsStrings(Vec<String>),
    AsSymInt(SymIntArgument),
    AsSymInts(Vec<SymIntArgument>),
    AsScalarType(ScalarType),
    AsMemoryFormat(MemoryFormat),
    AsLayout(Layout),
    AsDevice(Device),
    AsBool(bool),
    AsBools(Vec<bool>),
    AsSymBool(SymBoolArgument),
    AsSymBools(Vec<SymBoolArgument>),
    AsGraph(GraphArgument),
    AsOptionalTensors(Vec<OptionalTensorArgument>),
    AsCustomObj(CustomObjArgument),
    AsOperator(String),
    AsSymFloat(SymFloatArgument),
    AsSymFloats(Vec<SymFloatArgument>),
    AsOptionalTensor(OptionalTensorArgument),
    AsComplex(ComplexValue),
    AsNestedTensors(Vec<Vec<TensorArgument>>),
    AsIntLists(Vec<Vec<i64>>),
    AsStringToArgument(BTreeMap<String, Argument>),
    AsFloatLists(Vec<Vec<PyFloat>>),
}

impl Argument {
    pub fn as_tensor_name(&self) -> Option<&str> {
        match self {
            Self::AsTensor(t) => Some(&t.name),
            Self::AsOptionalTensor(OptionalTensorArgument::AsTensor(t)) => Some(&t.name),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
pub struct NamedArgument {
    pub name: String,
    pub arg: Argument,
    #[serde(default)]
    pub kind: Option<ArgumentKind>,
}

#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
pub struct Node {
    pub target: String,
    #[serde(default)]
    pub inputs: Vec<NamedArgument>,
    #[serde(default)]
    pub outputs: Vec<Argument>,
    #[serde(default)]
    pub metadata: BTreeMap<String, String>,
    #[serde(default)]
    pub is_hop_single_tensor_return: Option<bool>,
    #[serde(default)]
    pub name: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
pub struct Graph {
    #[serde(default)]
    pub inputs: Vec<Argument>,
    #[serde(default)]
    pub outputs: Vec<Argument>,
    #[serde(default)]
    pub nodes: Vec<Node>,
    #[serde(default)]
    pub tensor_values: BTreeMap<String, TensorMeta>,
    #[serde(default)]
    pub sym_int_values: BTreeMap<String, SymInt>,
    #[serde(default)]
    pub sym_bool_values: BTreeMap<String, SymBool>,
    #[serde(default)]
    pub is_single_tensor_return: bool,
    #[serde(default)]
    pub custom_obj_values: BTreeMap<String, CustomObjArgument>,
    #[serde(default)]
    pub sym_float_values: BTreeMap<String, SymFloat>,
}

#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
pub struct UserInputSpec {
    pub arg: Argument,
}

#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ConstantValue {
    AsNone(bool),
    AsInt(i64),
    AsFloat(PyFloat),
    AsString(String),
    AsBool(bool),
}

#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
pub struct InputToConstantInputSpec {
    pub name: String,
    pub value: ConstantValue,
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize)]
pub struct InputToParameterSpec {
    pub arg: TensorArgument,
    pub parameter_name: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize)]
pub struct InputToBufferSpec {
    pub arg: TensorArgument,
    pub buffer_name: String,
    pub persistent: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize)]
pub struct InputToTensorConstantSpec {
    pub arg: TensorArgument,
    pub tensor_constant_name: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize)]
pub struct InputToCustomObjSpec {
    pub arg: CustomObjArgument,
    pub custom_obj_name: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize)]
pub struct InputTokenSpec {
    pub arg: TokenArgument,
}

#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum InputSpec {
    UserInput(UserInputSpec),
    Parameter(InputToParameterSpec),
    Buffer(InputToBufferSpec),
    TensorConstant(InputToTensorConstantSpec),
    CustomObj(InputToCustomObjSpec),
    Token(InputTokenSpec),
    ConstantInput(InputToConstantInputSpec),
}

#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
pub struct UserOutputSpec {
    pub arg: Argument,
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize)]
pub struct LossOutputSpec {
    pub arg: TensorArgument,
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize)]
pub struct BufferMutationSpec {
    pub arg: TensorArgument,
    pub buffer_name: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize)]
pub struct ParameterMutationSpec {
    pub arg: TensorArgument,
    pub parameter_name: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize)]
pub struct GradientToParameterSpec {
    pub arg: TensorArgument,
    pub parameter_name: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize)]
pub struct GradientToUserInputSpec {
    pub arg: TensorArgument,
    pub user_input_name: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize)]
pub struct UserInputMutationSpec {
    pub arg: TensorArgument,
    pub user_input_name: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize)]
pub struct OutputTokenSpec {
    pub arg: TokenArgument,
}

#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum OutputSpec {
    UserOutput(UserOutputSpec),
    LossOutput(LossOutputSpec),
    BufferMutation(BufferMutationSpec),
    GradientToParameter(GradientToParameterSpec),
    GradientToUserInput(GradientToUserInputSpec),
    UserInputMutation(UserInputMutationSpec),
    Token(OutputTokenSpec),
    ParameterMutation(ParameterMutationSpec),
}

#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
pub struct GraphSignature {
    #[serde(default)]
    pub input_specs: Vec<InputSpec>,
    #[serde(default)]
    pub output_specs: Vec<OutputSpec>,
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize)]
pub struct RangeConstraint {
    #[serde(default)]
    pub min_val: Option<i64>,
    #[serde(default)]
    pub max_val: Option<i64>,
}

#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
pub struct ModuleCallSignature {
    #[serde(default)]
    pub inputs: Vec<Argument>,
    #[serde(default)]
    pub outputs: Vec<Argument>,
    #[serde(default)]
    pub in_spec: String,
    #[serde(default)]
    pub out_spec: String,
    #[serde(default)]
    pub forward_arg_names: Option<Vec<String>>,
}

#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
pub struct ModuleCallEntry {
    pub fqn: String,
    #[serde(default)]
    pub signature: Option<ModuleCallSignature>,
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize)]
pub struct NamedTupleDef {
    #[serde(default)]
    pub field_names: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
pub struct GraphModule {
    pub graph: Graph,
    pub signature: GraphSignature,
    #[serde(default)]
    pub module_call_graph: Vec<ModuleCallEntry>,
    #[serde(default)]
    pub metadata: BTreeMap<String, String>,
    #[serde(default)]
    pub treespec_namedtuple_fields: BTreeMap<String, NamedTupleDef>,
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize)]
pub struct SchemaVersion {
    pub major: i64,
    pub minor: i64,
}

#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
pub struct ExportedProgram {
    pub graph_module: GraphModule,
    #[serde(default)]
    pub opset_version: BTreeMap<String, i64>,
    #[serde(default)]
    pub range_constraints: BTreeMap<String, RangeConstraint>,
    pub schema_version: SchemaVersion,
    #[serde(default)]
    pub verifiers: Vec<String>,
    #[serde(default)]
    pub torch_version: String,
    #[serde(default)]
    pub guards_code: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
pub struct PayloadMeta {
    pub path_name: String,
    #[serde(default)]
    pub is_param: bool,
    #[serde(default)]
    pub use_pickle: bool,
    #[serde(default)]
    pub tensor_meta: Option<TensorMeta>,
}

#[derive(Debug, Clone, Default, PartialEq, Deserialize, Serialize)]
pub struct PayloadConfig {
    #[serde(default)]
    pub config: BTreeMap<String, PayloadMeta>,
}
