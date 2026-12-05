//! Reusable raw token lookup, feature splice and actual sequence positions.
//! Only tasks bind named ABI ports. Modules pass graph-owned Value handles.
use crate::{
    MobiusError, Result,
    builder::{GraphBuilder, Input, Limits, Module, OpBuilder, Parameter, Value},
    component::GraphArtifact,
    nn,
};
use onnx_runtime_ir::{Attribute, DataType, TensorData};
#[derive(Clone, Copy)]
pub enum SequenceAssembly {
    Tokens,
    InsertFeatures { rows: usize },
}
#[derive(Clone)]
pub struct TokenEmbedding {
    table: Parameter,
}
impl TokenEmbedding {
    pub fn new(table: Parameter) -> Result<Self> {
        let binding = table.binding();
        if binding.logical_shape.len() != 2 || binding.logical_shape.contains(&0) {
            return Err(MobiusError::InvalidArgument(
                "token embedding parameter must have positive [vocabulary,hidden] logical geometry"
                    .into(),
            ));
        }
        Ok(Self { table })
    }
}
impl Module for TokenEmbedding {
    type Inputs = Value;
    type Outputs = Value;
    fn forward(&self, op: &mut OpBuilder<'_>, ids: Value) -> Result<Value> {
        op.type_info(&ids)?;

        let table = nn::read_parameter(op, &self.table, DataType::Float32)?;
        op.onnx(
            "Gather",
            &[Input::Value(&table), Input::Value(&ids)],
            &[("axis", Attribute::Int(0))],
        )
    }
}
pub struct FeatureSpan {
    pub features: Value,
    pub insert_at: Value,
    pub iteration: Value,
}
pub struct SpliceInputs {
    pub embeddings: Value,
    pub span: FeatureSpan,
}
#[derive(Clone)]
pub struct FeatureSplice {
    rows: i64,
}
impl FeatureSplice {
    pub fn new(rows: usize) -> Result<Self> {
        let rows = i64::try_from(rows).map_err(|_| {
            MobiusError::InvalidArgument("feature span row count exceeds int64".into())
        })?;
        if rows <= 0 {
            return Err(MobiusError::InvalidArgument(
                "feature span row count must be positive".into(),
            ));
        }
        Ok(Self { rows })
    }
}
impl Module for FeatureSplice {
    type Inputs = SpliceInputs;
    type Outputs = Value;
    fn forward(&self, op: &mut OpBuilder<'_>, input: SpliceInputs) -> Result<Value> {
        op.type_info(&input.embeddings)?;
        op.type_info(&input.span.features)?;
        op.type_info(&input.span.insert_at)?;
        op.type_info(&input.span.iteration)?;

        let first = op.onnx(
            "Equal",
            &[Input::Value(&input.span.iteration), Input::I64(0)],
            &[],
        )?;
        let insertion = op.onnx(
            "Where",
            &[
                Input::Value(&first),
                Input::Value(&input.span.insert_at),
                Input::Ints(&[0]),
            ],
            &[],
        )?;
        let count = op.onnx(
            "Where",
            &[
                Input::Value(&first),
                Input::Ints(&[self.rows]),
                Input::Ints(&[0]),
            ],
            &[],
        )?;
        let prefix = op.onnx(
            "Slice",
            &[
                Input::Value(&input.embeddings),
                Input::Ints(&[0]),
                Input::Value(&insertion),
                Input::Ints(&[1]),
            ],
            &[],
        )?;
        let suffix = op.onnx(
            "Slice",
            &[
                Input::Value(&input.embeddings),
                Input::Value(&insertion),
                Input::Ints(&[i64::MAX]),
                Input::Ints(&[1]),
            ],
            &[],
        )?;
        let features = op.onnx(
            "Slice",
            &[
                Input::Value(&input.span.features),
                Input::Ints(&[0]),
                Input::Value(&count),
                Input::Ints(&[0]),
            ],
            &[],
        )?;
        let features = op.onnx(
            "Unsqueeze",
            &[Input::Value(&features), Input::Ints(&[0])],
            &[],
        )?;
        op.onnx(
            "Concat",
            &[
                Input::Value(&prefix),
                Input::Value(&features),
                Input::Value(&suffix),
            ],
            &[("axis", Attribute::Int(1))],
        )
    }
}
pub struct PositionInputs {
    pub embeddings: Value,
    pub offset: Value,
}
pub struct PositionValues {
    pub positions: Value,
    pub next_offset: Value,
}
#[derive(Clone, Copy)]
pub struct SequencePositions;
impl Module for SequencePositions {
    type Inputs = PositionInputs;
    type Outputs = PositionValues;
    fn forward(&self, op: &mut OpBuilder<'_>, input: PositionInputs) -> Result<PositionValues> {
        op.type_info(&input.embeddings)?;
        op.type_info(&input.offset)?;

        let shape = op.shape(&input.embeddings)?;
        let length = op.onnx(
            "Gather",
            &[Input::Value(&shape), Input::I64(1)],
            &[("axis", Attribute::Int(0))],
        )?;
        let end = op.add(&input.offset, &length)?;
        let positions = op.onnx(
            "Range",
            &[
                Input::Value(&input.offset),
                Input::Value(&end),
                Input::I64(1),
            ],
            &[],
        )?;
        let positions = op.onnx(
            "Unsqueeze",
            &[Input::Value(&positions), Input::Ints(&[0])],
            &[],
        )?;
        Ok(PositionValues {
            positions,
            next_offset: end,
        })
    }
}
pub struct EmbeddingInputs {
    pub token_ids: Value,
    pub position_offset: Value,
    pub span: Option<FeatureSpan>,
}
pub struct EmbeddingValues {
    pub embeddings: Value,
    pub positions: Value,
    pub next_offset: Value,
}
#[derive(Clone)]
pub struct EmbeddingAssembler {
    pub lookup: TokenEmbedding,
    pub splice: Option<FeatureSplice>,
}
impl EmbeddingAssembler {
    pub fn new(table: Parameter, assembly: SequenceAssembly) -> Result<Self> {
        Ok(Self {
            lookup: TokenEmbedding::new(table)?,
            splice: match assembly {
                SequenceAssembly::Tokens => None,
                SequenceAssembly::InsertFeatures { rows } => Some(FeatureSplice::new(rows)?),
            },
        })
    }
}
impl Module for EmbeddingAssembler {
    type Inputs = EmbeddingInputs;
    type Outputs = EmbeddingValues;
    fn forward(&self, op: &mut OpBuilder<'_>, input: EmbeddingInputs) -> Result<EmbeddingValues> {
        op.type_info(&input.token_ids)?;
        op.type_info(&input.position_offset)?;
        if let Some(span) = &input.span {
            op.type_info(&span.features)?;
            op.type_info(&span.insert_at)?;
            op.type_info(&span.iteration)?;
        }

        if self.splice.is_some() != input.span.is_some() {
            return Err(MobiusError::InvalidArgument("embedding module's feature span inputs disagree with its resolved assembly contract".into()));
        }
        let embeddings = self.lookup.forward(op, input.token_ids)?;
        let embeddings = match (&self.splice, input.span) {
            (Some(splice), Some(span)) => splice.forward(op, SpliceInputs { embeddings, span })?,
            (None, None) => embeddings,
            _ => unreachable!("assembly contract checked"),
        };
        let positions = SequencePositions.forward(
            op,
            PositionInputs {
                embeddings: embeddings.clone(),
                offset: input.position_offset,
            },
        )?;
        Ok(EmbeddingValues {
            embeddings,
            positions: positions.positions,
            next_offset: positions.next_offset,
        })
    }
}
/// Public component ABI binding, separate from reusable module computation.
pub struct EmbeddingTask;
impl EmbeddingTask {
    pub fn build(self, module: &EmbeddingAssembler, limits: Limits) -> Result<GraphArtifact> {
        let mut graph = GraphBuilder::new(limits);
        let tokens = graph.symbol("text_tokens")?;
        let ids = graph.input("token_ids", DataType::Int64, vec![1.into(), tokens])?;
        // Workflow scalar cells use one-element shared tensors. Lower that
        // public ABI to a rank-zero value for the reusable Range computation.
        let offset = graph.input("position_offset", DataType::Int64, vec![1.into()])?;
        let offset = graph.ops().reshape_to(&offset, &[])?;
        let span = if module.splice.is_some() {
            let rows = graph.symbol("source_features")?;
            Some(FeatureSpan {
                features: graph.input(
                    "features",
                    DataType::Float32,
                    vec![rows, module.lookup.table.binding().logical_shape[1].into()],
                )?,
                insert_at: graph.input("insert_at", DataType::Int64, vec![1.into()])?,
                iteration: graph.input("iteration", DataType::Int64, vec![1.into()])?,
            })
        } else {
            None
        };
        let outputs = module.forward(
            &mut graph.ops(),
            EmbeddingInputs {
                token_ids: ids,
                position_offset: offset,
                span,
            },
        )?;
        graph.output("inputs_embeds", &outputs.embeddings)?;
        graph.output("position_ids", &outputs.positions)?;
        let next_offset = graph.ops().reshape_to(&outputs.next_offset, &[1])?;
        graph.output("next_position", &next_offset)?;
        Ok(GraphArtifact {
            graph: graph.finish()?,
            source_bindings: vec![module.lookup.table.binding().clone()],
        })
    }
}
#[derive(Clone)]
pub struct EmptyFeatures {
    hidden: usize,
}
impl EmptyFeatures {
    pub fn new(hidden: usize) -> Result<Self> {
        if hidden == 0 {
            return Err(MobiusError::InvalidArgument(
                "empty feature sequence requires its actual positive feature width".into(),
            ));
        }
        Ok(Self { hidden })
    }
}
impl Module for EmptyFeatures {
    type Inputs = ();
    type Outputs = Value;
    fn forward(&self, op: &mut OpBuilder<'_>, (): ()) -> Result<Value> {
        op.constant(&TensorData::from_raw(
            DataType::Float32,
            vec![0, self.hidden],
            vec![],
        ))
    }
}
pub struct EmptyFeaturesTask;
impl EmptyFeaturesTask {
    pub fn build(self, module: &EmptyFeatures, limits: Limits) -> Result<GraphArtifact> {
        let mut graph = GraphBuilder::new(limits);
        let features = module.forward(&mut graph.ops(), ())?;
        graph.output("features", &features)?;
        Ok(GraphArtifact {
            graph: graph.finish()?,
            source_bindings: vec![],
        })
    }
}
