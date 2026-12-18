//! Versioned, serialized ggml graph operations and their execution lowering.

use crate::{
    Attribute, DataType, Graph, Node, NodeId, RUNTIME_DOMAIN, TensorData, ValueId, WeightRef,
    dequantize_packed::Metadata, packed_matmul, quantized_grouped,
};

mod add_id;
mod arithmetic;
mod attention_back;
mod col2im;
mod conv2d;
mod conv_transpose;
mod delta_attention;
mod dense_projection;
pub mod geometry;
mod grouped_attention;
mod hyper_connections;
pub mod im2col;
mod layout;
pub mod movement;
pub mod normalization;
mod optimizer_step;
mod out_prod;
pub mod pooling;
mod portable;
mod portable_body;
mod portable_norm;
mod portable_parallel;
mod portable_pool;
mod portable_q8;
mod portable_reduce;
mod portable_requantize;
mod portable_routed;
mod portable_selection;
mod portable_unary;
mod portable_upscale;
mod quantized;
mod recurrent;
pub mod reduction;
mod relative_position;
mod rope;
mod rows;
pub mod selection;
mod signal;
mod softmax;
mod solve_tri;
mod sparse_attention;
mod ssm_scan;
mod strided_update;
mod training_loss;
pub mod unary;
mod windows;
pub use portable::lower_portable_body;
pub use quantized::{DEQUANTIZE, GET_ROWS, MUL_MAT_ID_SWIGLU, PACKED_EXPERT_MLP, PARALLEL_MUL_MAT};

pub const DOMAIN: &str = "ai.ggml";
pub const VERSION: u64 = 1;
pub const FLASH_ATTN_BACK: &str = "FlashAttnBack";
pub const FLASH_ATTN_EXT: &str = "FlashAttnExt";
pub const FLASH_ATTN_EXT_ROWS: &str = "FlashAttnExtRows";
pub const FLASH_ATTN_EXT_GROUPED_ROWS: &str = "FlashAttnExtGroupedRows";
pub const GATED_DELTA_NET: &str = "GatedDeltaNet";
pub const GATED_DELTA_NET_REPLAY: &str = "GatedDeltaNetReplay";
pub const RWKV_WKV6: &str = "RwkvWkv6";
pub const RWKV_WKV7: &str = "RwkvWkv7";
pub const GATED_LINEAR_ATTN: &str = "GatedLinearAttn";
pub const DSV4_HC_COMB: &str = "Dsv4HcComb";
pub const DSV4_HC_PRE: &str = "Dsv4HcPre";
pub const DSV4_HC_PRE_GATED: &str = "Dsv4HcPreGated";
pub const DSV4_HC_POST: &str = "Dsv4HcPost";
pub const SSM_SCAN: &str = "SsmScan";
pub const SSM_CONV: &str = "SsmConv";
pub const LIGHTNING_INDEXER: &str = "LightningIndexer";
pub const TOP_K_MASK: &str = "TopKMask";
pub const TOP_K_ROWS: &str = "TopKRows";
pub const TOP_K_ROWS_MASK: &str = "TopKRowsMask";
pub const REPEAT: &str = "Repeat";
pub const ADD_CAST: &str = "AddCast";
/// Internal runtime operator for packed-output ggml Add.
pub const PACKED_ADD: &str = "GgmlPackedAdd";
/// Encodings with a portable scalar encoder for packed-output Add.
pub fn packed_add_can_encode(format: crate::dequantize_packed::Format) -> bool {
    use crate::dequantize_packed::Format::*;
    matches!(
        format,
        Q1_0 | Q2_0
            | Q4_0
            | Q4_1
            | Q5_0
            | Q5_1
            | Q8_0
            | Tq1_0
            | Tq2_0
            | Mxfp4
            | Nvfp4
            | Q2K
            | Q3K
            | Q4K
            | Q5K
            | Q6K
            | Iq4Nl
            | Iq4Xs
            | F8E4M3
    )
}

pub const ADD: &str = "Add";
pub const SUB: &str = "Sub";
pub const MUL: &str = "Mul";
pub const DIV: &str = "Div";
pub const SCALE: &str = "Scale";
pub const CLAMP: &str = "Clamp";
pub const DIAG: &str = "Diag";
pub const FILL: &str = "Fill";
pub const ARANGE: &str = "Arange";
pub const SQR: &str = "Sqr";
pub const SQRT: &str = "Sqrt";
pub const LOG: &str = "Log";
pub const SIN: &str = "Sin";
pub const COS: &str = "Cos";
pub const GET_ROWS_BACK: &str = "GetRowsBack";
pub const REPEAT_BACK: &str = "RepeatBack";
pub const SILU_BACK: &str = "SiluBack";
pub const SIGMOID_BACK: &str = "SigmoidBack";
pub const LEAKY_RELU: &str = "LeakyRelu";
pub const ROPE_BACK: &str = "RopeBack";
pub const ROPE: &str = "Rope";
pub const OPT_STEP_SGD: &str = "OptStepSgd";
pub const OPT_STEP_ADAMW: &str = "OptStepAdamW";
pub const CROSS_ENTROPY_LOSS: &str = "CrossEntropyLoss";
pub const CROSS_ENTROPY_LOSS_BACK: &str = "CrossEntropyLossBack";
pub const SOFT_MAX_BACK: &str = "SoftMaxBack";
pub const SOFT_MAX: &str = "SoftMax";
pub const GET_REL_POS: &str = "GetRelPos";
pub const ADD_REL_POS: &str = "AddRelPos";
pub const WIN_PART: &str = "WinPart";
pub const WIN_UNPART: &str = "WinUnpart";
pub const ACC: &str = "Acc";
pub const SET: &str = "Set";
pub const ADD_ID: &str = "AddId";
pub const TIMESTEP_EMBEDDING: &str = "TimestepEmbedding";
pub const TRI: &str = "Tri";
pub const PAD_REFLECT_1D: &str = "PadReflect1d";
pub const ROLL: &str = "Roll";
pub const POOL_1D: &str = "Pool1d";
pub const POOL_2D_BACK: &str = "Pool2dBack";
pub const POOL_2D: &str = "Pool2d";
pub const COL2IM_1D: &str = "Col2Im1d";
pub const CONV_TRANSPOSE_1D: &str = "ConvTranspose1d";
pub const CONV_TRANSPOSE_2D: &str = "ConvTranspose2d";
pub const CONV_2D: &str = "Conv2d";
pub const CONV_2D_DW: &str = "Conv2dDw";
pub const OUT_PROD: &str = "OutProd";
pub const IM2COL_3D: &str = "Im2Col3d";
pub const CONV_3D: &str = "Conv3d";
pub const IM2COL_BACK: &str = "Im2ColBack";
pub const IM2COL: &str = "Im2Col";
pub const SOLVE_TRI: &str = "SolveTri";
pub const SET_ROWS: &str = "SetRows";
pub const MUL_MAT: &str = "MulMat";
pub const MUL_MAT_ID: &str = "MulMatId";
pub const MUL_MAT_ID_EXT: &str = "MulMatIdExt";
pub const REGLU: &str = "ReGLU";
pub const SWIGLU_CLAMP: &str = "SwiGLUClamp";
pub const SWIGLU_OAI: &str = "SwiGLUOai";
pub const SWIGLU: &str = "SwiGLU";
pub const GEGLU: &str = "GeGLU";
pub const GEGLU_QUICK: &str = "GeGLUQuick";
pub const GEGLU_ERF: &str = "GeGLUErf";

/// Lower a validated wire operation, inserting any intermediate standard nodes.
pub fn lower(graph: &mut Graph, node: &Node) -> Result<Node, String> {
    if graph.opset_imports().get(DOMAIN) != Some(&VERSION)
        || graph.effective_opset(node) != Some(VERSION)
    {
        return Err("import ai.ggml opset 1 and use its operator signatures".into());
    }
    if !node.overload.is_empty() {
        return Err("remove overload; ai.ggml-1 uses a single signature per operator".into());
    }
    if let Some(op) = reduction::Reduction::parse(&node.op_type) {
        return reduction::lower(graph, node, op);
    }
    if normalization::Kind::parse(&node.op_type).is_some() {
        return normalization::lower(graph, node);
    }
    if unary::Kind::parse(&node.op_type).is_some() {
        return unary::lower(graph, node);
    }
    match node.op_type.as_str() {
        IM2COL_BACK => return im2col::lower_back(graph, node),
        GET_ROWS_BACK => return reduction::lower_get_rows_back(graph, node),
        REPEAT_BACK => return reduction::lower_repeat_back(graph, node),
        movement::DUP
        | movement::CONT
        | movement::RESHAPE
        | movement::PERMUTE
        | movement::TRANSPOSE
        | movement::CONCAT
        | movement::VIEW
        | movement::CPY => return movement::lower(graph, node),
        geometry::UPSCALE | geometry::PAD => return geometry::lower(graph, node),
        selection::TOP_K | selection::ARG_SORT => return selection::lower(graph, node),
        GET_ROWS if node.attr("format").is_none() => return rows::lower_dense(graph, node),
        DEQUANTIZE | GET_ROWS | MUL_MAT_ID_SWIGLU | PACKED_EXPERT_MLP | PARALLEL_MUL_MAT => {
            return quantized::lower(graph, node);
        }
        REGLU | SWIGLU | SWIGLU_CLAMP | SWIGLU_OAI | GEGLU | GEGLU_ERF | GEGLU_QUICK => {
            return lower_glu(graph, node);
        }
        MUL_MAT_ID_EXT => return lower_mul_mat_id_ext(graph, node),
        FLASH_ATTN_BACK => return attention_back::lower(graph, node),
        FLASH_ATTN_EXT => return lower_flash_attn_ext(graph, node),
        FLASH_ATTN_EXT_GROUPED_ROWS => return grouped_attention::lower(graph, node),
        FLASH_ATTN_EXT_ROWS => return lower_flash_attn_ext_rows(graph, node),
        RWKV_WKV6 | RWKV_WKV7 | GATED_LINEAR_ATTN => return recurrent::lower(graph, node),
        DSV4_HC_COMB | DSV4_HC_PRE | DSV4_HC_PRE_GATED | DSV4_HC_POST => {
            return hyper_connections::lower(graph, node);
        }
        SSM_SCAN => return ssm_scan::lower(graph, node),
        SSM_CONV => return lower_ssm_conv(graph, node),
        LIGHTNING_INDEXER => return sparse_attention::lower_indexer(graph, node),
        TOP_K_MASK => return sparse_attention::lower_mask(graph, node),
        TOP_K_ROWS | TOP_K_ROWS_MASK => return sparse_attention::lower_rows(graph, node),
        REPEAT | ADD | ADD_CAST | SUB | MUL | DIV => return arithmetic::lower(graph, node),
        SILU_BACK | SIGMOID_BACK => return arithmetic::lower_activation_back(graph, node),
        SCALE | CLAMP | SQR | SQRT | LOG | SIN | COS | LEAKY_RELU => {
            return arithmetic::lower_scalar(graph, node);
        }
        ROPE | ROPE_BACK => return rope::lower(graph, node),
        SOFT_MAX => return softmax::lower(graph, node),
        OPT_STEP_SGD | OPT_STEP_ADAMW => return optimizer_step::lower(graph, node),
        CROSS_ENTROPY_LOSS | CROSS_ENTROPY_LOSS_BACK => return training_loss::lower(graph, node),
        SOFT_MAX_BACK => return softmax::lower_back(graph, node),
        GET_REL_POS => return relative_position::get(graph, node),
        ADD_REL_POS => return relative_position::add(graph, node),
        WIN_PART | WIN_UNPART => return windows::lower(graph, node),
        ACC | SET => return strided_update::lower(graph, node),
        ADD_ID => return add_id::lower(graph, node),
        TIMESTEP_EMBEDDING => return signal::lower_embedding(graph, node),
        TRI => return signal::lower_tri(graph, node),
        DIAG => return signal::lower_diag(graph, node),
        FILL => return signal::lower_fill(graph, node),
        ARANGE => return signal::lower_arange(graph, node),
        PAD_REFLECT_1D | ROLL => return layout::lower(graph, node),
        POOL_2D_BACK => return pooling::lower_back(graph, node),
        POOL_1D | POOL_2D => return pooling::lower(graph, node),
        COL2IM_1D => return col2im::lower(graph, node),
        CONV_TRANSPOSE_1D | CONV_TRANSPOSE_2D => return conv_transpose::lower(graph, node),
        CONV_2D | CONV_2D_DW => return conv2d::lower(graph, node),
        OUT_PROD => return out_prod::lower(graph, node),
        IM2COL | IM2COL_3D | CONV_3D => return im2col::lower(graph, node),
        SOLVE_TRI => return solve_tri::lower(graph, node),
        SET_ROWS => return lower_set_rows(graph, node),
        GATED_DELTA_NET_REPLAY => return lower_gated_delta_net_replay(graph, node),
        GATED_DELTA_NET => return lower_gated_delta_net(graph, node),
        _ => {}
    }
    if node.op_type == MUL_MAT && node.attr("format").is_none() {
        return dense_projection::lower(graph, node);
    }
    if node.op_type == MUL_MAT_ID && node.attr("format").is_none() {
        return dense_projection::lower_routed(graph, node);
    }
    let mut projection = lower_projection(graph, node)?;
    if node.op_type == MUL_MAT_ID {
        projection
            .attributes
            .insert(quantized_grouped::SKIP_MINUS_ONE.into(), Attribute::Int(1));
    }
    if node.op_type == MUL_MAT {
        return reshape_packed_projection(graph, projection);
    }
    Ok(projection)
}

fn reshape_packed_projection(graph: &mut Graph, mut projection: Node) -> Result<Node, String> {
    let x = projection.inputs[0].ok_or("bind MulMat activation")?;
    let y = projection.outputs[0].ok_or("bind MulMat output")?;
    let metadata = Metadata::from_node(&projection)?;
    let [width, depth] = *metadata.shape() else {
        return Err("MulMat needs packed shape [N,K]".into());
    };
    let extent = |n| i64::try_from(n).map_err(|_| "MulMat extent must fit INT64");
    let width = extent(width)?;
    let depth = extent(depth)?;
    if let Some(arithmetic) = projection
        .attributes
        .remove(crate::packed_arithmetic::ATTRIBUTE)
    {
        match arithmetic.as_str() {
            Some("float32") => {}
            Some("q8_0")
                if matches!(
                    metadata.format(),
                    crate::dequantize_packed::Format::Q4_0 | crate::dequantize_packed::Format::Q8_0
                ) =>
            {
                graph.ensure_opset_import(String::new(), 14);
                let (block_lanes, block_bytes) = metadata.format().block();
                let packed_shape = int64_vector(
                    graph,
                    &[width, depth / block_lanes as i64, block_bytes as i64],
                );
                let bank = emit_node(
                    graph,
                    "Reshape",
                    14,
                    vec![projection.inputs[1], Some(packed_shape)],
                    DataType::Uint8,
                    [],
                );
                projection.inputs[1] = Some(bank);
                projection.op_type = "BlockQuantizedMatMul".into();
                projection.attributes.remove("shape");
                projection
                    .attributes
                    .insert("K".into(), Attribute::Int(depth));
                projection
                    .attributes
                    .insert("N".into(), Attribute::Int(width));
                projection
                    .attributes
                    .insert(crate::packed_arithmetic::ATTRIBUTE.into(), arithmetic);
                projection.attributes.insert(
                    "block_layout_version".into(),
                    Attribute::Int(
                        crate::packed_arithmetic::ActivationArithmetic::Q8_0.layout_version(),
                    ),
                );
            }
            Some("q8_0") => {
                return Err("q8_0 activation arithmetic requires Q4_0 or Q8_0 weights".into());
            }
            _ => return Err("MulMat activation_arithmetic must be float32 or q8_0".into()),
        }
    }
    let Some(rank) = graph.value(x).rank().or_else(|| graph.value(y).rank()) else {
        return Ok(projection);
    };
    if rank == 2 {
        return Ok(projection);
    }
    let leading = graph.value(x).tensor_shape().and_then(|dims| {
        dims[..rank - 1]
            .iter()
            .map(|dim| extent(dim.as_static()?).ok())
            .collect::<Option<Vec<_>>>()
    });
    let result_shape = if let Some(mut dims) = leading {
        dims.push(width);
        int64_vector(graph, &dims)
    } else {
        let leading = emit_node(
            graph,
            "Shape",
            15,
            vec![Some(x)],
            DataType::Int64,
            [("end", Attribute::Int(-1))],
        );
        let width = int64_vector(graph, &[width]);
        emit_node(
            graph,
            "Concat",
            13,
            vec![Some(leading), Some(width)],
            DataType::Int64,
            [("axis", Attribute::Int(0))],
        )
    };
    let matrix_shape = int64_vector(graph, &[-1, depth]);
    let x_dtype = match graph.value(x).dtype() {
        DataType::Undefined => DataType::Float32,
        other => other,
    };
    let y_dtype = match graph.value(y).dtype() {
        DataType::Undefined => DataType::Float32,
        other => other,
    };
    let matrix = emit_node(
        graph,
        "Reshape",
        14,
        vec![Some(x), Some(matrix_shape)],
        x_dtype,
        [],
    );
    let value = graph.create_value(y_dtype, vec![]);
    graph.mark_value_shape_unknown(value);
    projection.inputs[0] = Some(matrix);
    projection.outputs[0] = Some(value);
    let mut result = Node::new(
        projection.id,
        "Reshape",
        vec![Some(value), Some(result_shape)],
        vec![y],
    );
    result.version = Some(14);
    result
        .attributes
        .insert("allowzero".into(), Attribute::Int(1));
    result.name.clone_from(&projection.name);
    graph.ensure_opset_import(crate::RUNTIME_DOMAIN, 1);
    graph.insert_node(projection);
    Ok(result)
}

fn lower_projection(graph: &Graph, node: &Node) -> Result<Node, String> {
    let (x, bank, routes, op) = match (node.op_type.as_str(), node.inputs.as_slice()) {
        (MUL_MAT, [Some(x), Some(bank)]) => (*x, *bank, None, packed_matmul::OP),
        (MUL_MAT_ID, [Some(x), Some(bank), Some(routes)]) => {
            (*x, *bank, Some(*routes), quantized_grouped::PACKED_OP)
        }
        (MUL_MAT | MUL_MAT_ID, _) => {
            return Err(format!(
                "{} requires X and packed weights, plus expert IDs for MulMatId",
                node.op_type
            ));
        }
        _ => {
            return Err(format!(
                "unsupported ai.ggml-1 operator {}; export a supported operator or a standard ONNX decomposition",
                node.op_type
            ));
        }
    };
    let [Some(y)] = node.outputs.as_slice() else {
        return Err("provide one floating-point output".into());
    };
    if let Some(key) = node.attributes.keys().find(|key| {
        !(matches!(key.as_str(), "format" | "shape" | "output_dtype")
            || key.as_str() == crate::packed_arithmetic::ATTRIBUTE)
    }) {
        return Err(format!(
            "remove unsupported attribute {key:?} from {}",
            node.op_type
        ));
    }
    let metadata = Metadata::from_node(node)?;
    let (width, depth) = match (routes, metadata.shape()) {
        (None, &[width, depth]) => (width, depth),
        (Some(_), &[experts, width, depth]) if experts != 0 => (width, depth),
        (None, _) => return Err("set MulMat shape to [output_width, input_width]".into()),
        (Some(_), _) => {
            return Err(
                "set MulMatId shape to [positive_experts, output_width, input_width]".into(),
            );
        }
    };
    if width == 0 || depth == 0 {
        return Err("set every packed weight dimension to a positive extent".into());
    }
    let dense_rank = graph
        .value(x)
        .rank()
        .or_else(|| graph.value(*y).rank())
        .unwrap_or(2);
    if routes.is_none() && !(1..=4).contains(&dense_rank) {
        return Err("MulMat requires one through four X and Y axes".into());
    }
    let output_rank = if routes.is_some() { 3 } else { dense_rank };
    let check_port = |id, name, dtypes: &[DataType], rank| {
        let value = graph.value(id);
        if value.dtype() != DataType::Undefined && !dtypes.contains(&value.dtype()) {
            return Err(format!(
                "{name} has {:?}; provide {dtypes:?}",
                value.dtype()
            ));
        }
        if let Some(shape) = value.tensor_shape()
            && shape.len() != rank
        {
            return Err(format!(
                "{name} has rank {}; provide rank {rank}",
                shape.len()
            ));
        }
        Ok(())
    };
    const FLOAT_DTYPES: &[DataType] = &[DataType::Float32, DataType::Float16, DataType::BFloat16];
    let x_rank = routes.map_or(Ok(dense_rank), |ids| routed_activation_rank(graph, x, ids))?;
    check_port(x, "X", FLOAT_DTYPES, x_rank)?;
    check_port(bank, "weights", &[DataType::Uint8], 1)?;
    check_port(*y, "Y", FLOAT_DTYPES, output_rank)?;
    let y_dtype = graph.value(*y).dtype();
    if y_dtype != DataType::Undefined
        && node.attr("output_dtype").is_some()
        && y_dtype != metadata.dtype()
    {
        return Err(format!(
            "Y has {:?} but output_dtype is {:?}",
            y_dtype,
            metadata.dtype()
        ));
    }

    let dim = |id, axis: usize| {
        graph
            .value(id)
            .tensor_shape()
            .and_then(|shape| shape.get(axis))
            .and_then(|dim| dim.as_static())
    };
    let check = |actual, expected, label: &str| {
        if let (Some(actual), Some(expected)) = (actual, expected)
            && actual != expected
        {
            return Err(format!("{label} is {actual}; expected {expected}"));
        }
        Ok(())
    };
    check(dim(x, x_rank - 1), Some(depth), "X depth")?;
    check(dim(bank, 0), Some(metadata.packed_bytes()), "weight bytes")?;
    check(dim(*y, output_rank - 1), Some(width), "output width")?;
    if let Some(routes) = routes {
        check(dim(x, 0), dim(*y, 0), "X/Y rows")?;
        check_port(routes, "expert_ids", &[DataType::Int32, DataType::Int64], 2)?;
        check(dim(x, 0), dim(routes, 0), "X/routes rows")?;
        check(dim(routes, 0), dim(*y, 0), "routes/Y rows")?;
        check(dim(routes, 1), dim(*y, 1), "routes/Y selections")?;
    } else {
        for axis in 0..dense_rank - 1 {
            check(dim(x, axis), dim(*y, axis), &format!("X/Y axis {axis}"))?;
        }
    }

    let mut lowered = node.clone();
    if routes.is_some()
        && let Some(arithmetic) = lowered
            .attributes
            .remove(crate::packed_arithmetic::ATTRIBUTE)
    {
        use crate::{dequantize_packed::Format, packed_arithmetic::ActivationArithmetic};
        match arithmetic.as_str() {
            Some("float32") => {}
            Some("q8_0") if matches!(metadata.format(), Format::Q4_0 | Format::Q8_0) => {
                lowered
                    .attributes
                    .insert(crate::packed_arithmetic::ATTRIBUTE.into(), arithmetic);
                lowered.attributes.insert(
                    "block_layout_version".into(),
                    Attribute::Int(ActivationArithmetic::Q8_0.layout_version()),
                );
            }
            Some("q8_0") => {
                return Err("q8_0 activation arithmetic requires Q4_0 or Q8_0 weights".into());
            }
            _ => return Err("MulMatId activation_arithmetic must be float32 or q8_0".into()),
        }
    }
    lowered.domain = RUNTIME_DOMAIN.into();
    lowered.op_type = op.into();
    lowered.version = Some(1);
    if y_dtype != DataType::Undefined
        && node.attr("output_dtype").is_none()
        && y_dtype != DataType::Float32
    {
        lowered.attributes.insert(
            "output_dtype".into(),
            Attribute::Int(i64::from(y_dtype.to_onnx())),
        );
    }
    Ok(lowered)
}

fn routed_activation_rank(graph: &Graph, x: ValueId, ids: ValueId) -> Result<usize, String> {
    let Some([_, slots, _]) = graph.value(x).tensor_shape().map(Vec::as_slice) else {
        return Ok(2);
    };
    let selections = graph
        .value(ids)
        .tensor_shape()
        .and_then(|shape| shape.get(1))
        .and_then(|dim| dim.as_static());
    if let Some(slots) = slots.as_static()
        && (slots == 0 || selections.is_some_and(|count| !count.is_multiple_of(slots)))
    {
        return Err("X activation slot count must be positive and divide the route count".into());
    }
    Ok(3)
}

fn lower_mul_mat_id_ext(graph: &mut Graph, node: &Node) -> Result<Node, String> {
    let [Some(x), Some(bank), Some(ids), Some(scale)] = node.inputs.as_slice() else {
        return Err("provide X, weights, expert IDs, and weight scale; activation scaling has no ai.ggml-1 signature".into());
    };
    let mut projection = node.clone();
    projection.op_type = MUL_MAT_ID.into();
    projection.inputs = vec![Some(*x), Some(*bank), Some(*ids)];
    let packed = !projection.attributes.is_empty();
    let (projection, geometry) = if packed {
        let projection = lower_projection(graph, &projection)?;
        let metadata = Metadata::from_node(&projection)?;
        (projection, metadata.shape().to_vec())
    } else {
        (
            projection,
            arithmetic::shape(graph, *bank, "MulMatIdExt W")?,
        )
    };
    let [experts, channels, _] = geometry[..] else {
        return Err("MulMatIdExt W must have shape [experts,N,K]".into());
    };
    let scale_value = graph.value(*scale);
    if scale_value.dtype() != DataType::Float32 {
        return Err(format!(
            "weight scale has type {:?}; bind FLOAT",
            scale_value.dtype()
        ));
    }
    let shape = scale_value
        .tensor_shape()
        .ok_or("declare weight scale shape")?;
    let scale_rank = match shape.as_slice() {
        [] => 0,
        [count] if count.as_static() == Some(1) => 0,
        [count] if count.as_static() == Some(experts) => 1,
        [count, width]
            if count.as_static() == Some(experts) && width.as_static() == Some(channels) =>
        {
            2
        }
        _ => {
            return Err(format!(
                "weight scale shape {shape:?}; provide a scalar, [1], [{experts}], or [{experts}, {channels}]"
            ));
        }
    };

    let mut projection = if packed {
        projection
    } else {
        dense_projection::lower_routed(graph, &projection)?
    };
    let intermediate = graph.create_value(DataType::Float32, vec![]);
    graph.mark_value_shape_unknown(intermediate);
    projection.outputs = vec![Some(intermediate)];
    if packed {
        projection
            .attributes
            .insert(quantized_grouped::SKIP_MINUS_ONE.into(), Attribute::Int(1));
        graph.ensure_opset_import(RUNTIME_DOMAIN, 1);
    }
    graph.insert_node(projection);

    let per_expert_scale = if scale_rank == 0 {
        let extent = int64_vector(
            graph,
            &[i64::try_from(experts).map_err(|_| "weight scale expert count must fit INT64")?],
        );
        emit_float_node(graph, "Expand", 13, vec![Some(*scale), Some(extent)])
    } else {
        *scale
    };
    // Gather wraps -1 to the final row. Bind a unit scale there so
    // a skipped zero survives even nonfinite scales for real experts.
    let unit_shape = if scale_rank == 2 {
        vec![1, channels]
    } else {
        vec![1]
    };
    let unit = inline_constant(
        graph,
        DataType::Float32,
        unit_shape.clone(),
        std::iter::repeat_n(1.0f32.to_le_bytes(), unit_shape.into_iter().product())
            .flatten()
            .collect(),
    );
    let table = emit_node(
        graph,
        "Concat",
        13,
        vec![Some(per_expert_scale), Some(unit)],
        DataType::Float32,
        [("axis", Attribute::Int(0))],
    );
    let selected = emit_float_node(graph, "Gather", 13, vec![Some(table), Some(*ids)]);
    let scale = if scale_rank == 2 {
        selected
    } else {
        let axis = int64_vector(graph, &[2]);
        emit_float_node(graph, "Unsqueeze", 13, vec![Some(selected), Some(axis)])
    };
    let mut lowered = node.clone();
    lowered.domain.clear();
    lowered.op_type = "Mul".into();
    lowered.version = Some(14);
    lowered.attributes.clear();
    lowered.inputs = vec![Some(intermediate), Some(scale)];
    Ok(lowered)
}

fn lower_glu(graph: &mut Graph, node: &Node) -> Result<Node, String> {
    let ([Some(gate), Some(up)], [Some(output)]) =
        (node.inputs.as_slice(), node.outputs.as_slice())
    else {
        return Err("provide separate gate and up inputs and one output".into());
    };
    let (mut gate_id, mut up_id) = (*gate, *up);
    let allowed: &[&str] = match node.op_type.as_str() {
        SWIGLU_CLAMP => &["limit"],
        SWIGLU_OAI => &["alpha", "limit"],
        _ => &[],
    };
    if let Some(attr) = node
        .attributes
        .keys()
        .find(|name| !allowed.contains(&name.as_str()))
    {
        return Err(format!("remove unsupported attribute {attr:?}"));
    }
    let positive_float = |name: &str| {
        node.attr(name)
            .and_then(Attribute::as_float)
            .filter(|value| value.is_finite() && *value > 0.)
            .ok_or_else(|| format!("provide a positive finite FLOAT {name:?}"))
    };
    let limit = allowed
        .contains(&"limit")
        .then(|| positive_float("limit"))
        .transpose()?;
    let alpha = allowed
        .contains(&"alpha")
        .then(|| positive_float("alpha"))
        .transpose()?;
    let gate = graph.value(gate_id);
    let dtype = gate.dtype();
    if !matches!(
        dtype,
        DataType::Float32 | DataType::Float16 | DataType::BFloat16
    ) {
        return Err("bind FLOAT, FLOAT16, or BFLOAT16 gate and up".into());
    }
    for (name, value) in [
        ("gate", gate),
        ("up", graph.value(*up)),
        ("output", graph.value(*output)),
    ] {
        if value.dtype() != dtype && !(name == "output" && value.dtype() == DataType::Undefined) {
            return Err(format!(
                "{name} has type {:?}; bind {dtype:?}",
                value.dtype()
            ));
        }
        if let (Some(expected), Some(actual)) = (gate.tensor_shape(), value.tensor_shape())
            && (expected.len() != actual.len()
                || expected.iter().zip(actual).any(
                    |(a, b)| matches!((a.as_static(), b.as_static()), (Some(a), Some(b)) if a != b),
                ))
        {
            return Err(format!(
                "{name} shape must match the gate shape; provide equal-shaped tensors"
            ));
        }
    }
    let cast = |graph: &mut Graph, value, to: DataType| {
        emit_node(
            graph,
            "Cast",
            19,
            vec![Some(value)],
            to,
            [("to", Attribute::Int(to as i64))],
        )
    };
    if dtype != DataType::Float32 {
        gate_id = cast(graph, gate_id, DataType::Float32);
        up_id = cast(graph, up_id, DataType::Float32);
    }
    let mut lowered = node.clone();
    lowered.domain.clear();
    lowered.attributes.clear();
    lowered.inputs = vec![Some(gate_id), Some(up_id)];
    if node.op_type == REGLU {
        let zero = glu_scalar(graph, 0.);
        let positive = emit_node(
            graph,
            "Greater",
            13,
            vec![Some(gate_id), Some(zero)],
            DataType::Bool,
            [],
        );
        let product = emit_float_node(graph, "Mul", 14, vec![Some(gate_id), Some(up_id)]);
        lowered.inputs = vec![Some(positive), Some(product), Some(zero)];
        lowered.op_type = "Where".into();
        lowered.version = Some(16);
    } else if matches!(node.op_type.as_str(), GEGLU | GEGLU_ERF)
        || (dtype == DataType::Float16 && node.op_type == GEGLU_QUICK)
    {
        let activated = if node.op_type == GEGLU_QUICK {
            emit_node(
                graph,
                "Swish",
                24,
                vec![Some(gate_id)],
                DataType::Float32,
                [("alpha", Attribute::Float(1.702))],
            )
        } else {
            let approximate = if node.op_type == GEGLU {
                "tanh"
            } else {
                "none"
            };
            emit_node(
                graph,
                "Gelu",
                20,
                vec![Some(gate_id)],
                DataType::Float32,
                [(
                    "approximate",
                    Attribute::String(approximate.as_bytes().to_vec()),
                )],
            )
        };
        // The CPU ggml lookup tables store the activation itself in FP16.
        let activated = if dtype == DataType::Float16 && node.op_type != GEGLU_ERF {
            let rounded = cast(graph, activated, DataType::Float16);
            cast(graph, rounded, DataType::Float32)
        } else {
            activated
        };
        lowered.inputs = vec![Some(activated), Some(up_id)];
        lowered.op_type = "Mul".into();
        lowered.version = Some(14);
    } else if let Some(limit) = limit {
        let high = glu_scalar(graph, limit);
        let low = glu_scalar(graph, -limit);
        let gate = emit_float_node(graph, "Clip", 13, vec![Some(gate_id), None, Some(high)]);
        let up = emit_float_node(graph, "Clip", 13, vec![Some(up_id), Some(low), Some(high)]);
        let up = if let Some(alpha) = alpha {
            lowered
                .attributes
                .insert("alpha".into(), Attribute::Float(alpha));
            let one = glu_scalar(graph, 1.);
            emit_float_node(graph, "Add", 14, vec![Some(up), Some(one)])
        } else {
            up
        };
        lowered.inputs = vec![Some(gate), Some(up)];
        lowered.op_type = SWIGLU.into();
        lowered.version = Some(28);
    } else {
        lowered.op_type = SWIGLU.into();
        lowered.version = Some(28);
        if node.op_type == GEGLU_QUICK {
            lowered
                .attributes
                .insert("alpha".into(), Attribute::Float(1.702));
        }
    }
    if dtype == DataType::Float32 {
        return Ok(lowered);
    }
    let float_output = graph.create_value(DataType::Float32, vec![]);
    graph.mark_value_shape_unknown(float_output);
    lowered.outputs = vec![Some(float_output)];
    graph.insert_node(lowered);
    let mut conversion = node.clone();
    conversion.domain.clear();
    conversion.op_type = "Cast".into();
    conversion.version = Some(19);
    conversion.inputs = vec![Some(float_output)];
    conversion.attributes.clear();
    conversion
        .attributes
        .insert("to".into(), Attribute::Int(dtype as i64));
    Ok(conversion)
}

fn emit_float_node(
    graph: &mut Graph,
    op: &str,
    version: i64,
    inputs: Vec<Option<ValueId>>,
) -> ValueId {
    emit_node(graph, op, version, inputs, DataType::Float32, [])
}

fn emit_node<const N: usize>(
    graph: &mut Graph,
    op: &str,
    version: i64,
    inputs: Vec<Option<ValueId>>,
    dtype: DataType,
    attrs: [(&str, Attribute); N],
) -> ValueId {
    let output = graph.create_value(dtype, vec![]);
    graph.mark_value_shape_unknown(output);
    let mut node = Node::new(NodeId(0), op, inputs, vec![output]);
    node.version = Some(version);
    node.attributes
        .extend(attrs.into_iter().map(|(name, attr)| (name.into(), attr)));
    graph.insert_node(node);
    output
}

fn glu_scalar(graph: &mut Graph, value: f32) -> ValueId {
    inline_constant(
        graph,
        DataType::Float32,
        vec![],
        value.to_le_bytes().to_vec(),
    )
}

fn inline_constant(graph: &mut Graph, dtype: DataType, dims: Vec<usize>, data: Vec<u8>) -> ValueId {
    let value = graph.create_value(
        dtype,
        dims.iter().copied().map(crate::Dim::Static).collect(),
    );
    graph.set_initializer(
        value,
        WeightRef::Inline(std::sync::Arc::new(TensorData::from_raw(dtype, dims, data))),
    );
    value
}

// The wire contract is a value update. Physical aliasing still requires an
// executor ownership proof, so the default lowering uses ordinary ScatterND.
fn lower_set_rows(graph: &Graph, node: &Node) -> Result<Node, String> {
    let [Some(cache), Some(indices), Some(updates)] = node.inputs.as_slice() else {
        return Err("SetRows requires cache, row IDs, and replacement rows".into());
    };
    let [Some(output)] = node.outputs.as_slice() else {
        return Err("SetRows requires exactly one updated cache output".into());
    };
    if !node.attributes.is_empty() {
        return Err("remove SetRows attributes; version 1 uses row replacement".into());
    }
    for (id, name, dtypes) in [
        (*cache, "cache", &[DataType::Float32][..]),
        (*indices, "row IDs", &[DataType::Int64][..]),
        (*updates, "updates", &[DataType::Float32][..]),
        (*output, "output", &[DataType::Float32][..]),
    ] {
        let value = graph.value(id);
        if value.dtype() != DataType::Undefined && !dtypes.contains(&value.dtype()) {
            return Err(format!(
                "SetRows {name} has {:?}; provide {dtypes:?}",
                value.dtype()
            ));
        }
        if let Some(shape) = value.tensor_shape()
            && shape.len() != 2
        {
            return Err(format!(
                "SetRows {name} has rank {}; provide rank 2",
                shape.len()
            ));
        }
    }
    let dim = |id, axis: usize| {
        graph
            .value(id)
            .tensor_shape()
            .and_then(|shape| shape.get(axis))
            .and_then(|dim| dim.as_static())
    };
    for (actual, expected, label) in [
        (dim(*indices, 1), Some(1), "row ID tuple width"),
        (dim(*cache, 1), dim(*updates, 1), "cache/update width"),
        (dim(*indices, 0), dim(*updates, 0), "index/update row count"),
        (dim(*output, 0), dim(*cache, 0), "output/cache row count"),
        (dim(*output, 1), dim(*cache, 1), "output/cache width"),
    ] {
        if let (Some(actual), Some(expected)) = (actual, expected)
            && actual != expected
        {
            return Err(format!("SetRows {label} is {actual}; expected {expected}"));
        }
    }
    let mut lowered = node.clone();
    lowered.domain.clear();
    lowered.op_type = "ScatterND".into();
    lowered.version = Some(18);
    Ok(lowered)
}

fn lower_ssm_conv(graph: &mut Graph, node: &Node) -> Result<Node, String> {
    let [Some(x), Some(weights)] = node.inputs.as_slice() else {
        return Err("provide SsmConv X [B,C,L] and weights [C,K]".into());
    };
    let [Some(y)] = node.outputs.as_slice() else {
        return Err("provide one SsmConv output Y [B,T,C]".into());
    };
    if !node.attributes.is_empty() {
        return Err("remove SsmConv attributes; it uses stride 1 with no padding".into());
    }
    for (id, name, rank) in [(*x, "X", 3), (*weights, "weights", 2), (*y, "Y", 3)] {
        let value = graph.value(id);
        if !matches!(value.dtype(), DataType::Float32 | DataType::Undefined) {
            return Err(format!("declare SsmConv {name} as FLOAT"));
        }
        if value
            .tensor_shape()
            .is_some_and(|shape| shape.len() != rank)
        {
            return Err(format!("declare SsmConv {name} with rank {rank}"));
        }
    }
    let dim = |id, axis| {
        graph
            .value(id)
            .tensor_shape()?
            .get(axis)
            .and_then(|d: &crate::Dim| d.as_static())
    };
    let input_channels = dim(*x, 1);
    let weight_channels = dim(*weights, 0);
    let channels = weight_channels
        .or(input_channels)
        .and_then(|channels| i64::try_from(channels).ok())
        .filter(|channels| *channels > 0)
        .ok_or("declare a positive static channel count in SsmConv X or weights")?;
    if let (Some(input), Some(weight)) = (input_channels, weight_channels)
        && input != weight
    {
        return Err(format!(
            "SsmConv X and weights channel counts must match, got {input} and {weight}"
        ));
    }
    if let Some(window) = dim(*weights, 1)
        && (window == 0 || dim(*x, 2).is_some_and(|length| window > length))
    {
        return Err(format!(
            "SsmConv window {window} must be positive and no longer than the input history"
        ));
    }

    if let Some(window) = dim(*weights, 1) {
        let weights_axis = int64_vector(graph, &[1]);
        let filter = emit_float_node(
            graph,
            "Unsqueeze",
            13,
            vec![Some(*weights), Some(weights_axis)],
        );
        let history = window as i64 - 1;
        let (input, past) = if history > 0 {
            let start = int64_vector(graph, &[0]);
            let split = int64_vector(graph, &[history]);
            let end = int64_vector(graph, &[i64::MAX]);
            let axis = int64_vector(graph, &[2]);
            let past = emit_float_node(
                graph,
                "Slice",
                13,
                vec![Some(*x), Some(start), Some(split), Some(axis)],
            );
            let input = emit_float_node(
                graph,
                "Slice",
                13,
                vec![Some(*x), Some(split), Some(end), Some(axis)],
            );
            (input, Some(past))
        } else {
            (*x, None)
        };
        let mut inputs = vec![Some(input), Some(filter)];
        if let Some(past) = past {
            inputs.extend([None, Some(past)]);
        }
        let convolved = graph.create_value(DataType::Float32, vec![]);
        let present = graph.create_value(DataType::Float32, vec![]);
        graph.mark_value_shape_unknown(convolved);
        graph.mark_value_shape_unknown(present);
        let mut conv = Node::new(
            node.id,
            "CausalConvWithState",
            inputs,
            vec![convolved, present],
        );
        conv.version = Some(29);
        graph.insert_node(conv);
        let mut result = node.clone();
        result.domain.clear();
        result.op_type = "Transpose".into();
        result.version = Some(13);
        result.inputs = vec![Some(convolved)];
        result
            .attributes
            .insert("perm".into(), Attribute::Ints(vec![0, 2, 1]));
        return Ok(result);
    }

    // A singleton spatial axis lets Drift reuse its grouped Conv2d path.
    let height_axis = int64_vector(graph, &[2]);
    let weight_axes = int64_vector(graph, &[1, 2]);
    let x = emit_float_node(graph, "Unsqueeze", 13, vec![Some(*x), Some(height_axis)]);
    let weights = emit_float_node(
        graph,
        "Unsqueeze",
        13,
        vec![Some(*weights), Some(weight_axes)],
    );
    let convolved = emit_node(
        graph,
        "Conv",
        11,
        vec![Some(x), Some(weights)],
        DataType::Float32,
        [("group", Attribute::Int(channels))],
    );
    let squeezed = emit_float_node(
        graph,
        "Squeeze",
        13,
        vec![Some(convolved), Some(height_axis)],
    );
    let mut lowered = node.clone();
    lowered.domain.clear();
    lowered.op_type = "Transpose".into();
    lowered.version = Some(13);
    lowered.inputs = vec![Some(squeezed)];
    lowered
        .attributes
        .insert("perm".into(), Attribute::Ints(vec![0, 2, 1]));
    Ok(lowered)
}

fn lower_gated_delta_net(graph: &mut Graph, node: &Node) -> Result<Node, String> {
    let [
        Some(q),
        Some(k),
        Some(v),
        Some(state),
        Some(decay),
        Some(beta),
    ] = node.inputs.as_slice()
    else {
        return Err("GatedDeltaNet requires Q, K, V, prior state, log_decay, and beta".into());
    };
    let [Some(y), Some(present)] = node.outputs.as_slice() else {
        return Err("GatedDeltaNet requires Y and present state outputs".into());
    };
    if node.attributes.keys().any(|key| {
        !matches!(
            key.as_str(),
            "num_heads" | "q_num_heads" | "k_num_heads" | "scale" | "snapshot_count"
        )
    }) {
        return Err("remove unsupported GatedDeltaNet attributes; use num_heads, optional q_num_heads and k_num_heads, scale, and optional snapshot_count".into());
    }
    let heads = node
        .attr("num_heads")
        .and_then(Attribute::as_int)
        .filter(|&h| h > 0)
        .ok_or("set GatedDeltaNet num_heads to a positive integer")?;
    let Some(Attribute::Float(scale)) = node.attr("scale") else {
        return Err("set GatedDeltaNet scale to an explicit positive FLOAT".into());
    };
    if !scale.is_finite() || *scale <= 0. {
        return Err("set GatedDeltaNet scale to a finite positive FLOAT".into());
    }
    let vector_gate = graph
        .value(*decay)
        .tensor_shape()
        .is_some_and(|shape| shape.len() == 4);
    let snapshots = match node.attr("snapshot_count") {
        None => None,
        Some(Attribute::Int(count)) if (1..=i64::from(i32::MAX)).contains(count) => Some(*count),
        _ => {
            return Err(
                "set GatedDeltaNet snapshot_count to a positive INT32-sized integer".into(),
            );
        }
    };
    for (id, name, rank) in [
        (*q, "Q", 3),
        (*k, "K", 3),
        (*v, "V", 3),
        (*state, "prior state", 4),
        (*decay, "log_decay", if vector_gate { 4 } else { 3 }),
        (*beta, "beta", 3),
        (*y, "Y", 3),
        (
            *present,
            "present state",
            if snapshots.is_some() { 5 } else { 4 },
        ),
    ] {
        let port = graph.value(id);
        if !matches!(port.dtype(), DataType::Float32 | DataType::Undefined) {
            return Err(format!("GatedDeltaNet {name} must be FLOAT"));
        }
        if port.tensor_shape().is_some_and(|shape| shape.len() != rank) {
            return Err(format!("GatedDeltaNet {name} must have rank {rank}"));
        }
    }
    let mut lowered = node.clone();
    for (slot, input, attr) in [(0, *q, "q_num_heads"), (1, *k, "k_num_heads")] {
        let source_heads = delta_source_heads(node, attr, heads as usize)?;
        let depth = graph
            .value(*state)
            .tensor_shape()
            .and_then(|s| s.get(2))
            .and_then(|d| d.as_static());
        lowered.inputs[slot] = Some(expand_delta_input(
            graph,
            input,
            *v,
            heads as usize,
            source_heads,
            depth,
        )?);
        lowered.attributes.remove(attr);
    }
    if vector_gate || snapshots.is_some() {
        return delta_attention::lower(graph, &lowered, heads, *scale, vector_gate, snapshots);
    }
    lowered.domain.clear();
    lowered.op_type = "LinearAttention".into();
    lowered.version = Some(29);
    lowered.attributes.remove("num_heads");
    for name in ["q_num_heads", "kv_num_heads", "v_num_heads"] {
        lowered
            .attributes
            .insert(name.into(), Attribute::Int(heads));
    }
    lowered.attributes.insert(
        "update_rule".into(),
        Attribute::String(b"gated_delta".to_vec()),
    );
    Ok(lowered)
}

fn delta_source_heads(node: &Node, attr: &str, heads: usize) -> Result<usize, String> {
    if let Some(value) = node.attr(attr) {
        value
            .as_int()
            .and_then(|n| usize::try_from(n).ok())
            .filter(|&n| n > 0 && heads.is_multiple_of(n))
            .ok_or_else(|| {
                format!("set GatedDeltaNet {attr} to a positive divisor of num_heads ({heads})")
            })
    } else {
        Ok(heads)
    }
}

fn expand_delta_input(
    graph: &mut Graph,
    input: ValueId,
    batch_reference: ValueId,
    heads: usize,
    source_heads: usize,
    depth: Option<usize>,
) -> Result<ValueId, String> {
    let dim = |id, axis| {
        graph
            .value(id)
            .tensor_shape()?
            .get(axis)
            .and_then(|d: &crate::Dim| d.as_static())
    };
    let batches = match (dim(input, 0), dim(batch_reference, 0)) {
        (Some(from), Some(to)) if from != to => {
            if from == 0 || to == 0 || !to.is_multiple_of(from) {
                return Err("GatedDeltaNet Q/K batch must be a positive divisor of V batch".into());
            }
            Some((from, to))
        }
        _ => None,
    };
    let head_index = if source_heads == heads {
        None
    } else {
        let from_width = dim(input, 2);
        let width = depth
            .or_else(|| {
                from_width
                    .filter(|&n| n.is_multiple_of(source_heads))
                    .map(|n| n / source_heads)
            })
            .filter(|&n| n > 0)
            .ok_or("declare Q/K width or state depth when broadcasting GatedDeltaNet heads")?;
        let out_width = heads
            .checked_mul(width)
            .filter(|&n| n <= i32::MAX as usize)
            .ok_or("GatedDeltaNet broadcast width exceeds index capacity")?;
        if from_width.is_some_and(|n| n != source_heads * width) {
            return Err(
                "GatedDeltaNet Q/K width must equal its head count times state depth".into(),
            );
        }
        Some(
            (0..out_width)
                .map(|i| (i % (source_heads * width)) as i64)
                .collect::<Vec<_>>(),
        )
    };
    let mut x = input;
    if let Some((from, to)) = batches {
        let indices = int64_vector(
            graph,
            &(0..to)
                .map(|i| (i / (to / from)) as i64)
                .collect::<Vec<_>>(),
        );
        x = emit_float_node(graph, "Gather", 13, vec![Some(x), Some(indices)]);
    }
    if let Some(indices) = head_index {
        let indices = int64_vector(graph, &indices);
        x = emit_node(
            graph,
            "Gather",
            13,
            vec![Some(x), Some(indices)],
            DataType::Float32,
            [("axis", Attribute::Int(2))],
        );
    }
    Ok(x)
}

fn lower_gated_delta_net_replay(graph: &mut Graph, node: &Node) -> Result<Node, String> {
    let [
        current @ ..,
        Some(pk),
        Some(pv),
        Some(pg),
        Some(pb),
        Some(counts),
    ] = node.inputs.as_slice()
    else {
        return Err("provide the six GatedDeltaNet inputs followed by pending K, V, log_decay, beta, and replay counts".into());
    };
    let [
        Some(_),
        Some(_),
        Some(_),
        Some(prior),
        Some(current_gate),
        Some(_),
    ] = current
    else {
        return Err("provide all six current GatedDeltaNet inputs before replay operands".into());
    };
    let mut next = node.clone();
    next.inputs = current.to_vec();
    let keep = match next.attributes.remove("keep") {
        None | Some(Attribute::Int(0)) => false,
        Some(Attribute::Int(1)) => true,
        _ => return Err("set GatedDeltaNetReplay keep to integer 0 or 1".into()),
    };
    if next.attr("snapshot_count").is_some() {
        return Err("remove snapshot_count from GatedDeltaNetReplay; it returns one state".into());
    }
    let vector_gate = graph
        .value(*current_gate)
        .tensor_shape()
        .is_some_and(|s| s.len() == 4);
    let heads = next
        .attr("num_heads")
        .and_then(Attribute::as_int)
        .and_then(|n| usize::try_from(n).ok())
        .filter(|&n| n > 0)
        .ok_or("set GatedDeltaNet num_heads to a positive integer")?;
    let pending_heads = delta_source_heads(&next, "k_num_heads", heads)?;
    let depth = next
        .inputs
        .get(3)
        .copied()
        .flatten()
        .and_then(|id| graph.value(id).tensor_shape())
        .and_then(|s| s.get(2))
        .and_then(|d| d.as_static());
    let counts_port = graph.value(*counts);
    if counts_port.dtype() != DataType::Int32
        || !counts_port
            .tensor_shape()
            .is_some_and(|dims| dims.len() == 1)
    {
        return Err("declare GatedDeltaNetReplay replay counts as INT32 [batch]".into());
    }
    let capacity = graph
        .value(*pk)
        .tensor_shape()
        .and_then(|shape| shape.get(1))
        .and_then(|dim| dim.as_static())
        .filter(|&p| p > 0 && p < i32::MAX as usize)
        .ok_or("declare GatedDeltaNetReplay pending K with a positive static token dimension")?;
    for (name, port, rank) in [
        ("K", *pk, 3),
        ("V", *pv, 3),
        ("log_decay", *pg, if vector_gate { 4 } else { 3 }),
        ("beta", *pb, 3),
    ] {
        let value = graph.value(port);
        if value.dtype() != DataType::Float32
            || !value
                .tensor_shape()
                .is_some_and(|dims| dims.len() == rank && dims[1].as_static() == Some(capacity))
        {
            return Err(format!(
                "declare GatedDeltaNetReplay pending {name} as rank-{rank} FLOAT with token dimension {capacity}"
            ));
        }
        if let (Some(batch), Some(count_batch)) = (
            value.tensor_shape().and_then(|shape| shape[0].as_static()),
            counts_port
                .tensor_shape()
                .and_then(|shape| shape[0].as_static()),
        ) && batch != count_batch
        {
            return Err(format!(
                "GatedDeltaNetReplay pending {name} batch {batch} must match replay counts batch {count_batch}"
            ));
        }
    }

    // Gather checks the replay count against the capacity. Map negatives
    // outside the table because ONNX permits negative indices.
    let integer = |graph: &mut Graph, value: i32| {
        inline_constant(graph, DataType::Int32, vec![], value.to_le_bytes().to_vec())
    };
    let zero = integer(graph, 0);
    let invalid = integer(graph, i32::MAX);
    let negative = emit_node(
        graph,
        "Less",
        13,
        vec![Some(*counts), Some(zero)],
        DataType::Bool,
        [],
    );
    let indices = emit_node(
        graph,
        "Where",
        16,
        vec![Some(negative), Some(invalid), Some(*counts)],
        DataType::Int32,
        [],
    );
    let table = inline_constant(
        graph,
        DataType::Int32,
        vec![capacity + 1],
        (0..=capacity as i32).flat_map(i32::to_le_bytes).collect(),
    );
    let checked_counts = emit_node(
        graph,
        "Gather",
        13,
        vec![Some(table), Some(indices)],
        DataType::Int32,
        [],
    );
    let axes = int64_vector(graph, &[1, 2]);
    let counts = emit_node(
        graph,
        "Unsqueeze",
        13,
        vec![Some(checked_counts), Some(axes)],
        DataType::Int32,
        [],
    );
    let positions = inline_constant(
        graph,
        DataType::Int32,
        vec![1, capacity, 1],
        (0..capacity as i32).flat_map(i32::to_le_bytes).collect(),
    );
    let active = emit_node(
        graph,
        "Less",
        13,
        vec![Some(positions), Some(counts)],
        DataType::Bool,
        [],
    );
    let zero = glu_scalar(graph, 0.0);
    let pending_k = expand_delta_input(graph, *pk, *pv, heads, pending_heads, depth)?;
    let gate_active = if vector_gate {
        let axes = int64_vector(graph, &[-1]);
        let [positions, counts] = [positions, counts].map(|value| {
            emit_node(
                graph,
                "Unsqueeze",
                13,
                vec![Some(value), Some(axes)],
                DataType::Int32,
                [],
            )
        });
        emit_node(
            graph,
            "Less",
            13,
            vec![Some(positions), Some(counts)],
            DataType::Bool,
            [],
        )
    } else {
        active
    };
    let [k, v, decay, beta] = [
        (pending_k, active),
        (*pv, active),
        (*pg, gate_active),
        (*pb, active),
    ]
    .map(|(port, mask)| {
        let masked = emit_float_node(graph, "Where", 16, vec![Some(mask), Some(port), Some(zero)]);
        if let Some(shape) = graph.value(port).tensor_shape().cloned() {
            graph.value_mut(masked).set_shape(shape);
            graph.mark_value_shape_known(masked);
        }
        masked
    });

    let scratch = |graph: &mut Graph| {
        let value = graph.create_value(DataType::Float32, vec![]);
        graph.mark_value_shape_unknown(value);
        value
    };
    let replay_y = scratch(graph);
    let replay_state = match graph.value(*prior).tensor_shape().cloned() {
        Some(shape) => graph.create_value(DataType::Float32, shape),
        None => scratch(graph),
    };
    let mut replay = next.clone();
    replay.name.clear();
    replay.attributes.remove("q_num_heads");
    replay.attributes.remove("k_num_heads");
    replay.inputs = vec![
        Some(k),
        Some(k),
        Some(v),
        Some(*prior),
        Some(decay),
        Some(beta),
    ];
    replay.outputs = vec![Some(replay_y), Some(replay_state)];
    let replay = lower_gated_delta_net(graph, &replay)?;
    graph.insert_node(replay);
    if keep {
        let final_state = scratch(graph);
        let committed = next
            .outputs
            .get_mut(1)
            .and_then(|slot| slot.replace(final_state))
            .ok_or("provide a present state output")?;
        let mut identity = Node::new(
            NodeId(0),
            "Identity",
            vec![Some(replay_state)],
            vec![committed],
        );
        identity.version = Some(13);
        graph.insert_node(identity);
    }
    next.inputs[3] = Some(replay_state);
    lower_gated_delta_net(graph, &next)
}

struct AttentionExtras {
    bias: Option<(ValueId, ValueId)>,
    sinks: Option<ValueId>,
}

impl AttentionExtras {
    fn parse(inputs: &[Option<ValueId>]) -> Result<Self, String> {
        let (bias, sinks) = match inputs {
            [] => (None, None),
            [Some(sinks)] => (None, Some(*sinks)),
            [Some(table), Some(ids)] => (Some((*table, *ids)), None),
            [Some(table), Some(ids), Some(sinks)] => (Some((*table, *ids)), Some(*sinks)),
            _ => return Err(
                "provide a bias table and its indices together, optionally followed by head sinks"
                    .into(),
            ),
        };
        Ok(Self { bias, sinks })
    }
}

fn lower_flash_attn_ext(graph: &mut Graph, node: &Node) -> Result<Node, String> {
    let [Some(q), Some(k), Some(v), mask, extras @ ..] = node.inputs.as_slice() else {
        let mut attention = lower_attention(graph, node)?;
        apply_attention_max_bias(graph, node, &mut attention)?;
        return Ok(attention);
    };
    let extras = AttentionExtras::parse(extras)?;
    let mut attention = node.clone();
    attention.inputs = vec![Some(*q), Some(*k), Some(*v), *mask];
    let mut attention = lower_attention(graph, &attention)?;
    if let Some((table, ids)) = extras.bias {
        let mask = mask.ok_or("provide an additive mask with the indexed bias table")?;
        attention.inputs[3] = Some(indexed_attention_bias(graph, *q, mask, table, ids)?);
    }
    apply_attention_max_bias(graph, node, &mut attention)?;
    if let Some(sinks) = extras.sinks {
        let columns = graph
            .value(*k)
            .tensor_shape()
            .and_then(|shape| shape.get(2))
            .and_then(|dim| dim.as_static());
        append_attention_sink(graph, &mut attention, sinks, columns)?;
    }
    Ok(attention)
}

fn lower_attention(graph: &Graph, node: &Node) -> Result<Node, String> {
    let (q, k, v, mask) = match node.inputs.as_slice() {
        [Some(q), Some(k), Some(v)] | [Some(q), Some(k), Some(v), None] => (*q, *k, *v, None),
        [Some(q), Some(k), Some(v), Some(mask)] => (*q, *k, *v, Some(*mask)),
        _ => return Err("FlashAttnExt requires Q, K, V and an optional additive mask".into()),
    };
    let [Some(y)] = node.outputs.as_slice() else {
        return Err("FlashAttnExt requires one attention output".into());
    };
    if node
        .attributes
        .keys()
        .any(|key| !matches!(key.as_str(), "scale" | "softcap" | "max_bias"))
    {
        return Err(
            "remove unsupported FlashAttnExt attributes; use scale, softcap, and max_bias".into(),
        );
    }
    if !matches!(node.attr("scale"), Some(Attribute::Float(scale)) if scale.is_finite() && *scale > 0.)
    {
        return Err("set FlashAttnExt scale to a finite positive FLOAT".into());
    }
    if let Some(softcap) = node.attr("softcap")
        && !matches!(softcap, Attribute::Float(value) if value.is_finite() && *value >= 0.)
    {
        return Err("set FlashAttnExt softcap to a finite nonnegative FLOAT".into());
    }
    for (id, name) in [(q, "Q"), (k, "K"), (v, "V"), (*y, "Y")]
        .into_iter()
        .chain(mask.map(|id| (id, "additive mask")))
    {
        let value = graph.value(id);
        if !matches!(value.dtype(), DataType::Float32 | DataType::Undefined) {
            return Err(format!("FlashAttnExt {name} must be FLOAT"));
        }
        if value.tensor_shape().is_some_and(|shape| shape.len() != 4) {
            return Err(format!("FlashAttnExt {name} must have rank 4"));
        }
    }
    let mut lowered = node.clone();
    lowered.domain.clear();
    lowered.op_type = "Attention".into();
    lowered.version = Some(29);
    lowered.attributes.remove("max_bias");
    Ok(lowered)
}

fn apply_attention_max_bias(
    graph: &mut Graph,
    wire: &Node,
    attention: &mut Node,
) -> Result<(), String> {
    let max_bias = match wire.attr("max_bias") {
        None => return Ok(()),
        Some(Attribute::Float(value)) if value.is_finite() && *value >= 0.0 => *value,
        _ => return Err("set FlashAttnExt max_bias to a finite nonnegative FLOAT".into()),
    };
    if max_bias == 0.0 {
        return Ok(());
    }
    let Some(mask) = attention.inputs.get(3).copied().flatten() else {
        return Ok(());
    };
    let q = attention.inputs[0].ok_or("provide Q for FlashAttnExt max_bias")?;
    let heads = graph
        .value(q)
        .tensor_shape()
        .and_then(|dims| dims.get(1))
        .and_then(|dim| dim.as_static())
        .filter(|&heads| heads > 0 && heads <= i32::MAX as usize)
        .ok_or("declare a positive static query head count when using FlashAttnExt max_bias")?;
    let slopes = attention_bias_slopes(graph, heads, max_bias);
    attention.inputs[3] = Some(emit_float_node(
        graph,
        "Mul",
        14,
        vec![Some(mask), Some(slopes)],
    ));
    Ok(())
}

fn attention_bias_slopes(graph: &mut Graph, heads: usize, max_bias: f32) -> ValueId {
    let power = 1usize << heads.ilog2();
    let m0 = 2.0_f32.powf(-max_bias / power as f32);
    let m1 = 2.0_f32.powf(-0.5 * max_bias / power as f32);
    let slopes = (0..heads)
        .flat_map(|head| {
            if head < power {
                m0.powf((head + 1) as f32)
            } else {
                m1.powf((2 * (head - power) + 1) as f32)
            }
            .to_le_bytes()
        })
        .collect();
    inline_constant(graph, DataType::Float32, vec![1, heads, 1, 1], slopes)
}

fn lower_flash_attn_ext_rows(graph: &mut Graph, node: &Node) -> Result<Node, String> {
    let [
        Some(q),
        Some(k),
        Some(v),
        Some(mask),
        Some(rows),
        extras @ ..,
    ] = node.inputs.as_slice()
    else {
        return Err("provide Q, shared K, shared V, additive mask, and KV row indices, followed by any bias or sink operands".into());
    };
    let extras = AttentionExtras::parse(extras)?;
    let mut attention = node.clone();
    attention.inputs = vec![Some(*q), Some(*k), Some(*v), Some(*mask)];
    let mut attention = lower_attention(graph, &attention)?;
    let indices = graph.value(*rows);
    let index_dtype = indices.dtype();
    let index_bytes = match index_dtype {
        DataType::Int32 => 4,
        DataType::Int64 => 8,
        _ => return Err("KV row indices must be INT32 or INT64".into()),
    };
    if indices.tensor_shape().is_some_and(|shape| shape.len() != 2) {
        return Err("KV row indices must have shape [batch, selected_rows]".into());
    }
    let dim = |id, axis| {
        graph
            .value(id)
            .tensor_shape()
            .and_then(|shape| shape.get(axis))
            .and_then(|dim: &crate::Dim| dim.as_static())
    };
    for id in [*k, *v] {
        if dim(id, 0).is_some_and(|batch| batch != 1) {
            return Err("share K/V across batches using a leading singleton axis".into());
        }
        if dim(id, 2) == Some(0) {
            return Err("provide at least one shared KV cache row".into());
        }
    }
    for (a, b, label) in [
        (dim(*rows, 0), dim(*q, 0), "query and index batches"),
        (dim(*k, 2), dim(*v, 2), "shared cache row counts"),
        (dim(*mask, 3), dim(*rows, 1), "mask and index columns"),
    ] {
        if let (Some(a), Some(b)) = (a, b)
            && a != b
        {
            return Err(format!("{label} must match, got {a} and {b}"));
        }
    }

    attention.inputs[3] = Some(match extras.bias {
        Some((table, ids)) => indexed_attention_bias(graph, *q, *mask, table, ids)?,
        None => *mask,
    });
    apply_attention_max_bias(graph, node, &mut attention)?;
    let mask = attention.inputs[3].ok_or("provide a mask for indexed FlashAttnExt")?;
    let zero = inline_constant(graph, index_dtype, vec![], vec![0; index_bytes]);
    let padding = emit_node(
        graph,
        "Less",
        13,
        vec![Some(*rows), Some(zero)],
        DataType::Bool,
        [],
    );
    let safe_rows = emit_node(
        graph,
        "Where",
        16,
        vec![Some(padding), Some(zero), Some(*rows)],
        index_dtype,
        [],
    );
    let squeeze_axis =
        inline_constant(graph, DataType::Int64, vec![1], 0i64.to_le_bytes().to_vec());
    for (slot, bank) in [(1, *k), (2, *v)] {
        let shared = emit_float_node(graph, "Squeeze", 13, vec![Some(bank), Some(squeeze_axis)]);
        let indexed = emit_node(
            graph,
            "Gather",
            13,
            vec![Some(shared), Some(safe_rows)],
            DataType::Float32,
            [("axis", Attribute::Int(1))],
        );
        let selected = emit_node(
            graph,
            "Transpose",
            13,
            vec![Some(indexed)],
            DataType::Float32,
            [("perm", Attribute::Ints(vec![1, 0, 2, 3]))],
        );
        attention.inputs[slot] = Some(selected);
    }
    let padding_axes = inline_constant(
        graph,
        DataType::Int64,
        vec![2],
        [1i64, 2].into_iter().flat_map(i64::to_le_bytes).collect(),
    );
    let mask_rows = emit_node(
        graph,
        "Unsqueeze",
        13,
        vec![Some(*rows), Some(padding_axes)],
        index_dtype,
        [],
    );
    let padding = emit_node(
        graph,
        "Less",
        13,
        vec![Some(mask_rows), Some(zero)],
        DataType::Bool,
        [],
    );
    let excluded = inline_constant(
        graph,
        DataType::Float32,
        vec![],
        f32::NEG_INFINITY.to_le_bytes().to_vec(),
    );
    attention.inputs[3] = Some(emit_float_node(
        graph,
        "Where",
        16,
        vec![Some(padding), Some(excluded), Some(mask)],
    ));
    if let Some(sinks) = extras.sinks {
        let columns = graph
            .value(*rows)
            .tensor_shape()
            .and_then(|shape| shape.get(1))
            .and_then(|dim| dim.as_static());
        append_attention_sink(graph, &mut attention, sinks, columns)?;
    }
    Ok(attention)
}

fn indexed_attention_bias(
    graph: &mut Graph,
    q: ValueId,
    mask: ValueId,
    table: ValueId,
    ids: ValueId,
) -> Result<ValueId, String> {
    for (id, name, dtype, rank) in [
        (table, "bias table", DataType::Float32, 4),
        (ids, "bias indices", DataType::Int32, 3),
    ] {
        let value = graph.value(id);
        if value.dtype() != dtype
            || value
                .tensor_shape()
                .is_some_and(|shape| shape.len() != rank)
        {
            return Err(format!("{name} must have type {dtype:?} and rank {rank}"));
        }
    }
    let dim = |id, axis| {
        graph
            .value(id)
            .tensor_shape()
            .and_then(|shape| shape.get(axis))
            .and_then(|dim: &crate::Dim| dim.as_static())
    };
    if dim(table, 3).is_some_and(|bins| bins == 0 || bins > i32::MAX as usize) {
        return Err("bias table must have between 1 and 2^31-1 bins".into());
    }
    for (a, b, label) in [
        (dim(table, 0), dim(q, 0), "bias and query batches"),
        (dim(table, 1), dim(q, 1), "bias and query heads"),
        (dim(table, 2), dim(q, 2), "bias and query rows"),
        (dim(ids, 0), dim(table, 0), "bias index and table batches"),
        (
            dim(ids, 1),
            dim(table, 2),
            "bias index and table query rows",
        ),
        (dim(ids, 2), dim(mask, 3), "bias index and mask columns"),
    ] {
        if let (Some(a), Some(b)) = (a, b)
            && a != b
        {
            return Err(format!("{label} must match, got {a} and {b}"));
        }
    }
    // ONNX GatherND wraps negative indices, while ggml requires a nonnegative bin.
    // Map negatives to an out-of-range positive value to preserve checked lookup.
    let zero = inline_constant(graph, DataType::Int32, vec![], 0i32.to_le_bytes().to_vec());
    let invalid = inline_constant(
        graph,
        DataType::Int32,
        vec![],
        i32::MAX.to_le_bytes().to_vec(),
    );
    let negative = emit_node(
        graph,
        "Less",
        13,
        vec![Some(ids), Some(zero)],
        DataType::Bool,
        [],
    );
    let ids = emit_node(
        graph,
        "Where",
        16,
        vec![Some(negative), Some(invalid), Some(ids)],
        DataType::Int32,
        [],
    );
    let axis = inline_constant(
        graph,
        DataType::Int64,
        vec![1],
        (-1i64).to_le_bytes().to_vec(),
    );
    let tuples = emit_node(
        graph,
        "Unsqueeze",
        13,
        vec![Some(ids), Some(axis)],
        DataType::Int32,
        [],
    );
    let transposed = emit_node(
        graph,
        "Transpose",
        13,
        vec![Some(table)],
        DataType::Float32,
        [("perm", Attribute::Ints(vec![0, 2, 3, 1]))],
    );
    let gathered = emit_node(
        graph,
        "GatherND",
        29,
        vec![Some(transposed), Some(tuples)],
        DataType::Float32,
        [("batch_dims", Attribute::Int(2))],
    );
    let bias = emit_node(
        graph,
        "Transpose",
        13,
        vec![Some(gathered)],
        DataType::Float32,
        [("perm", Attribute::Ints(vec![0, 3, 1, 2]))],
    );
    Ok(emit_float_node(
        graph,
        "Add",
        14,
        vec![Some(mask), Some(bias)],
    ))
}

fn append_attention_sink(
    graph: &mut Graph,
    attention: &mut Node,
    sink: ValueId,
    columns_hint: Option<usize>,
) -> Result<(), String> {
    let [Some(q), Some(k), Some(v), mask] = attention.inputs.as_slice() else {
        return Err("provide a mask input slot before head sinks".into());
    };
    let (q, k, v, mask) = (*q, *k, *v, *mask);
    let value = graph.value(sink);
    if value.dtype() != DataType::Float32
        || value.tensor_shape().is_some_and(|shape| shape.len() != 1)
    {
        return Err("head sinks must be a FLOAT vector of query head count".into());
    }
    if let Some(heads) = graph
        .value(q)
        .tensor_shape()
        .and_then(|shape| shape.get(1))
        .and_then(|dim| dim.as_static())
        && let Some(size) = value
            .tensor_shape()
            .and_then(|shape| shape.first())
            .and_then(|dim| dim.as_static())
        && size != heads
    {
        return Err(format!(
            "head sinks length {size} must match query head count {heads}"
        ));
    }

    // Pad one zero key and value. The appended score is exactly the sink logit
    // for finite queries, and its value contributes zero to the result.
    let pads = int64_vector(graph, &[0, 0, 0, 0, 0, 0, 1, 0]);
    let padded_k = emit_float_node(graph, "Pad", 18, vec![Some(k), Some(pads)]);
    let padded_v = emit_float_node(graph, "Pad", 18, vec![Some(v), Some(pads)]);
    let static_prefix = graph.value(q).tensor_shape().and_then(|shape| {
        Some([
            i64::try_from(shape[0].as_static()?).ok()?,
            i64::try_from(shape[1].as_static()?).ok()?,
            i64::try_from(shape[2].as_static()?).ok()?,
        ])
    });
    let (mask_shape, sink_shape) = if let (Some([batch, heads, queries]), Some(columns)) = (
        static_prefix,
        columns_hint.and_then(|columns| i64::try_from(columns).ok()),
    ) {
        (
            int64_vector(graph, &[batch, heads, queries, columns]),
            int64_vector(graph, &[batch, heads, queries, 1]),
        )
    } else {
        let prefix = emit_node(
            graph,
            "Shape",
            15,
            vec![Some(q)],
            DataType::Int64,
            [("end", Attribute::Int(3))],
        );
        let columns = emit_node(
            graph,
            "Shape",
            15,
            vec![Some(k)],
            DataType::Int64,
            [("start", Attribute::Int(2)), ("end", Attribute::Int(3))],
        );
        let unit = int64_vector(graph, &[1]);
        let concat_shape = |graph: &mut Graph, tail| {
            emit_node(
                graph,
                "Concat",
                13,
                vec![Some(prefix), Some(tail)],
                DataType::Int64,
                [("axis", Attribute::Int(0))],
            )
        };
        (concat_shape(graph, columns), concat_shape(graph, unit))
    };
    let mask = mask.unwrap_or_else(|| glu_scalar(graph, 0.0));
    let mask = emit_float_node(graph, "Expand", 13, vec![Some(mask), Some(mask_shape)]);
    let axes = int64_vector(graph, &[0, 2, 3]);
    let sink = emit_float_node(graph, "Unsqueeze", 13, vec![Some(sink), Some(axes)]);
    let sink = emit_float_node(graph, "Expand", 13, vec![Some(sink), Some(sink_shape)]);
    let mask = emit_node(
        graph,
        "Concat",
        13,
        vec![Some(mask), Some(sink)],
        DataType::Float32,
        [("axis", Attribute::Int(3))],
    );
    attention.inputs = vec![Some(q), Some(padded_k), Some(padded_v), Some(mask)];
    Ok(())
}

fn int64_vector(graph: &mut Graph, values: &[i64]) -> ValueId {
    inline_constant(
        graph,
        DataType::Int64,
        vec![values.len()],
        values.iter().copied().flat_map(i64::to_le_bytes).collect(),
    )
}
