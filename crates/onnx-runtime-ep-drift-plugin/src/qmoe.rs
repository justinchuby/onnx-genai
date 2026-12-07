use std::{
    ffi::{c_char, c_void},
    ptr::{self, NonNull},
    sync::{Arc, Mutex},
};

use onnx_runtime_ep_api::{EpError, Kernel, Result, TensorMut, TensorView};
use onnx_runtime_ir::{
    DataType, Node, Shape, as_static_shape,
    moe::{Activation, DEFAULT_SWIGLU_LIMIT, validate_moe_activation_attributes},
};

use super::{
    Backend, DeviceGraph, checked_dims, diagnostic,
    word_buffer::{WordInput, with_word_output},
};

const BANK_SLOTS: [usize; 4] = [2, 3, 5, 6];

pub(super) type Compile = unsafe extern "C" fn(
    *const i32,
    *const f32,
    *const *const c_void,
    *mut c_char,
    usize,
) -> *mut c_void;

pub(super) fn matches(node: &Node, opset: u64) -> bool {
    node.domain == "com.microsoft" && node.op_type == "QMoE" && opset == 1
}

pub(super) fn admit(node: &Node, shapes: &[Shape], dtypes: &[DataType]) -> bool {
    if let Some(concrete) = shapes
        .iter()
        .map(|shape| as_static_shape(shape))
        .collect::<Option<Vec<_>>>()
    {
        return Spec::parse(node, &concrete).is_some_and(|spec| spec.supports(dtypes));
    }

    // The feature widths and banks must be known. Row counts can vary from
    // prefill to decode; exact flattened counts are checked at execution.
    let Some(mut probe) = shapes
        .iter()
        .enumerate()
        .map(|(slot, shape)| {
            if slot < 2 {
                Some(vec![1, shape.last()?.as_static()?])
            } else {
                as_static_shape(shape)
            }
        })
        .collect::<Option<Vec<_>>>()
    else {
        return false;
    };
    // Absent optional operands carry no shape even when other slots are symbolic.
    for (slot, shape) in node.inputs.iter().zip(&mut probe) {
        if slot.is_none() {
            shape.clear();
        }
    }
    Spec::parse(node, &probe).is_some_and(|spec| spec.supports(dtypes))
}

pub(super) fn prepare(node: &Node, backend: Arc<Backend>) -> Box<dyn Kernel> {
    Box::new(QMoe {
        node: node.clone(),
        backend,
        constants: [false; 4],
        graphs: Mutex::new([None, None, None]),
    })
}

struct Spec {
    geometry: [i32; 13],
    activation: [f32; 3],
    shapes: Vec<Option<Vec<usize>>>,
}

impl Spec {
    fn parse(node: &Node, shapes: &[Vec<usize>]) -> Option<Self> {
        if !matches!(node.outputs.as_slice(), [Some(_)])
            || !matches!(
                node.inputs.as_slice(),
                [Some(_), Some(_), Some(_), Some(_), _, Some(_), Some(_), ..]
            )
            || node.inputs.iter().skip(8).any(Option::is_some)
        {
            return None;
        }
        let (mut bits, mut block, mut k, mut fusion, mut normalize) = (4, 0, 1, 0, 0);
        let (mut name, mut alpha, mut beta, mut limit) = ("relu", 1.0, 0.0, DEFAULT_SWIGLU_LIMIT);
        for (key, value) in &node.attributes {
            match key.as_str() {
                "expert_weight_bits" => bits = value.as_int()?,
                "block_size" => block = value.as_int()?,
                "k" => k = value.as_int()?,
                "swiglu_fusion" => fusion = value.as_int()?,
                "normalize_routing_weights" => normalize = value.as_int()?,
                "activation_type" => name = value.as_str()?,
                "activation_alpha" => alpha = value.as_float()?,
                "activation_beta" => beta = value.as_float()?,
                "swiglu_limit" => limit = value.as_float()?,
                // The CUDA EP uses this nxrt scheduling hint to select GEMV or
                // GEMM. Drift uses the same projection kernel for both regimes.
                "prefill_min_tokens" if value.as_int()? >= 2 => {}
                "quant_type" if value.as_str()? == "int" => {}
                "weights_prepacked" | "use_sparse_mixer" if value.as_int()? == 0 => {}
                _ => return None,
            }
        }
        let activation =
            validate_moe_activation_attributes(name, fusion, alpha, beta, limit).ok()?;
        if !matches!(bits, 4 | 8)
            || !matches!(normalize, 0 | 1)
            || (activation.activation == Activation::Swiglu && fusion == 0)
        {
            return None;
        }
        let block = usize::try_from(block).ok()?;
        if block != 0 && (block < 16 || !block.is_power_of_two()) {
            return None;
        }
        let pack = 8 / bits as usize;
        let [prefix @ .., hidden] = shapes.first()?.as_slice() else {
            return None;
        };
        let &[experts, fc1, packed_hidden] = shapes.get(2)?.as_slice() else {
            return None;
        };
        let &[experts2, fc2, packed_inter] = shapes.get(5)?.as_slice() else {
            return None;
        };
        let [router_prefix @ .., router_experts] = shapes.get(1)?.as_slice() else {
            return None;
        };
        let router_rows = router_prefix
            .iter()
            .try_fold(1usize, |count, dim| count.checked_mul(*dim))?;
        let k = usize::try_from(k).ok()?;
        let factor = if fusion == 0 { 1 } else { 2 };
        let inter = fc1 / factor;
        let rows = prefix
            .iter()
            .try_fold(1usize, |count, dim| count.checked_mul(*dim))?;
        if experts != experts2
            || k == 0
            || k > experts
            || fc1 % factor != 0
            || *hidden == 0
            || inter == 0
            || fc2 != *hidden
            || packed_hidden != hidden.div_ceil(pack)
            || packed_inter != inter.div_ceil(pack)
            || rows != router_rows
            || experts != *router_experts
            || (block != 0 && (hidden % block != 0 || inter % block != 0))
        {
            return None;
        }
        let shape = |slot| {
            node.inputs
                .get(slot)
                .is_some_and(Option::is_some)
                .then(|| &shapes[slot])
        };
        let scale_shape = |slot: usize, width, groups| {
            shapes.get(slot).is_some_and(|s| {
                if block == 0 {
                    s.as_slice() == [experts, width]
                } else {
                    s.as_slice() == [experts, width, groups]
                }
            })
        };
        let groups1 = hidden.checked_div(block).unwrap_or(1);
        let groups2 = inter.checked_div(block).unwrap_or(1);
        if shapes.len() < node.inputs.len()
            || !scale_shape(3, fc1, groups1)
            || !scale_shape(6, fc2, groups2)
            || shape(4).is_some_and(|s| s.as_slice() != [experts, fc1])
            || shape(7).is_some_and(|s| s.as_slice() != [experts, fc2])
        {
            return None;
        }
        checked_dims(&[experts, fc1, *hidden])?;
        checked_dims(&[experts, fc2, inter])?;
        checked_dims(&[rows.max(1), k, inter])?;
        checked_dims(&[rows.max(1), k, 4])?;
        checked_dims(&[rows.max(1), experts])?;
        checked_dims(&[rows.max(1), *hidden])?;
        let biases = i32::from(shape(4).is_some()) | (i32::from(shape(7).is_some()) << 1);
        Some(Self {
            geometry: [
                rows as i32,
                *hidden as i32,
                fc1 as i32,
                inter as i32,
                experts as i32,
                k as i32,
                bits as i32,
                i32::try_from(block).ok()?,
                normalize as i32,
                activation.activation.kernel_id(),
                fusion as i32,
                biases,
                0,
            ],
            activation: [alpha, beta, limit],
            shapes: node
                .inputs
                .iter()
                .zip(shapes)
                .map(|(input, shape)| input.map(|_| shape.clone()))
                .collect(),
        })
    }

    fn supports(&self, dtypes: &[DataType]) -> bool {
        let Some(&dtype @ (DataType::Float32 | DataType::Float16 | DataType::BFloat16)) =
            dtypes.first()
        else {
            return false;
        };
        self.shapes.iter().enumerate().all(|(slot, shape)| {
            let expected = if matches!(slot, 2 | 5) {
                DataType::Uint8
            } else {
                dtype
            };
            shape.is_none() || dtypes.get(slot) == Some(&expected)
        })
    }
}

type SpecializedGraph = ([i32; 13], DeviceGraph);

struct QMoe {
    node: Node,
    backend: Arc<Backend>,
    constants: [bool; 4],
    graphs: Mutex<[Option<SpecializedGraph>; 3]>,
}

impl Kernel for QMoe {
    fn set_constant_inputs(&mut self, constants: &[bool]) {
        self.constants = BANK_SLOTS.map(|slot| constants.get(slot) == Some(&true));
        self.graphs = Mutex::new([None, None, None]);
    }

    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let invalid = || {
            EpError::KernelFailed(
                "ML Drift QMoE requires matching dense host tensor bindings".into(),
            )
        };
        let [output] = outputs else {
            return Err(invalid());
        };
        let x = inputs.first().ok_or_else(invalid)?;
        let storage = match x.dtype {
            DataType::Float32 => 0,
            DataType::Float16 => 1,
            DataType::BFloat16 => 2,
            _ => return Err(invalid()),
        };
        let shapes: Vec<_> = inputs.iter().map(|view| view.shape.to_vec()).collect();
        let spec = Spec::parse(&self.node, &shapes).ok_or_else(invalid)?;
        if inputs.len() != spec.shapes.len()
            || output.dtype != x.dtype
            || output.shape != x.shape
            || output.is_absent()
            || !output.is_contiguous()
            || !output.device.is_host_accessible()
        {
            return Err(invalid());
        }
        output.validate()?;
        for (slot, (view, shape)) in inputs.iter().zip(&spec.shapes).enumerate() {
            let Some(shape) = shape else {
                if !view.is_absent() {
                    return Err(invalid());
                }
                continue;
            };
            let expected = if matches!(slot, 2 | 5) {
                DataType::Uint8
            } else {
                x.dtype
            };
            if view.shape != shape
                || view.dtype != expected
                || view.is_absent()
                || !view.is_contiguous()
                || !view.device.is_host_accessible()
            {
                return Err(invalid());
            }
            view.validate()?;
        }
        if spec.geometry[0] == 0 {
            return Ok(());
        }
        let mut graphs = self
            .graphs
            .lock()
            .map_err(|_| EpError::KernelFailed("ML Drift QMoE graph lock poisoned".into()))?;
        let mut error = [0; 1024];
        let mut geometry = spec.geometry;
        geometry[12] = storage as i32;
        let cache = &mut graphs[storage];
        let compile = !cache.as_ref().is_some_and(|(key, _)| *key == geometry);
        let is_constant = |slot| {
            BANK_SLOTS
                .iter()
                .position(|&bank| bank == slot)
                .is_some_and(|index| self.constants[index])
        };
        let buffers: [Option<WordInput<'_>>; 8] = std::array::from_fn(|slot| {
            let view = inputs.get(slot)?;
            if view.is_absent() || (!compile && is_constant(slot)) {
                return None;
            }
            // SAFETY: the checked binding is nonempty and contiguous host data.
            let bytes =
                unsafe { std::slice::from_raw_parts(view.data_ptr::<u8>(), view.byte_size()) };
            Some(WordInput::new(bytes))
        });
        if compile {
            let immutable_banks = std::array::from_fn::<_, 4, _>(|index| {
                if self.constants[index] {
                    buffers[BANK_SLOTS[index]]
                        .as_ref()
                        .map_or(ptr::null(), |data| data.as_ptr().cast())
                } else {
                    ptr::null()
                }
            });
            // SAFETY: the descriptor and optional bank buffers match the native
            // compiler protocol. Compilation copies bank data before returning.
            let handle = unsafe {
                (self.backend.compile_qmoe)(
                    geometry.as_ptr(),
                    spec.activation.as_ptr(),
                    immutable_banks.as_ptr(),
                    error.as_mut_ptr(),
                    error.len(),
                )
            };
            let handle = NonNull::new(handle).ok_or_else(|| diagnostic("compile QMoE", &error))?;
            super::region::record_resident_initializers(
                self.constants.iter().filter(|&&value| value).count(),
            );
            *cache = Some((
                geometry,
                DeviceGraph {
                    handle,
                    backend: Arc::clone(&self.backend),
                },
            ));
        }
        let (_, graph) = cache.as_ref().ok_or_else(invalid)?;
        let ports: Vec<*const c_void> = buffers
            .iter()
            .enumerate()
            .filter(|(slot, _)| !is_constant(*slot))
            .filter_map(|(_, port)| port.as_ref().map(|data| data.as_ptr().cast()))
            .collect();
        // SAFETY: the validated bindings and port buffers stay live until synchronous completion.
        unsafe {
            with_word_output(output.data_ptr_mut::<u8>(), output.byte_size(), |dst| {
                let code = (graph.backend.run)(
                    graph.handle.as_ptr(),
                    ports.as_ptr(),
                    [dst.cast()].as_ptr(),
                    error.as_mut_ptr(),
                    error.len(),
                );
                if code == 0 {
                    Ok(())
                } else {
                    Err(diagnostic("execute QMoE", &error))
                }
            })
        }
    }
}
