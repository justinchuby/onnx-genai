//! Immutable partition constants: one provider-owned arena per compiled partition.

use crate::{ep::EpHandle, factory::DeviceInitializerOwnership};
use nxrt_ep_api::{DeviceBuffer, SealedDeviceAllocation, TensorView, tensor::DevicePtr};
use nxrt_ir::{DataType, Graph, TensorData, ValueId, WeightRef};
use std::{
    collections::{HashMap, HashSet},
    sync::Arc,
};

const ALIGNMENT: usize = 64;

pub(crate) struct WeightPlan {
    pub(crate) slots: HashMap<ValueId, usize>,
    tensors: Vec<(Arc<TensorData>, usize, Vec<i64>)>,
    bytes: usize,
}

impl WeightPlan {
    pub(crate) fn new(original: &Graph, graph: &Graph) -> Result<Self, String> {
        let captures = graph.captured_inputs_by_node();
        let used: HashSet<_> = graph
            .nodes()
            .iter()
            .flat_map(|(id, node)| {
                node.input_values()
                    .chain(captures.get(&id).into_iter().flatten().copied())
            })
            .chain(graph.outputs().iter().copied())
            .collect();
        let mut retained = graph
            .initializers()
            .iter()
            .filter(|(value, weight)| {
                let transformed = original.initializers().get(value) != Some(*weight);
                // Owned source metadata can be present before optimization.
                // Without an ORT boundary slot it still needs real local backing
                // to satisfy the kernel ABI, even when no rewrite changed it.
                let local_owner =
                    matches!(weight, WeightRef::Inline(_)) && !original.inputs().contains(value);
                used.contains(value) && (transformed || local_owner)
            })
            .collect::<Vec<_>>();
        retained.sort_unstable_by_key(|(value, _)| value.0);
        let mut plan = Self {
            slots: HashMap::new(),
            tensors: vec![],
            bytes: 0,
        };
        for (&value, weight) in retained {
            if original.inputs().contains(&value) {
                return Err(format!(
                    "fusion initializer {value:?} replaces an ORT boundary input; preserve runtime/overridable input semantics"
                ));
            }
            if graph.outputs().contains(&value) {
                return Err(format!(
                    "fusion initializer {value:?} requires forwarding a weight to an ORT output; retain a producing kernel"
                ));
            }
            let WeightRef::Inline(tensor) = weight else {
                return Err(format!(
                    "fusion initializer {value:?} has no owned inline bytes; materialize transformed weights before plugin binding"
                ));
            };
            let bytes = tensor.checked_expected_bytes().ok_or_else(|| format!("fusion initializer {value:?} has unsupported dtype {:?} or overflowing shape {:?}; provide a bounded numeric payload", tensor.dtype, tensor.dims))?;
            if bytes != tensor.data.len() || !tensor.strings.is_empty() {
                return Err(format!(
                    "fusion initializer {value:?} expects {bytes} numeric bytes, received {} bytes and {} strings; correct its payload",
                    tensor.data.len(),
                    tensor.strings.len()
                ));
            }
            let metadata = graph.value(value);
            if metadata.producer().is_some() {
                return Err(format!(
                    "fusion initializer {value:?} also has a node producer; remove the producer before binding immutable storage"
                ));
            }
            if metadata.dtype() != tensor.dtype
                || nxrt_ir::as_static_shape(metadata.shape()).as_deref()
                    != Some(tensor.dims.as_slice())
            {
                return Err(format!(
                    "fusion initializer {value:?} dtype/shape differs from its IR value; preserve matching metadata"
                ));
            }
            let offset = plan
                .bytes
                .checked_add(ALIGNMENT - 1)
                .map(|n| n & !(ALIGNMENT - 1))
                .ok_or(
                    "fusion weight alignment overflows; reduce the partition's retained weights",
                )?;
            plan.bytes = offset.checked_add(bytes).ok_or(
                "fusion weight arena size overflows; reduce the partition's retained weights",
            )?;
            let strides = nxrt_ir::compute_contiguous_strides(&tensor.dims)
                .map_err(|error| format!("fusion initializer {value:?} strides: {error}"))?;
            plan.slots.insert(value, plan.tensors.len());
            plan.tensors.push((Arc::clone(tensor), offset, strides));
        }
        Ok(plan)
    }

    pub(crate) fn bind(self, provider: &EpHandle) -> Result<BoundWeights, String> {
        if self.tensors.is_empty() {
            return Ok(BoundWeights::default());
        }
        let mut arena = WeightArena::allocate(provider, self.bytes.max(1))?;
        let device = arena
            .buffer
            .as_ref()
            .expect("fresh arena has backing")
            .device();
        let copier = provider.with(|ep| ep.host_to_device_copier());
        if !device.is_host_accessible() && copier.is_none() {
            return Err("fusion weights require synchronous host-to-device upload; provide the EP copier before binding device weights".into());
        }
        let mut descriptors = Vec::with_capacity(self.tensors.len());
        for (tensor, offset, strides) in self.tensors {
            let backing = arena.buffer.as_mut().expect("retained arena");
            let upload = if device.is_host_accessible() {
                provider.with(|ep| ep.copy_from_host_at(&tensor.data, backing, offset))
            } else {
                let destination = backing
                    .as_mut_ptr()
                    .cast::<u8>()
                    .wrapping_add(offset)
                    .cast();
                // SAFETY: the arena belongs to this provider; the validated plan
                // bounds this range, and the synchronous copier completes before
                // the source owner is released. No raw pointer is cached.
                unsafe {
                    copier
                        .as_ref()
                        .expect("checked device upload capability")
                        .copy_host_to_device(&tensor.data, destination)
                }
            };
            upload.map_err(|error| {
                format!("upload fusion weight at byte offset {offset}: {error}")
            })?;
            descriptors.push(WeightDescriptor {
                dtype: tensor.dtype,
                dims: tensor.dims.clone(),
                strides,
                offset,
            });
        }
        Ok(BoundWeights {
            arena: Some(arena),
            descriptors,
            sealed: None,
        })
    }
}

impl BoundWeights {
    pub(crate) fn bind_partition_initializers(
        provider: &EpHandle,
        weights: Vec<crate::graph_reader::BorrowedWeight<'_>>,
        slots: &mut HashMap<ValueId, usize>,
        ownership: DeviceInitializerOwnership,
    ) -> Result<Self, String> {
        let mut size = 0usize;
        let mut parts = Vec::with_capacity(weights.len());
        let mut descriptors = Vec::with_capacity(weights.len());
        for crate::graph_reader::BorrowedWeight {
            id,
            dtype,
            dims,
            bytes,
        } in weights
        {
            let offset = size
                .checked_next_multiple_of(ALIGNMENT)
                .ok_or("Device initializer alignment overflows; reduce partition weights")?;
            size = offset
                .checked_add(bytes.len())
                .ok_or("Device initializer arena size overflows; reduce partition weights")?;
            let strides = nxrt_ir::compute_contiguous_strides(&dims)
                .map_err(|error| format!("Device initializer {id:?} strides: {error}"))?;
            slots.insert(id, descriptors.len());
            parts.push((offset, bytes));
            descriptors.push(WeightDescriptor {
                dtype,
                dims,
                strides,
                offset,
            });
        }
        match ownership {
            DeviceInitializerOwnership::None => {
                return Err("Device initializer ownership was not enabled for this factory".into());
            }
            DeviceInitializerOwnership::Provider => {
                let mut arena = WeightArena::allocate(provider, size.max(1))?;
                let buffer = arena.buffer.as_mut().expect("new arena has storage");
                for (offset, bytes) in parts {
                    provider
                        .with(|ep| ep.copy_from_host_at(bytes, buffer, offset))
                        .map_err(|error| {
                            format!("upload Device initializer at byte offset {offset}: {error}")
                        })?;
                }
                return Ok(Self {
                    arena: Some(arena),
                    descriptors,
                    sealed: None,
                });
            }
            DeviceInitializerOwnership::Governed => {}
        }
        let (owner, device) = provider
            .with(|ep| {
                ep.upload_sealed_constant_parts(size, ALIGNMENT, &parts)
                    .map(|owner| (owner, ep.device_id()))
            })
            .map_err(|error| format!("upload {size}-byte governed initializer arena: {error}"))?;
        if owner.device() != device
            || owner.len() != size
            || owner.ptr().0.is_null()
            || !(owner.ptr().0 as usize).is_multiple_of(ALIGNMENT)
        {
            return Err(format!(
                "provider returned invalid sealed initializer storage: expected {size} bytes aligned to {ALIGNMENT} on {device:?}; inspect the governed upload contract",
            ));
        }
        Ok(Self {
            arena: None,
            descriptors,
            sealed: Some(owner),
        })
    }
}

struct WeightDescriptor {
    dtype: DataType,
    dims: Vec<usize>,
    strides: Vec<i64>,
    offset: usize,
}
struct WeightArena {
    buffer: Option<DeviceBuffer>,
    provider: EpHandle,
}

impl WeightArena {
    fn allocate(provider: &EpHandle, bytes: usize) -> Result<Self, String> {
        let (buffer, device) = provider
            .with(|ep| {
                ep.allocate(bytes, ALIGNMENT)
                    .map(|buffer| (buffer, ep.device_id()))
            })
            .map_err(|error| format!("allocate {bytes}-byte fusion weight arena: {error}"))?;
        let owner = Self {
            buffer: Some(buffer),
            provider: provider.clone(),
        };
        let buffer = owner.buffer.as_ref().expect("new arena has storage");
        if buffer.len() < bytes
            || buffer.alignment() < ALIGNMENT
            || !buffer.as_ptr().addr().is_multiple_of(ALIGNMENT)
            || buffer.device() != device
        {
            return Err(format!(
                "provider returned invalid fusion weight arena: expected {bytes} bytes aligned to {ALIGNMENT} on {device:?}; inspect its allocation contract"
            ));
        }
        Ok(owner)
    }
}

impl Drop for WeightArena {
    fn drop(&mut self) {
        let Some(buffer) = self.buffer.take() else {
            return;
        };
        let release = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            self.provider.with(|ep| ep.deallocate(buffer))
        }));
        match release {
            Ok(Ok(())) => {}
            Ok(Err(error)) => eprintln!(
                "nxrt ep plugin: fusion weight release failed: {error}; inspect provider settlement/quarantine diagnostics; no refund is assumed"
            ),
            Err(_) => eprintln!(
                "nxrt ep plugin: fusion weight release panicked; inspect provider ownership/quarantine diagnostics; no retry or refund is assumed"
            ),
        }
    }
}

#[derive(Default)]
pub(crate) struct BoundWeights {
    arena: Option<WeightArena>,
    descriptors: Vec<WeightDescriptor>,
    sealed: Option<Arc<dyn SealedDeviceAllocation>>,
}

impl BoundWeights {
    pub(crate) fn view(&self, index: usize) -> Result<TensorView<'_>, String> {
        let descriptor = self.descriptors.get(index).ok_or_else(|| format!("fusion weight slot {index} was not bound at Compile; recreate the session with valid weight routing"))?;
        let (ptr, device) = match self.arena.as_ref() {
            Some(arena) => {
                let buffer = arena.buffer.as_ref().expect("live arena has backing");
                (DevicePtr(buffer.as_ptr()), buffer.device())
            }
            None => {
                let owner = self
                    .sealed
                    .as_ref()
                    .ok_or("fusion weights have no retained backing; recreate the session")?;
                (owner.ptr(), owner.device())
            }
        };
        let address = (ptr.0 as usize)
            .checked_add(descriptor.offset)
            .ok_or("fusion weight device address overflows; inspect provider allocation")?;
        Ok(TensorView::new(
            DevicePtr(address as *const _),
            descriptor.dtype,
            &descriptor.dims,
            &descriptor.strides,
            device,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nxrt_ir::{Node, NodeId, static_shape};
    use nxrt_memory_api::{DeviceAllocator, DeviceKey, HostAllocator, MemoryError};
    use std::{
        ptr::NonNull,
        sync::{
            Arc, Mutex,
            atomic::{AtomicUsize, Ordering},
        },
    };

    #[derive(Debug, Default)]
    struct Allocator {
        allocations: AtomicUsize,
        releases: AtomicUsize,
    }
    impl DeviceAllocator for Allocator {
        fn allocate(&self, bytes: usize, align: usize) -> Result<NonNull<u8>, MemoryError> {
            self.allocations.fetch_add(1, Ordering::Relaxed);
            HostAllocator.allocate(bytes, align)
        }
        unsafe fn release(
            &self,
            pointer: NonNull<u8>,
            bytes: usize,
            align: usize,
        ) -> nxrt_memory_api::AllocationReleaseOutcome {
            self.releases.fetch_add(1, Ordering::Relaxed);
            unsafe { HostAllocator.release(pointer, bytes, align) }
        }
        fn device(&self) -> DeviceKey {
            HostAllocator.device()
        }
    }

    fn graph_with_weights() -> (Graph, Graph, ValueId, ValueId) {
        let original = Graph::new();
        let mut graph = original.clone();
        let a = graph.create_value(DataType::Float32, static_shape([2]));
        graph.set_initializer(
            a,
            WeightRef::Inline(
                TensorData::from_raw(
                    DataType::Float32,
                    vec![2],
                    [1.5f32, -2.]
                        .into_iter()
                        .flat_map(f32::to_le_bytes)
                        .collect(),
                )
                .into(),
            ),
        );
        let b = graph.create_value(DataType::Uint4, static_shape([3]));
        graph.set_initializer(
            b,
            WeightRef::Inline(
                TensorData::from_raw(DataType::Uint4, vec![3], vec![0x21, 0x03]).into(),
            ),
        );
        graph.insert_node(Node::new(NodeId(0), "Test", vec![Some(a), Some(b)], vec![]));
        (original, graph, a, b)
    }

    #[test]
    fn unchanged_local_owned_constants_receive_backing_but_boundary_defaults_do_not() {
        let (_, mut graph, a, b) = graph_with_weights();
        let plan = WeightPlan::new(&graph, &graph).unwrap();
        assert!(plan.slots.contains_key(&a));
        assert!(plan.slots.contains_key(&b));
        graph.add_input(a);
        let plan = WeightPlan::new(&graph, &graph).unwrap();
        assert!(
            !plan.slots.contains_key(&a),
            "unchanged boundary defaults must use current ORT inputs"
        );
        assert!(plan.slots.contains_key(&b));
        graph.set_initializer(
            b,
            WeightRef::Unresolved {
                dtype: DataType::Uint4,
                dims: vec![3],
            },
        );
        assert!(
            WeightPlan::new(&graph, &graph).unwrap().slots.is_empty(),
            "an unresolved declaration never grants a storage capability"
        );
    }

    #[test]
    fn one_arena_survives_source_drop_and_repeated_reads_then_releases_once() {
        let (original, graph, a, b) = graph_with_weights();
        let plan = WeightPlan::new(&original, &graph).unwrap();
        let a_slot = plan.slots[&a];
        let b_slot = plan.slots[&b];
        let WeightRef::Inline(source) = &graph.initializers()[&a] else {
            panic!("inline source")
        };
        assert!(
            Arc::ptr_eq(source, &plan.tensors[a_slot].0),
            "planning must retain the original descriptor, not clone the tensor"
        );
        let source_lifetime = Arc::downgrade(source);
        drop(graph);
        assert!(
            source_lifetime.upgrade().is_some(),
            "the plan retains source bytes until synchronous upload"
        );
        let allocator = Arc::new(Allocator::default());
        let provider = EpHandle::Shared(Arc::new(Mutex::new(Box::new(
            nxrt_ep_cpu::CpuExecutionProvider::for_ort_plugin()
                .unwrap()
                .with_memory(allocator.clone())
                .unwrap(),
        ))));
        let weights = plan.bind(&provider).unwrap();
        assert!(
            source_lifetime.upgrade().is_none(),
            "completed upload does not retain an unnecessary source tensor"
        );
        let node = Node::new(NodeId(0), "Mul", vec![Some(a), Some(a)], vec![a]);
        let mut kernel = provider
            .with(|ep| ep.get_kernel(&node, &[vec![2], vec![2]], 24))
            .unwrap();
        kernel.set_constant_inputs(&[false, true]);
        drop(provider);
        for _ in 0..20 {
            let a = weights.view(a_slot).unwrap();
            let b = weights.view(b_slot).unwrap();
            assert_eq!(a.shape, [2]);
            assert_eq!(
                unsafe { std::slice::from_raw_parts(a.data_ptr::<f32>(), 2) },
                [1.5, -2.]
            );
            assert_eq!(
                unsafe { std::slice::from_raw_parts(b.data_ptr::<u8>(), 2) },
                [0x21, 0x03]
            );
            assert_eq!((a.data.0 as usize) % ALIGNMENT, 0);
            assert_eq!((b.data.0 as usize) % ALIGNMENT, 0);
            let inputs = [2f32, 3.];
            let mut output = [0f32; 2];
            let input = TensorView::new(
                DevicePtr(inputs.as_ptr().cast()),
                DataType::Float32,
                &[2],
                &[1],
                nxrt_ir::DeviceId::cpu(),
            );
            let destination = nxrt_ep_api::TensorMut::new(
                nxrt_ep_api::tensor::DevicePtrMut(output.as_mut_ptr().cast()),
                DataType::Float32,
                &[2],
                &[1],
                nxrt_ir::DeviceId::cpu(),
            );
            kernel.execute(&[input, a], &mut [destination]).unwrap();
            assert_eq!(output, [3., -6.]);
        }
        assert_eq!(allocator.allocations.load(Ordering::Relaxed), 1);
        assert_eq!(allocator.releases.load(Ordering::Relaxed), 0);
        assert!(
            weights
                .view(usize::MAX)
                .err()
                .unwrap()
                .contains("not bound")
        );
        drop(weights);
        assert_eq!(allocator.releases.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn computed_values_cannot_also_be_bound_as_immutable_initializers() {
        let (original, mut graph, a, b) = graph_with_weights();
        graph.insert_node(Node::new(NodeId(0), "Identity", vec![Some(b)], vec![a]));
        assert!(
            WeightPlan::new(&original, &graph)
                .err()
                .unwrap()
                .contains("node producer")
        );
    }

    #[test]
    fn unused_weights_need_no_arena_and_boundary_replacements_are_rejected() {
        let (_, mut graph, a, _) = graph_with_weights();
        let mut original = graph.clone();
        original.remove_initializer(a);
        original.add_input(a);
        assert!(
            WeightPlan::new(&original, &graph)
                .err()
                .unwrap()
                .contains("boundary input")
        );
        graph.remove_nodes(&graph.nodes().keys().collect::<Vec<_>>());
        let plan = WeightPlan::new(&Graph::new(), &graph).unwrap();
        assert!(plan.slots.is_empty());
    }
}
