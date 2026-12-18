//! Portable primitive kernels for the computed compact-row Host leaf.
//! Graph isolation, shape resolution, storage, and dispatch stay in nxrt-executor.

use std::sync::Arc;

use nxrt_ep_api::{
    Cost, DeviceBuffer, EpConfig, ExecutionProvider, Fence, Kernel, KernelFactory, KernelMatch,
    Result, TensorMut, TensorView, WorkspacePlanning,
    resources::ResourceDomain,
    tensor::{
        host::{
            checked_dense_byte_len, elem_offset, next_index, to_dense_bytes, to_dense_i64,
            write_dense_bytes,
        },
        host_concat::copy_concat,
        host_reshape::copy_shape_only,
        host_slice::copy_slice,
    },
};
use nxrt_ep_ops::{
    arithmetic::{BitwiseOp, ComputeDomain, ModDomain, SignedBinary, broadcast_effective_strides},
    constant::{ConstantFactory, numeric_value},
    host_predicates::{BoolBinOp, CmpOp, HostPredicate},
    tensor_metadata::TensorMetadataQuery,
};
use nxrt_ir::{
    Attribute, DataType, DeviceId, DeviceType, Node, Shape, TensorLayout, modulo::ModMode,
    shape_transform,
};

pub(crate) struct RowHost {
    memory: Arc<dyn ExecutionProvider>,
}

impl RowHost {
    pub(crate) fn new(memory: Arc<dyn ExecutionProvider>) -> Self {
        Self { memory }
    }
}

pub(super) fn admits_node(node: &Node, opset: u64) -> bool {
    Primitive::parse(node, opset).is_some()
}

#[derive(Clone, Copy)]
enum Binary {
    Add,
    Mul,
    Mod(ModMode),
    Xor,
}

impl Binary {
    fn signed(self) -> SignedBinary {
        match self {
            Self::Add => SignedBinary::Add,
            Self::Mul => SignedBinary::Mul,
            Self::Mod(mode) => SignedBinary::Mod(mode),
            Self::Xor => SignedBinary::Bitwise(BitwiseOp::Xor),
        }
    }

    fn supports(self, opset: u64, dtype: DataType) -> bool {
        match dtype {
            DataType::Int32 | DataType::Int64 | DataType::Uint8 => true,
            DataType::Float32 | DataType::Float16 | DataType::BFloat16 => match self {
                Self::Add | Self::Mul => true,
                Self::Mod(mode) => mode.validate_dtype(opset, dtype).is_ok(),
                Self::Xor => false,
            },
            _ => false,
        }
    }
}

enum Primitive {
    Binary(Binary, u64),
    Compare,
    And,
    Not,
    Where,
    Concat(i64),
    Constant,
    Reshape(bool),
    Shape(TensorMetadataQuery),
    Slice,
    Unsqueeze(Option<Vec<i64>>),
}

fn equality(dtype: DataType) -> Option<HostPredicate> {
    match dtype {
        DataType::Bool => Some(HostPredicate::Bool(BoolBinOp::Eq)),
        DataType::Int32 | DataType::Int64 | DataType::Float32 => {
            Some(HostPredicate::Compare(CmpOp::Eq))
        }
        _ => None,
    }
}

impl Primitive {
    fn parse(node: &Node, opset: u64) -> Option<Self> {
        if !node.is_default_domain() || !matches!(node.outputs(), [Some(_)]) {
            return None;
        }
        let inputs = node.inputs();
        let plain = node.attributes.is_empty();
        let pair = matches!(inputs, [Some(_), Some(_)]);
        let only = |key| node.attributes.keys().all(|name| name == key);
        match node.op_type.as_str() {
            "Add" if opset >= 7 && pair && plain => Some(Self::Binary(Binary::Add, opset)),
            "Mul" if opset >= 7 && pair && plain => Some(Self::Binary(Binary::Mul, opset)),
            "Mod" if opset >= 10 && pair && only("fmod") => {
                Some(Self::Binary(Binary::Mod(ModMode::parse(node).ok()?), opset))
            }
            "BitwiseXor" if opset >= 18 && pair && plain => Some(Self::Binary(Binary::Xor, opset)),
            "Equal" if opset >= 7 && pair && plain => Some(Self::Compare),
            "And" if opset >= 7 && pair && plain => Some(Self::And),
            "Not" if opset >= 1 && matches!(inputs, [Some(_)]) && plain => Some(Self::Not),
            "Where" if opset >= 9 && matches!(inputs, [Some(_), Some(_), Some(_)]) && plain => {
                Some(Self::Where)
            }
            "Concat"
                if opset >= 1
                    && !inputs.is_empty()
                    && inputs.iter().all(Option::is_some)
                    && only("axis") =>
            {
                Some(Self::Concat(node.attr("axis")?.as_int()?))
            }
            "Constant" if opset >= 1 && inputs.is_empty() && numeric_value(node).is_some() => {
                Some(Self::Constant)
            }
            "Reshape" if opset >= 5 && pair && (plain || (opset >= 14 && only("allowzero"))) => {
                match node.attr("allowzero") {
                    None | Some(Attribute::Int(0)) => Some(Self::Reshape(false)),
                    Some(Attribute::Int(1)) => Some(Self::Reshape(true)),
                    _ => None,
                }
            }
            "Shape" => TensorMetadataQuery::for_node(node, opset).map(Self::Shape),
            "Slice"
                if opset >= 10
                    && plain
                    && matches!(inputs, [Some(_), Some(_), Some(_), ..])
                    && inputs.len() <= 5 =>
            {
                Some(Self::Slice)
            }
            "Unsqueeze" if opset >= 13 && pair && plain => Some(Self::Unsqueeze(None)),
            "Unsqueeze"
                if (1..=12).contains(&opset) && matches!(inputs, [Some(_)]) && only("axes") =>
            {
                Some(Self::Unsqueeze(Some(
                    node.attr("axes")?.as_ints()?.to_vec(),
                )))
            }
            _ => None,
        }
    }

    fn supports(&self, types: &[DataType]) -> bool {
        let fixed_width = |dtype: DataType| dtype.byte_size() != 0 && !dtype.is_sub_byte();
        let data = |dtype: DataType| dtype.bit_size() != 0 && dtype != DataType::String;
        let index = |dtype| matches!(dtype, DataType::Int32 | DataType::Int64);
        match (self, types) {
            (Self::Binary(op, version), [left, right]) => {
                left == right && op.supports(*version, *left)
            }
            (Self::Compare, [left, right]) => left == right && equality(*left).is_some(),
            (Self::And, [DataType::Bool, DataType::Bool]) | (Self::Not, [DataType::Bool]) => true,
            (Self::Where, [DataType::Bool, yes, no]) => yes == no && fixed_width(*yes),
            (Self::Concat(_), [first, rest @ ..]) => {
                fixed_width(*first) && rest.iter().all(|dtype| dtype == first)
            }
            (Self::Constant, []) | (Self::Shape(_), [_]) => true,
            (Self::Reshape(_), [value, shape]) => data(*value) && index(*shape),
            (Self::Slice, [value, rest @ ..]) => {
                fixed_width(*value)
                    && rest.iter().enumerate().all(|(index_slot, &dtype)| {
                        index(dtype) || (index_slot >= 2 && dtype == DataType::Undefined)
                    })
            }
            (Self::Unsqueeze(Some(_)), [value]) => data(*value),
            (Self::Unsqueeze(None), [value, DataType::Int64]) => data(*value),
            _ => false,
        }
    }
}

impl ExecutionProvider for RowHost {
    fn name(&self) -> &str {
        "Drift portable compact-row Host leaf"
    }

    fn device_type(&self) -> DeviceType {
        DeviceType::Cpu
    }

    fn device_id(&self) -> DeviceId {
        self.memory.device_id()
    }

    fn resource_domain(&self) -> Option<&ResourceDomain> {
        self.memory.resource_domain()
    }

    fn initialize(&mut self, _: &EpConfig) -> Result<()> {
        Ok(())
    }

    fn shutdown(&mut self) -> Result<()> {
        Ok(())
    }

    fn supports_op(
        &self,
        node: &Node,
        opset: u64,
        _: &[Shape],
        types: &[DataType],
        _: &[TensorLayout],
    ) -> KernelMatch {
        if Primitive::parse(node, opset).is_some_and(|op| op.supports(types)) {
            KernelMatch::Supported {
                cost: Cost::ZERO,
                workspace_planning: WorkspacePlanning::None,
                required_input_layouts: None,
                output_layouts: Vec::new(),
            }
        } else {
            KernelMatch::Unsupported {
                reason: format!(
                    "the compact-row Host leaf cannot execute {}::{} at opset {opset} for {types:?}; use the original packed bank binding",
                    node.domain(),
                    node.op_type,
                ).into(),
            }
        }
    }

    fn get_kernel(
        &self,
        node: &Node,
        shapes: &[Vec<usize>],
        opset: u64,
    ) -> Result<Box<dyn Kernel>> {
        match Primitive::parse(node, opset) {
            Some(Primitive::Constant) => ConstantFactory.create(node, shapes),
            Some(Primitive::Shape(query)) => Ok(Box::new(query)),
            Some(op) => Ok(Box::new(RowKernel(node.op_type.clone(), op))),
            None => Err(super::invalid(format!(
                "unsupported compact-row Host primitive {}::{} at opset {opset}; keep the original packed bank binding",
                node.domain(),
                node.op_type,
            ))),
        }
    }

    fn allocate(&self, size: usize, alignment: usize) -> Result<DeviceBuffer> {
        self.memory.allocate(size, alignment)
    }

    fn deallocate(&self, buffer: DeviceBuffer) -> Result<()> {
        self.memory.deallocate(buffer)
    }

    fn copy(&self, src: &DeviceBuffer, dst: &mut DeviceBuffer, size: usize) -> Result<()> {
        self.memory.copy(src, dst, size)
    }

    fn copy_async(&self, src: &DeviceBuffer, dst: &mut DeviceBuffer, size: usize) -> Result<Fence> {
        self.copy(src, dst, size)?;
        Ok(Fence::default())
    }

    fn sync(&self) -> Result<()> {
        self.memory.sync()
    }
}

struct RowKernel(String, Primitive);

impl Kernel for RowKernel {
    fn uses_workspace(&self) -> bool {
        false
    }

    fn supports_strided_input(&self, _: usize) -> bool {
        true
    }

    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let name = &self.0;
        let [output] = outputs else {
            return Err(super::invalid(format!(
                "{name}: bind exactly one compact-row output"
            )));
        };
        match (&self.1, inputs) {
            (Primitive::Binary(op, opset), [left, right]) => {
                execute_binary(name, *op, *opset, left, right, output)
            }
            (Primitive::Compare, [left, _]) => equality(left.dtype)
                .ok_or_else(|| {
                    super::invalid(format!(
                        "{name}: unsupported compact-row equality dtype {:?}; bind matching Bool, Int32, Int64, or Float32 operands",
                        left.dtype
                    ))
                })?
                .execute(inputs, output),
            (Primitive::And, _) => HostPredicate::Bool(BoolBinOp::And).execute(inputs, output),
            (Primitive::Not, _) => HostPredicate::Not.execute(inputs, output),
            (Primitive::Where, _) => HostPredicate::Where.execute(inputs, output),
            // SAFETY: the selected executor has validated the full backing
            // ranges and completed prior Host work before invoking this leaf.
            (Primitive::Concat(axis), _) => unsafe { copy_concat(*axis, inputs, outputs) },
            (Primitive::Slice, _) => unsafe { copy_slice(inputs, outputs) },
            (Primitive::Reshape(allow_zero), [data, shape]) => {
                let expected =
                    shape_transform::reshape(data.shape, &to_dense_i64(shape)?, *allow_zero)
                        .map_err(|why| super::invalid(format!("{name}: {why}")))?;
                copy_reshaped(name, data, output, &expected)
            }
            (Primitive::Unsqueeze(legacy), [data, params @ ..]) => {
                let runtime_axes;
                let axes = match (legacy.as_deref(), params) {
                    (Some(axes), []) => axes,
                    (None, [axes]) if axes.dtype == DataType::Int64 && axes.shape.len() == 1 => {
                        runtime_axes = to_dense_i64(axes)?;
                        &runtime_axes
                    }
                    _ => {
                        return Err(super::invalid(
                            "Unsqueeze: bind one Int64 axis vector or the legacy axes attribute",
                        ));
                    }
                };
                let expected = shape_transform::unsqueeze(data.shape, axes, 1)
                    .map_err(|why| super::invalid(format!("{name}: {why}")))?;
                copy_reshaped(name, data, output, &expected)
            }
            _ => Err(super::invalid(format!(
                "{name}: bind all compact-row operands in their ONNX positions"
            ))),
        }
    }
}

fn copy_reshaped(
    name: &str,
    input: &TensorView<'_>,
    output: &mut TensorMut<'_>,
    expected: &[usize],
) -> Result<()> {
    if output.shape != expected {
        return Err(super::invalid(format!(
            "{name}: compact-row output shape {:?} differs from resolved shape {expected:?}; preserve its declared shape",
            output.shape,
        )));
    }
    // SAFETY: backing ranges and Host completion are checked by the selected executor.
    unsafe { copy_shape_only(name, input, output) }
}

fn execute_binary(
    name: &str,
    op: Binary,
    opset: u64,
    left: &TensorView<'_>,
    right: &TensorView<'_>,
    output: &mut TensorMut<'_>,
) -> Result<()> {
    let dtype = left.dtype;
    if left.is_absent()
        || right.is_absent()
        || output.is_absent()
        || !op.supports(opset, dtype)
        || right.dtype != dtype
        || output.dtype != dtype
    {
        return Err(super::invalid(format!(
            "{name}: bind matching numeric compact-row operands and output, got {dtype:?}, {:?}, {:?}",
            right.dtype, output.dtype,
        )));
    }
    if matches!(dtype, DataType::Int32 | DataType::Int64) {
        return op.signed().execute_host(left, right, output);
    }
    let shape = nxrt_ir::broadcast_shapes(left.shape, right.shape)
        .map_err(|why| super::invalid(format!("{name}: {why}")))?;
    if output.shape != shape {
        return Err(super::invalid(format!(
            "{name}: expected compact-row broadcast shape {shape:?}, got {:?}",
            output.shape
        )));
    }
    let size = dtype.byte_size();
    let (_, bytes) = checked_dense_byte_len(&shape, size)?;
    let left_steps = broadcast_effective_strides(left.shape, &shape)?;
    let right_steps = broadcast_effective_strides(right.shape, &shape)?;
    let left = to_dense_bytes(left)?;
    let right = to_dense_bytes(right)?;
    let mut result = Vec::new();
    result.try_reserve_exact(bytes).map_err(|error| {
        super::invalid(format!(
            "{name}: cannot stage {bytes} compact-row bytes: {error}"
        ))
    })?;
    let mut index = vec![0; shape.len()];
    for _ in 0..bytes / size {
        let a = elem_offset(&left_steps, &index) as usize * size;
        let b = elem_offset(&right_steps, &index) as usize * size;
        if dtype == DataType::Uint8 {
            let a = left[a];
            let b = right[b];
            result.push(match op {
                Binary::Add => a.c_add(b),
                Binary::Mul => a.c_mul(b),
                Binary::Mod(ModMode::Floor) => a.remainder::<true>(b),
                Binary::Mod(ModMode::Trunc) => a.remainder::<false>(b),
                Binary::Xor => a ^ b,
            });
        } else {
            let read = |bytes: &[u8], at| match dtype {
                DataType::Float16 => {
                    half::f16::from_le_bytes(bytes[at..at + 2].try_into().unwrap()).to_f32()
                }
                DataType::BFloat16 => {
                    half::bf16::from_le_bytes(bytes[at..at + 2].try_into().unwrap()).to_f32()
                }
                _ => f32::from_le_bytes(bytes[at..at + 4].try_into().unwrap()),
            };
            let a = read(&left, a);
            let b = read(&right, b);
            let value = match op {
                Binary::Add => a.c_add(b),
                Binary::Mul => a.c_mul(b),
                Binary::Mod(ModMode::Floor) => a.remainder::<true>(b),
                Binary::Mod(ModMode::Trunc) => a.remainder::<false>(b),
                Binary::Xor => unreachable!("floating point Xor is not admitted"),
            };
            match dtype {
                DataType::Float16 => result.extend(half::f16::from_f32(value).to_le_bytes()),
                DataType::BFloat16 => result.extend(half::bf16::from_f32(value).to_le_bytes()),
                _ => result.extend(value.to_le_bytes()),
            }
        }
        next_index(&shape, &mut index);
    }
    write_dense_bytes(output, &result)
}

#[cfg(test)]
pub(crate) mod test_storage {
    use super::*;
    use nxrt_ep_api::EpError;
    use nxrt_memory_api::{DeviceKey, HostAllocator, MemoryRole, Tier};
    use nxrt_memory_governor::{
        AllocationPublication, AllocationRequest, MemoryGovernor, ProcessMemoryManager,
        RegisteredMemoryContext, RegisteredMemoryHolder, RegisteredMemoryMechanism,
        ScopedMemoryBinding,
    };

    /// Actual Host allocation receipts and exact model domain, without a CPU
    /// executor in the portable leaf's storage path.
    pub(crate) struct GovernedHost {
        manager: ProcessMemoryManager,
        context: RegisteredMemoryContext,
        mechanism: RegisteredMemoryMechanism,
        holder: RegisteredMemoryHolder,
        binding: ScopedMemoryBinding,
        domain: ResourceDomain,
    }

    impl GovernedHost {
        pub(crate) fn new(
            manager: &ProcessMemoryManager,
            books: Arc<dyn MemoryGovernor + Send + Sync>,
        ) -> anyhow::Result<Self> {
            let authority = manager.register_authority(
                DeviceKey::HOST,
                "compact-row test Host authority",
                Arc::new(()),
                books,
            )?;
            let context = manager.register_provider_context(
                DeviceKey::HOST,
                "compact-row test Host allocator",
                Arc::new(()),
            )?;
            let mechanism = manager.register_allocator(
                &context,
                &authority,
                "compact-row test backing",
                Arc::new(HostAllocator),
            )?;
            let binding = manager.bind_registered(&mechanism)?;
            let holder = manager.register_holder(&authority, "compact-row test payload", None)?;
            let domain = ResourceDomain::new(manager);
            domain.register_funding(authority, "compact-row test resources")?;
            Ok(Self {
                manager: manager.clone(),
                context,
                mechanism,
                holder,
                binding,
                domain,
            })
        }
    }

    impl Drop for GovernedHost {
        fn drop(&mut self) {
            if let Err(error) = self
                .manager
                .unregister_holder(&self.holder)
                .and_then(|()| self.manager.retire(&self.mechanism))
                .and_then(|()| self.manager.remove_mechanism(&self.mechanism))
                .and_then(|()| self.manager.remove_provider_context(&self.context))
            {
                eprintln!("could not retire governed compact-row test storage: {error}");
            }
        }
    }

    impl ExecutionProvider for GovernedHost {
        fn name(&self) -> &str {
            "governed Host storage fixture"
        }
        fn device_type(&self) -> DeviceType {
            DeviceType::Cpu
        }
        fn device_id(&self) -> DeviceId {
            DeviceId::cpu()
        }
        fn resource_domain(&self) -> Option<&ResourceDomain> {
            Some(&self.domain)
        }
        fn initialize(&mut self, _: &EpConfig) -> Result<()> {
            Ok(())
        }
        fn shutdown(&mut self) -> Result<()> {
            Ok(())
        }
        fn supports_op(
            &self,
            _: &Node,
            _: u64,
            _: &[Shape],
            _: &[DataType],
            _: &[TensorLayout],
        ) -> KernelMatch {
            panic!("the portable row leaf, not storage, must claim and compile primitives")
        }
        fn get_kernel(&self, _: &Node, _: &[Vec<usize>], _: u64) -> Result<Box<dyn Kernel>> {
            panic!("the portable row leaf, not storage, must compile primitives")
        }
        fn allocate(&self, bytes: usize, alignment: usize) -> Result<DeviceBuffer> {
            let bytes = bytes.max(1);
            let extent = bytes as u64;
            let request = AllocationRequest::managed(
                bytes,
                alignment,
                Tier::Host,
                MemoryRole::Activation,
                self.holder.clone(),
                extent,
            );
            let owner = self
                .binding
                .allocate(
                    request,
                    AllocationPublication::exclusive(extent, extent, extent),
                )
                .map_err(|source| EpError::Backend {
                    operation: "allocate governed compact-row test payload",
                    source: Box::new(source),
                })?;
            Ok(DeviceBuffer::from_managed_allocation(
                Box::new(owner),
                DeviceId::cpu(),
            ))
        }
        fn deallocate(&self, buffer: DeviceBuffer) -> Result<()> {
            nxrt_tensor::host_allocator().deallocate(buffer)
        }
        fn copy(&self, src: &DeviceBuffer, dst: &mut DeviceBuffer, size: usize) -> Result<()> {
            nxrt_tensor::host_allocator().copy(src, dst, size)
        }
        fn copy_async(
            &self,
            src: &DeviceBuffer,
            dst: &mut DeviceBuffer,
            size: usize,
        ) -> Result<Fence> {
            self.copy(src, dst, size)?;
            Ok(Fence::default())
        }
        fn sync(&self) -> Result<()> {
            Ok(())
        }
    }
}
