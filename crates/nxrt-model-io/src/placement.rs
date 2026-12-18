//! Inert storage placement. Constructing a description never loads a backend.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MemoryType {
    CpuInput,
    CpuOutput,
    Default,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AllocatorType {
    Device,
    Arena,
}
#[derive(Clone, Debug)]
pub enum MemoryPlacement {
    Cpu {
        allocator: AllocatorType,
    },
    Device {
        name: String,
        id: i32,
        memory_type: MemoryType,
    },
    WebGpu,
}
impl MemoryPlacement {
    pub fn cpu() -> Self {
        Self::Cpu {
            allocator: AllocatorType::Arena,
        }
    }
    pub fn cuda(id: i32) -> Self {
        Self::Device {
            name: "Cuda".into(),
            id,
            memory_type: MemoryType::Default,
        }
    }
    pub fn device_name(&self) -> &str {
        match self {
            Self::Cpu { .. } => "Cpu",
            Self::Device { name, .. } => name,
            Self::WebGpu => "WebGPU_Buffer",
        }
    }
    pub fn device_id(&self) -> i32 {
        match self {
            Self::Device { id, .. } => *id,
            _ => 0,
        }
    }
    pub fn memory_type(&self) -> MemoryType {
        match self {
            Self::Device { memory_type, .. } => *memory_type,
            _ => MemoryType::Default,
        }
    }
    pub fn is_host_accessible(&self) -> bool {
        matches!(self, Self::Cpu { .. })
    }
}
/// A backend allocator may expose its inert storage description without
/// resolving an execution-library handle.
pub trait TensorPlacement {
    fn descriptor(&self) -> MemoryPlacement;
    fn is_host_accessible(&self) -> bool;
}
impl TensorPlacement for MemoryPlacement {
    fn descriptor(&self) -> MemoryPlacement {
        self.clone()
    }
    fn is_host_accessible(&self) -> bool {
        self.is_host_accessible()
    }
}
