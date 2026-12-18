use nxrt_ep_api::{DevicePtr, DevicePtrMut, TensorMut, TensorView};
use nxrt_ir::{DataType, DeviceId, compute_contiguous_strides, read_vec_le};

pub(crate) struct Owned {
    pub bytes: Vec<u8>,
    pub shape: Vec<usize>,
    pub dtype: DataType,
    strides: Vec<i64>,
}

impl Owned {
    fn new(dtype: DataType, shape: &[usize], bytes: Vec<u8>) -> Self {
        Self {
            bytes,
            shape: shape.to_vec(),
            dtype,
            strides: compute_contiguous_strides(shape).unwrap(),
        }
    }

    pub fn f32(shape: &[usize], data: &[f32]) -> Self {
        Self::new(
            DataType::Float32,
            shape,
            data.iter().flat_map(|x| x.to_le_bytes()).collect(),
        )
    }

    pub fn i32(shape: &[usize], data: &[i32]) -> Self {
        Self::new(
            DataType::Int32,
            shape,
            data.iter().flat_map(|x| x.to_le_bytes()).collect(),
        )
    }

    pub fn i64(shape: &[usize], data: &[i64]) -> Self {
        Self::new(
            DataType::Int64,
            shape,
            data.iter().flat_map(|x| x.to_le_bytes()).collect(),
        )
    }

    pub fn u8(shape: &[usize], data: &[u8]) -> Self {
        Self::new(DataType::Uint8, shape, data.to_vec())
    }

    pub fn bool_(shape: &[usize], data: &[bool]) -> Self {
        Self::new(
            DataType::Bool,
            shape,
            data.iter().copied().map(u8::from).collect(),
        )
    }

    pub fn bf16_bits(shape: &[usize], bits: &[u16]) -> Self {
        Self::new(
            DataType::BFloat16,
            shape,
            bits.iter().flat_map(|bits| bits.to_le_bytes()).collect(),
        )
    }

    pub fn with_view(mut self, shape: &[usize], strides: &[i64]) -> Self {
        self.shape = shape.to_vec();
        self.strides = strides.to_vec();
        self
    }

    pub fn zeros_f32(shape: &[usize]) -> Self {
        Self::zeros(DataType::Float32, shape)
    }

    pub fn zeros(dtype: DataType, shape: &[usize]) -> Self {
        Self::new(
            dtype,
            shape,
            vec![0; dtype.storage_bytes(shape.iter().product())],
        )
    }

    pub fn view(&self) -> TensorView<'_> {
        TensorView::new(
            DevicePtr(self.bytes.as_ptr().cast()),
            self.dtype,
            &self.shape,
            &self.strides,
            DeviceId::cpu(),
        )
    }

    pub fn view_mut(&mut self) -> TensorMut<'_> {
        TensorMut::new(
            DevicePtrMut(self.bytes.as_mut_ptr().cast()),
            self.dtype,
            &self.shape,
            &self.strides,
            DeviceId::cpu(),
        )
    }

    pub fn to_f32(&self) -> Vec<f32> {
        read_vec_le(&self.bytes).unwrap()
    }

    pub fn to_i32(&self) -> Vec<i32> {
        read_vec_le(&self.bytes).unwrap()
    }

    pub fn to_i64(&self) -> Vec<i64> {
        read_vec_le(&self.bytes).unwrap()
    }

    pub fn to_u8(&self) -> Vec<u8> {
        self.bytes.clone()
    }
}
