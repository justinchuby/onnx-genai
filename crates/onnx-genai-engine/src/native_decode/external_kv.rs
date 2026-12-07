//! Own caller-allocated KV buffers across fixed-shape native plugin forwards.

use std::{collections::BTreeMap, ffi::c_void, path::PathBuf, ptr::NonNull};

use anyhow::{Context, bail, ensure};
use onnx_genai_metadata::DecoderAbi;
use onnx_runtime_ir::{DataType, as_static_shape};
use onnx_runtime_session::{DeviceBindingTransferStats, ExternalMemorySpec};

use super::{NativeDecodeDevice, NativeDecodeSession, TokenId};
use crate::LogitsBatch;

/// Extent consumed by one model port axis during native decode.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum NativeDecodeExtent {
    Query,
    Past,
    QueryAndPast,
}

/// An owned device allocation for one dense KV tensor.
///
/// # Safety
/// The allocation must be exclusive, initialized or GPU-writable as appropriate,
/// on the selected executor's device, and valid at the returned address for
/// `byte_len` bytes for the entire lifetime of its owner. The address cannot
/// change when the owner moves.
pub unsafe trait NativeExternalKvBuffer {
    fn address(&self) -> NonNull<c_void>;
    fn byte_len(&self) -> usize;
}

struct KvTensor<B> {
    dtype: DataType,
    shape: Vec<usize>,
    buffer: B,
}

/// A native generation cursor using externally allocated KV tensors.
///
/// The caller supplies model ABI metadata and a device allocator. Each forward
/// selects the exact shape profile for its query and current prefix. A shape
/// change loads a new executor, so the model and external weights must remain
/// unchanged for the cursor's lifetime. State is committed only after the
/// full forward and logits validation succeed.
pub struct NativeExternalKvDecoder<B> {
    model: PathBuf,
    device: NativeDecodeDevice,
    abi: DecoderAbi,
    shape_axes: Vec<(String, usize, NativeDecodeExtent)>,
    executor: Option<((usize, usize), NativeDecodeSession)>,
    past: BTreeMap<String, KvTensor<B>>,
    prefix_len: usize,
    binding_stats: Vec<DeviceBindingTransferStats>,
}

impl<B: NativeExternalKvBuffer> NativeExternalKvDecoder<B> {
    pub fn new(
        model: PathBuf,
        device: NativeDecodeDevice,
        abi: DecoderAbi,
        shape_axes: Vec<(String, usize, NativeDecodeExtent)>,
    ) -> anyhow::Result<Self> {
        ensure!(
            matches!(
                device,
                NativeDecodeDevice::Plugin {
                    require_full_graph: true,
                    ..
                }
            ),
            "external KV decode requires a native plugin configured with require_full_graph=true"
        );
        ensure!(
            !shape_axes.is_empty(),
            "declare the native decoder port axes for query and KV lengths"
        );
        Ok(Self {
            model,
            device,
            abi,
            shape_axes,
            executor: None,
            past: BTreeMap::new(),
            prefix_len: 0,
            binding_stats: Vec::new(),
        })
    }

    pub fn prefix_len(&self) -> usize {
        self.prefix_len
    }

    /// The currently compiled shape profile, available after the first load.
    pub fn compiled_graph(&self) -> Option<&onnx_runtime_ir::Graph> {
        self.executor
            .as_ref()
            .map(|(_, executor)| executor.compiled_graph())
    }

    /// Return the Session transfer counters from the last committed forward.
    pub fn binding_transfer_stats(&self) -> &[DeviceBindingTransferStats] {
        &self.binding_stats
    }

    /// Borrow the currently committed KV buffers without exporting host copies.
    pub fn cached_buffers(&self) -> impl Iterator<Item = (&str, &B)> {
        self.past
            .iter()
            .map(|(name, tensor)| (name.as_str(), &tensor.buffer))
    }

    /// Write the next prefix into fresh allocations and return native logits.
    ///
    /// The allocator is invoked with each present port's dtype and exact shape.
    /// On failure, the previous prefix and its original buffers stay available.
    pub fn forward(
        &mut self,
        tokens: &[TokenId],
        mut allocate: impl FnMut(DataType, &[usize]) -> anyhow::Result<B>,
    ) -> anyhow::Result<LogitsBatch> {
        ensure!(
            !tokens.is_empty(),
            "external KV forward requires at least one token"
        );
        let query = tokens.len();
        let past = self.prefix_len;
        let total = past
            .checked_add(query)
            .context("external KV prefix length overflows")?;
        let profile = (query, past);
        if self
            .executor
            .as_ref()
            .is_none_or(|(active, _)| *active != profile)
        {
            let mut device = self.device.clone();
            let NativeDecodeDevice::Plugin {
                dimension_overrides,
                ..
            } = &mut device
            else {
                bail!("external KV decoder lost its configured native plugin");
            };
            dimension_overrides.extend(self.shape_axes.iter().map(|(port, axis, extent)| {
                let value = match extent {
                    NativeDecodeExtent::Query => query,
                    NativeDecodeExtent::Past => past,
                    NativeDecodeExtent::QueryAndPast => total,
                };
                (port.clone(), *axis, value)
            }));
            let decoder =
                NativeDecodeSession::load_with_io(&self.model, device, Some(&self.abi), None)
                    .with_context(|| {
                        format!("compile external KV decoder for query {query} and past {past}")
                    })?;
            self.executor = Some((profile, decoder));
        }
        let (_, decoder) = self
            .executor
            .as_mut()
            .context("external KV executor was not prepared")?;
        let mut next = BTreeMap::new();
        let mut bindings = Vec::with_capacity(decoder.present_to_past.len() + self.past.len());
        for (input, tensor) in &self.past {
            // SAFETY: these buffers remain read-only throughout this synchronous step.
            bindings.push(unsafe {
                decoder.bind_external_kv(ExternalMemorySpec::input(
                    input,
                    None::<String>,
                    tensor.dtype,
                    tensor.shape.clone(),
                    tensor.shape.clone(),
                    tensor.buffer.address().as_ptr(),
                    tensor.buffer.byte_len(),
                ))
            }?);
        }
        for port in decoder.session.outputs() {
            let Some(input) = decoder.present_to_past.get(&port.name) else {
                continue;
            };
            ensure!(
                !next.contains_key(input),
                "multiple present KV outputs map to '{input}'; declare one output per past port"
            );
            let shape = as_static_shape(&port.shape).with_context(|| {
                format!("external KV output '{}' needs a concrete shape", port.name)
            })?;
            let buffer = allocate(port.dtype, &shape).with_context(|| {
                format!(
                    "allocate external KV output '{}' with shape {shape:?}",
                    port.name
                )
            })?;
            // SAFETY: the allocator's buffer owner guarantees a distinct, stable
            // writable allocation. The map retains it until every binding drops.
            bindings.push(unsafe {
                decoder.bind_external_kv(ExternalMemorySpec::output(
                    &port.name,
                    port.dtype,
                    shape.clone(),
                    shape.clone(),
                    buffer.address().as_ptr(),
                    buffer.byte_len(),
                ))
            }?);
            next.insert(
                input.clone(),
                KvTensor {
                    dtype: port.dtype,
                    shape,
                    buffer,
                },
            );
        }
        let result = decoder.decode_with_external_kv(tokens, past, &mut bindings)?;
        self.binding_stats = bindings
            .iter()
            .map(|binding| binding.transfer_stats())
            .collect();
        drop(bindings);
        self.past = next;
        self.prefix_len = total;
        Ok(result)
    }
}
