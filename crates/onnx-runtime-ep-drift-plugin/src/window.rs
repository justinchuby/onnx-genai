//! FP32 signal windows generated on the selected GPU.

use std::sync::{Arc, Mutex};

use onnx_runtime_ep_api::{EpError, Kernel, Result, TensorMut, TensorView};
use onnx_runtime_ir::{DataType, Node};

use super::{Backend, DeviceGraph, diagnostic, region::builder::Builder};

#[derive(Clone, Copy)]
enum Kind {
    Hann,
    Hamming,
    Blackman,
}

pub(super) struct Window {
    kind: Kind,
    periodic: bool,
}

impl Window {
    pub(super) fn parse(node: &Node, opset: u64, shapes: &[Vec<usize>]) -> Option<Self> {
        if !node.is_default_domain()
            || opset < 17
            || !matches!(node.inputs.as_slice(), [Some(_)])
            || !matches!(node.outputs.as_slice(), [Some(_)])
            || !matches!(shapes, [size] if size.is_empty())
            || node
                .attributes
                .keys()
                .any(|key| !matches!(key.as_str(), "periodic" | "output_datatype"))
        {
            return None;
        }
        let kind = match node.op_type.as_str() {
            "HannWindow" => Kind::Hann,
            "HammingWindow" => Kind::Hamming,
            "BlackmanWindow" => Kind::Blackman,
            _ => return None,
        };
        let periodic = match node.attr("periodic").map(|attr| attr.as_int()) {
            None | Some(Some(1)) => true,
            Some(Some(0)) => false,
            _ => return None,
        };
        if node
            .attr("output_datatype")
            .is_some_and(|attr| attr.as_int() != Some(i64::from(DataType::Float32.to_onnx())))
        {
            return None;
        }
        Some(Self { kind, periodic })
    }

    pub(super) fn supports(dtypes: &[DataType]) -> bool {
        matches!(dtypes, [DataType::Int32 | DataType::Int64])
    }

    pub(super) fn prepare(self, backend: Arc<Backend>) -> Box<dyn Kernel> {
        Box::new(WindowKernel {
            spec: self,
            backend,
            graph: Mutex::new(None),
        })
    }
}

struct WindowKernel {
    spec: Window,
    backend: Arc<Backend>,
    graph: Mutex<Option<(i32, DeviceGraph)>>,
}

impl Kernel for WindowKernel {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let fail = |reason: &str| EpError::KernelFailed(format!("ML Drift window: {reason}"));
        let ([size], [output]) = (inputs, outputs) else {
            return Err(fail("expected one size scalar and one output"));
        };
        if !Window::supports(&[size.dtype])
            || !size.shape.is_empty()
            || !size.device.is_host_accessible()
            || size.is_absent()
            || output.dtype != DataType::Float32
            || !output.device.is_host_accessible()
            || !output.is_contiguous()
            || output.is_absent()
        {
            return Err(fail(
                "expected a host integer scalar size and dense FP32 output",
            ));
        }
        size.validate()?;
        output.validate()?;
        // SAFETY: the validated host input contains one scalar of the checked dtype.
        let count = unsafe {
            if size.dtype == DataType::Int64 {
                size.data_ptr::<i64>().read_unaligned()
            } else {
                i64::from(size.data_ptr::<i32>().read_unaligned())
            }
        };
        let count = i32::try_from(count)
            .ok()
            .filter(|count| (0..=i32::MAX - 3).contains(count))
            .ok_or_else(|| fail("size must be nonnegative and within GPU index limits"))?;
        if output.shape != [count as usize] {
            return Err(fail("output length does not match the runtime size"));
        }
        if count == 0 {
            return Ok(());
        }
        let parameter = count as f32 - f32::from(u8::from(!self.spec.periodic));
        let mut cache = self
            .graph
            .lock()
            .map_err(|_| fail("compiled graph lock is poisoned"))?;
        let mut error = [0; 1024];
        let graph = match cache.as_ref() {
            Some((cached, graph)) if *cached == count => graph,
            _ => {
                let mut builder = Builder::new(&self.backend.builder_api)?;
                let parameter = builder.float_input([1, 1, 1, 1])?;
                let source = window_source(self.spec.kind);
                let result = builder.named_word_shader(
                    [(c"parameter", parameter)],
                    [1, 1, 1, count],
                    None,
                    &source,
                )?;
                let handle = builder.finish(&[result])?;
                &cache
                    .insert((
                        count,
                        DeviceGraph {
                            handle,
                            backend: Arc::clone(&self.backend),
                        },
                    ))
                    .1
            }
        };
        let destination = output.data_ptr_mut::<f32>();
        let mut staging = Vec::<f32>::new();
        let pointer = if destination.is_aligned() {
            destination
        } else {
            staging.resize(count as usize, 0.0);
            staging.as_mut_ptr()
        };
        // SAFETY: the scalar parameter and output cover the compiled ports.
        let status = unsafe {
            (graph.backend.run)(
                graph.handle.as_ptr(),
                [std::ptr::from_ref(&parameter).cast()].as_ptr(),
                [pointer.cast()].as_ptr(),
                error.as_mut_ptr(),
                error.len(),
            )
        };
        if status != 0 {
            return Err(diagnostic("execute window", &error));
        }
        if !staging.is_empty() {
            // SAFETY: staging and the validated output have equal logical byte lengths.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    staging.as_ptr().cast::<u8>(),
                    destination.cast(),
                    count as usize * size_of::<f32>(),
                );
            }
        }
        Ok(())
    }
}

fn window_source(kind: Kind) -> String {
    use super::unary_shader::append_portable_trig;
    use std::fmt::Write;

    let mut source = String::from(
        r#"
MAIN_FUNCTION($0) {
  int slice = ucl::GetGlobalId<2>();
  if (slice >= args.output.Slices()) return;
  float denominator = args.parameter.Read(0, 0, 0).x;
  int4 result = ucl::Init<int4>(0);
  for (int lane = 0; lane < 4; ++lane) {
    int index = slice * 4 + lane;
    if (index < args.output.Channels()) {
      if (denominator == 0.0f) {
        result[lane] = 2143289344;
      } else {
        float n = ucl::Convert<float>(index);
        float pi = 3.14159265358979323846f;
"#,
    );
    let mut append_wave = |name: &str, angle: &str, sine: bool| {
        writeln!(source, "float {name}; {{ float value = {angle};").unwrap();
        append_portable_trig(&mut source, sine);
        writeln!(source, "{name} = value; }}").unwrap();
    };
    match kind {
        Kind::Hann => {
            append_wave("wave", "n * pi / denominator", true);
            source.push_str("result[lane] = ucl::Reinterpret<float, int>(wave * wave);\n");
        }
        Kind::Hamming => {
            append_wave("wave", "n * pi * 2.0f / denominator", false);
            source.push_str(
                r#"
        float alpha = 25.0f / 46.0f;
        result[lane] = ucl::Reinterpret<float, int>(alpha - wave * (1.0f - alpha));
"#,
            );
        }
        Kind::Blackman => {
            append_wave("first", "n * (pi * 2.0f) / denominator", false);
            append_wave("second", "n * (pi * 4.0f) / denominator", false);
            source.push_str(
                r#"
        float a = first * -0.5f;
        float b = second * 0.08f;
        result[lane] = ucl::Reinterpret<float, int>((a + b) + 0.42f);
"#,
            );
        }
    }
    source.push_str(
        r#"
      }
    }
  }
  args.output.Write(result, 0, 0, slice);
}
"#,
    );
    source
}
