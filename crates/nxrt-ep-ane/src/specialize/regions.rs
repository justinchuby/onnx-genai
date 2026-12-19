//! ANE-only matched regions. Inspect producers and immutable weights before
//! deciding which original graph dependencies the compiled operation needs.
use super::*;
// A region replaces only the requested result. Shared intermediate values
// stay live when another consumer (or a graph output) needs them.
pub(super) enum Region {
    Framed {
        signal: ValueId,
        indices: ValueId,
        scale: f32,
        center: f32,
        window: ValueId,
        basis: ValueId,
        projection: ValueId,
    },
    Spectrum {
        signal: ValueId,
        window: ValueId,
        basis: Option<ValueId>,
        length: usize,
        hop: usize,
        pad: usize,
        projection: ValueId,
        floor: f32,
    },
    SpatialMax {
        source: ValueId,
        weight: ValueId,
    },
    Normalize(ValueId, f32),
    MagnitudePower(ValueId, f32),
    Sigmoid(ValueId),
    Mean(ValueId, Vec<i64>),
}
impl Region {
    pub(super) fn source(&self) -> ValueId {
        match *self {
            Self::Framed { signal, .. } | Self::Spectrum { signal, .. } => signal,
            Self::SpatialMax { source, .. }
            | Self::Sigmoid(source)
            | Self::Mean(source, _)
            | Self::Normalize(source, _)
            | Self::MagnitudePower(source, _) => source,
        }
    }
    pub(super) fn detect(g: &Graph, n: &Node) -> Result<Option<Self>> {
        let id = input(n, 0)?;
        let prev = |v, op| producer(g, v, op);
        match n.op_type.as_str() {
            "MatMul"
                if let Ok(first) = prev(id, "MatMul")
                    && let Ok(mul) = prev(input(first, 0)?, "Mul")
                    && let Ok(reshape) = prev(input(mul, 0)?, "Reshape")
                    && let Ok(gather) = prev(input(reshape, 0)?, "Gather")
                    && let Ok(split) = prev(input(gather, 0)?, "Reshape") =>
            {
                if gather.attr("axis").and_then(|a| a.as_int()) != Some(1) {
                    return Err("framed Gather must select axis one".into());
                }
                let signal = input(split, 0)?;
                let indices = input(gather, 1)?;
                let window = input(mul, 1)?;
                let [frames, groups] = dims(g, indices)?[..] else {
                    return Err("expected rank-two framing indices".into());
                };
                let [1, blocks, lanes] = dims(g, input(gather, 0)?)?[..] else {
                    return Err("expected grouped waveform".into());
                };
                if dims(g, input(mul, 0)?)? != [1, frames, groups * lanes]
                    || dims(g, window)? != [groups * lanes]
                    || dims(g, signal)? != [1, blocks * lanes]
                {
                    return Err("inconsistent waveform and frame extents".into());
                }
                // Folding the offset into the bias avoids cancellation of a DC
                // signal against a rounded FP16 frequency basis.
                let (signal, scale, center) = if let Ok(scale) = prev(signal, "Mul")
                    && let Ok(sub) = prev(input(scale, 0)?, "Sub")
                    && let Ok([factor]) = floats(g, input(scale, 1)?)
                    && let Ok([center]) = floats(g, input(sub, 1)?)
                    && dims(g, input(sub, 0)?)? == dims(g, signal)?
                {
                    (input(sub, 0)?, *factor, *center)
                } else {
                    (signal, 1., 0.)
                };
                Ok(Some(Self::Framed {
                    signal,
                    scale,
                    center,
                    indices,
                    window,
                    basis: input(first, 1)?,
                    projection: input(n, 1)?,
                }))
            }
            "Log"
                if let Ok(max) = prev(id, "Max")
                    && let Ok(mat) = prev(input(max, 0)?, "MatMul")
                    && let Ok(n) = prev(input(mat, 0)?, "ReduceL2") =>
            {
                let [floor] = *floats(g, input(max, 1)?)? else {
                    return Err("expected a scalar magnitude floor".into());
                };
                let projection = input(mat, 1)?;
                let id = input(n, 0)?;
                let (padded, length, basis) = if let Ok(dft) = prev(id, "DFT") {
                    let r = prev(input(dft, 0)?, "Reshape")?;
                    let attr = |name| dft.attr(name).and_then(|a| a.as_int());
                    if dims(g, input(dft, 0)?)?.last() != Some(&1)
                        || attr("axis") != Some(-2)
                        || attr("onesided") != Some(1)
                        || attr("inverse").unwrap_or(0) != 0
                    {
                        return Err(
                            "expected forward one-sided DFT over the last real sequence".into()
                        );
                    }
                    let [len] = ints(g, input(dft, 1)?)?[..] else {
                        return Err("expected scalar DFT length".into());
                    };
                    (input(r, 0)?, usize::try_from(len)?, None)
                } else {
                    let r = prev(id, "Reshape")?;
                    let m = prev(input(r, 0)?, "MatMul")?;
                    let weight = input(m, 1)?;
                    let [len, _] = dims(g, weight)?[..] else {
                        return Err("expected a two-dimensional complex basis".into());
                    };
                    (input(m, 0)?, len, Some(weight))
                };
                let pad_node = prev(padded, "Pad")?;
                let mul = prev(input(pad_node, 0)?, "Mul")?;
                let window = input(mul, 0)?;
                let r = prev(input(mul, 1)?, "Reshape")?;
                let tr = prev(input(r, 0)?, "Transpose")?;
                let conv = prev(input(tr, 0)?, "Conv")?;
                let signal = input(prev(input(conv, 0)?, "Reshape")?, 0)?;
                let filter = input(conv, 1)?;
                let [width, 1, kernel, 1] = dims(g, filter)?[..] else {
                    return Err("expected one-dimensional frame extraction".into());
                };
                let [hop, 1] = conv
                    .attr("strides")
                    .and_then(|a| a.as_ints())
                    .ok_or("expected frame strides")?
                else {
                    return Err("invalid frame strides".into());
                };
                let hop = usize::try_from(*hop)?;
                let pad = hop / 2;
                let [1, frames, bins, 2] = dims(g, id)?[..] else {
                    return Err("expected real/imaginary pairs".into());
                };
                if width != kernel
                    || hop > i32::MAX as usize
                    || hop == 0
                    || hop % 2 != 0
                    || hop.checked_mul(2) != Some(width)
                    || pad_node.inputs().len() != 2
                    || pad_node
                        .attr("mode")
                        .is_some_and(|v| v.as_str() != Some("constant"))
                    || max.inputs().len() != 2
                    || n.attr("keepdims").and_then(|v| v.as_int()) != Some(0)
                    || !floor.is_finite()
                    || floor <= 0.
                    || dims(g, padded)? != [1, frames, length]
                    || dims(g, input(mul, 1)?)? != [1, frames, width]
                    || dims(g, input(conv, 0)?)? != [1, 1, frames * hop, 1]
                    || conv.attr("group").is_some_and(|v| v.as_int() != Some(1))
                    || conv
                        .attr("dilations")
                        .is_some_and(|v| v.as_ints() != Some(&[1, 1]))
                    || conv
                        .attr("auto_pad")
                        .is_some_and(|v| v.as_str() != Some("NOTSET"))
                    || length < width
                    // Bound generated real and imaginary bases by the source
                    // frame bank. Larger padding requires an FFT lowering.
                    || (basis.is_none() && length>2*width)
                    || bins != length / 2 + 1
                    || dims(g, signal)? != [1, frames * hop]
                    || dims(g, window)? != [1, 1, width]
                    || conv.inputs().len() != 2
                    || conv.attr("pads").and_then(|a| a.as_ints())
                        != Some(&[pad as i64, 0, pad as i64, 0])
                    || tr.attr("perm").and_then(|a| a.as_ints()) != Some(&[0, 2, 3, 1])
                    || ints(g, input(pad_node, 1)?)? != [0, 0, 0, 0, 0, (length - width) as i64]
                    || ints(g, input(n, 1)?)? != [-1]
                    || floats(g, filter)?
                        .iter()
                        .enumerate()
                        .any(|(i, &v)| v != if i / width == i % width { 1. } else { 0. })
                {
                    return Err("expected contiguous half-overlap identity frames and a zero-padded real spectrum".into());
                }
                Ok(Some(Self::Spectrum {
                    signal,
                    window,
                    basis,
                    length,
                    hop,
                    pad,
                    projection,
                    floor,
                }))
            }
            "ReduceMax" if dims(g, id)?.len() == 5 => {
                let r = prev(id, "Reshape")?;
                let mat = prev(input(r, 0)?, "MatMul")?;
                if ints(g, input(n, 1)?)? != [1, 2]
                    || n.attr("keepdims").and_then(|a| a.as_int()) != Some(0)
                {
                    return Err("expected reduction over both spatial axes".into());
                }
                let [1, height, width, groups, channels] = dims(g, id)?[..] else {
                    return Err("expected batch-one grouped projection".into());
                };
                let spatial = dims(g, input(mat, 0)?)?;
                if spatial.len() != 4
                    || spatial[..3] != [1, height, width]
                    || dims(g, input(mat, 1)?)? != [spatial[3], groups * channels]
                {
                    return Err("spatial axes or projection groups changed across Reshape".into());
                }
                Ok(Some(Self::SpatialMax {
                    source: input(mat, 0)?,
                    weight: input(mat, 1)?,
                }))
            }
            "Pow"
                if let Ok(square) = prev(id, "Mul")
                    && input(square, 0)? == input(square, 1)?
                    && let Ok([exponent]) = floats(g, input(n, 1)?)
                    && *exponent > 0. =>
            {
                Ok(Some(Self::MagnitudePower(
                    input(square, 0)?,
                    2. * *exponent,
                )))
            }
            "Div"
                if let Ok(add) = prev(input(n, 1)?, "Add")
                    && let Ok(max) = prev(input(add, 0)?, "ReduceMax")
                    && input(max, 0)? == id
                    && dims(g, id)?.len() == 2
                    && dims(g, id)?[0] == 1
                    && ints(g, input(max, 1)?)? == [1]
                    && let Ok([eps]) = floats(g, input(add, 1)?)
                    && *eps > 0. =>
            {
                Ok(Some(Self::Normalize(id, *eps)))
            }
            "Div"
                if let Ok(sum) = prev(id, "ReduceSum")
                    && g.is_constant_initializer(input(n, 1)?) =>
            {
                let axes = ints(g, input(sum, 1)?)?;
                let src = input(sum, 0)?;
                let shape = dims(g, src)?;
                let count = axes
                    .iter()
                    .try_fold(1usize, |n, &a| {
                        n.checked_mul(shape[nxrt_ir::try_resolve_axis(a, shape.len())?])
                    })
                    .ok_or("invalid mean axes")?;
                Ok((floats(g, input(n, 1)?)? == [count as f32]).then_some(Self::Mean(src, axes)))
            }
            "Div"
                if g.is_constant_initializer(id)
                    && floats(g, id)? == [1.]
                    && let Ok(add) = prev(input(n, 1)?, "Add")
                    && g.is_constant_initializer(input(add, 0)?)
                    && floats(g, input(add, 0)?)? == [1.]
                    && let Ok(exp) = prev(input(add, 1)?, "Exp")
                    && let Ok(neg) = prev(input(exp, 0)?, "Neg") =>
            {
                Ok(Some(Self::Sigmoid(input(neg, 0)?)))
            }
            _ => Ok(None),
        }
    }
}
impl Compiler<'_> {
    pub(super) fn region(&mut self, r: Region, out: ValueId) -> Result<Tensor> {
        let x = self.value(r.source())?;
        let b = &self.b;
        let g = self.g;
        let shape = dims(g, out)?;
        match r {
            Region::Mean(_, axes) => reshape(b, &b.reduction_mean(&x, &axes)?, &shape),
            Region::MagnitudePower(_, power) => Ok(b.power(&b.absolute(&x)?, &scalar(b, power)?)?),
            Region::Normalize(_, eps) => {
                let axes = if x.shape().len() == 4 {
                    &[2, 3][..]
                } else {
                    &[1][..]
                };
                let scaled = b.multiplication(&x, &scalar(b, 128.)?)?;
                let denom = b.addition(
                    &b.reduction_maximum(&scaled, axes)?,
                    &scalar(b, eps * 128.)?,
                )?;
                Ok(b.division(&scaled, &denom)?)
            }
            Region::Sigmoid(_) => logistic(b, &x),
            Region::SpatialMax { weight, .. } => {
                let [1, h, w, k] = x.shape()[..] else {
                    return Err("expected batch-one spatial features".into());
                };
                let [1, classes, channels] = shape[..] else {
                    return Err("expected grouped spatial scores".into());
                };
                let width = classes * channels;
                if dims(g, weight)? != [k, width] {
                    return Err("score matrix and class dimensions disagree".into());
                }
                let src = b.reshape(&x, [h * w, k])?;
                let w = floats(g, weight)?;
                let mut scores = vec![];
                // Limit each temporary score matrix to about 128K elements.
                let tile = (131072 / src.shape()[0] / channels).max(1);
                for start in (0..classes).step_by(tile) {
                    let end = (start + tile).min(classes);
                    let y = project(b, &src, w, width, start * channels, end * channels)?;
                    scores.push(
                        b.reshape(&b.reduction_maximum(&y, &[0])?, [1, end - start, channels])?,
                    );
                }
                if let [score] = scores.as_slice() {
                    return Ok(*score);
                }
                Ok(b.concat(&scores.iter().collect::<Vec<_>>(), 1, false)?)
            }
            Region::Spectrum {
                window,
                basis,
                length,
                hop,
                pad,
                projection,
                floor,
                ..
            } => {
                let bins = length / 2 + 1;
                let [1, frames, channels] = shape[..] else {
                    return Err("expected batch-one magnitude matrix".into());
                };
                if dims(g, projection)? != [bins, channels] {
                    return Err("spectrum projection must match frequency bins and channels".into());
                }
                let samples = b.reshape(&x, [1, 1, frames * 2, pad])?;
                let padded = b.pad(&samples, [1, 1, 0, 0], ane::PadFillMode::Constant, 0.)?;
                let chunks = b.reshape(&padded, [1, frames + 1, hop])?;
                let a = b.slice(&chunks, [0, 0, 0], [1, frames, hop])?;
                let d = b.slice(&chunks, [0, 1, 0], [1, frames, hop])?;
                let frames = b.concat(&[&a, &d], 2, false)?;
                let win = floats(g, window)?;
                let matrix = if let Some(id) = basis {
                    if dims(g, id)? != [length, 2 * bins] {
                        return Err("unexpected complex projection width".into());
                    }
                    Some(floats(g, id)?)
                } else {
                    None
                };
                let component = |imag: bool| -> Result<Tensor> {
                    let weights = embed(
                        b,
                        &[bins, win.len()],
                        (0..bins).flat_map(|j| {
                            win.iter().enumerate().map(move |(i, w)| {
                                let coefficient = if let Some(m) = matrix {
                                    m[2 * (i * bins + j) + usize::from(imag)]
                                } else {
                                    let phase =
                                        -std::f64::consts::TAU * (i * j) as f64 / length as f64;
                                    (if imag { phase.sin() } else { phase.cos() }) as f32
                                };
                                w * coefficient * 256.
                            })
                        }),
                    )?;
                    let v = b.linear(&frames, &weights, None)?;
                    Ok(b.multiplication(&v, &v)?)
                };
                let norm = b.square_root(&b.addition(&component(false)?, &component(true)?)?)?;
                // Push the power-of-two scale through the linear projection and
                // max. Undo it after log to avoid flushing small floors to zero.
                let mel = project(b, &norm, floats(g, projection)?, channels, 0, channels)?;
                let clipped = b.maximum(&mel, &scalar(b, 256. * floor)?)?;
                Ok(b.subtraction(&b.logarithm(&clipped, 0.)?, &scalar(b, 256f32.ln())?)?)
            }
            Region::Framed {
                indices,
                scale,
                center,
                window,
                basis,
                projection,
                ..
            } => {
                let [1, count, channels] = shape[..] else {
                    return Err("expected framed projection output".into());
                };
                let [rows, groups] = dims(g, indices)?[..] else {
                    return Err("expected rank-two indices".into());
                };
                let win = floats(g, window)?;
                let raw = constant(g, indices, DataType::Int64)?;
                let ids: &[i64] =
                    bytemuck::try_cast_slice(&raw.data).map_err(|_| "unaligned frame offsets")?;
                if rows != count || rows < 2 || win.len() % groups != 0 {
                    return Err("invalid framing geometry".into());
                }
                let stride = usize::try_from(ids[groups])?;
                let hop = stride
                    .checked_mul(win.len() / groups)
                    .ok_or("frame step overflow")?;
                let len = x.shape().iter().product::<usize>();
                if hop == 0
                    || (count - 1)
                        .checked_mul(hop)
                        .and_then(|v| v.checked_add(win.len()))
                        .is_none_or(|end| end > len)
                    || ids
                        .iter()
                        .enumerate()
                        .any(|(i, &v)| v != (i / groups * stride + i % groups) as i64)
                {
                    return Err(
                        "Gather indices must be in-bounds consecutive overlapping windows".into(),
                    );
                }
                let [samples, freq] = dims(g, basis)?[..] else {
                    return Err("expected frequency matrix".into());
                };
                if samples != win.len() || dims(g, projection)? != [freq, channels] {
                    return Err("inconsistent spectral projection dimensions".into());
                }
                let a = floats(g, basis)?;
                let m = floats(g, projection)?;
                let taps = samples.div_ceil(hop);
                let chunks = count + taps - 1;
                let row = *x.shape().last().unwrap();
                let padded = (chunks * hop).max(len).div_ceil(row);
                // Round to the least common multiple of row width and hop.
                let (mut a_stride, mut b_stride) = (row, hop);
                while b_stride != 0 {
                    (a_stride, b_stride) = (b_stride, a_stride % b_stride);
                }
                let rows = padded.next_multiple_of(hop / a_stride);
                if rows * row > 2 * len {
                    return Err("hop alignment would more than double waveform storage".into());
                }
                let x = if scale != 1. {
                    b.multiplication(&x, &scalar(b, scale)?)?
                } else {
                    x
                };
                let tiled = b.reshape(&x, [1, 1, len / row, row])?;
                let extended = b.pad(
                    &tiled,
                    [0, rows - len / row, 0, 0],
                    ane::PadFillMode::Constant,
                    0.,
                )?;
                let blocks = b.reshape(&extended, [1, 1, rows * row / hop, hop])?;
                let src = b.transpose(
                    &b.slice(&blocks, [0; 4], [1, 1, chunks, hop])?,
                    [0, 3, 1, 2],
                )?;
                let size = nxrt_ir::checked_numel(&[channels, hop, taps])
                    .ok_or("framed projection size overflow")?;
                if size > a.len() + m.len() {
                    return Err(
                        "fused frame weights exceed the source projections; use a narrower output"
                            .into(),
                    );
                }
                let mut kernel = Vec::new();
                kernel.try_reserve_exact(size)?;
                kernel.resize(size, 0f32);
                for (j, band) in kernel.chunks_exact_mut(hop * taps).enumerate() {
                    for k in 0..freq {
                        let v = m[k * channels + j];
                        if v != 0. {
                            for i in 0..samples {
                                band[i % hop * taps + i / hop] += a[i * freq + k] * v;
                            }
                        }
                    }
                    for i in 0..samples {
                        band[i % hop * taps + i / hop] *= win[i];
                    }
                }
                let bias = embed(
                    b,
                    &[channels],
                    kernel
                        .chunks_exact(hop * taps)
                        .map(|band| -center * scale * band.iter().sum::<f32>()),
                )?;
                let w = embed(b, &[channels, hop, 1, taps], kernel.into_iter())?;
                let y = b.convolution_2d(&src, &w, Some(&bias), &Default::default())?;
                reshape(b, &b.transpose(&y, [0, 2, 3, 1])?, &shape)
            }
        }
    }
}
