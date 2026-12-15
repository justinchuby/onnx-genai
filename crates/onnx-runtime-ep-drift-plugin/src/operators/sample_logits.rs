//! Metal GPU device-side logits sampler for `pkg.nxrt._private::SampleLogits`.
//!
//! Executes both greedy (`argmax` + finiteness check) and stochastic
//! (`Temperature -> TopK (k <= 64) -> TopP -> MinP -> Categorical`) sampling
//! directly on the device logits buffer (zero host logits copy) in 2 Metal
//! dispatches (~0.05–0.10 ms on 248K vocab).

use std::sync::Arc;

use onnx_runtime_ep_api::{EpError, Kernel, Result, TensorMut, TensorView};
use onnx_runtime_ir::{
    DataType, Node, RUNTIME_DOMAIN, Shape, as_static_shape,
    sample_logits::{self, MAX_FAST_TOP_K, PARAMS_LEN, RESULT_LEN},
};

use crate::drift::builder::{Builder, Scalar, Tensor, Value};

const PASS1_GROUPS: u32 = 64;
const WG_THREADS: u32 = 256;
const TOPK_SLOTS: usize = MAX_FAST_TOP_K; // 64
const TOPK_BUF: usize = TOPK_SLOTS * 2; // 128

pub(crate) fn matches(node: &Node) -> bool {
    node.domain() == RUNTIME_DOMAIN && node.op_type == sample_logits::OP && node.version == Some(1)
}

pub(crate) fn admit(shapes: &[Shape], dtypes: &[DataType]) -> bool {
    let [logits_shape, params_shape] = shapes else {
        return false;
    };
    if dtypes != [DataType::Float32, DataType::Float32] {
        return false;
    }
    let (Some(logits_dims), Some(params_dims)) =
        (as_static_shape(logits_shape), as_static_shape(params_shape))
    else {
        return false;
    };
    sample_logits::single_row_vocab(&logits_dims).is_some_and(|v| i32::try_from(v).is_ok())
        && params_dims == [PARAMS_LEN]
}

pub(crate) fn emit_graph(
    builder: &mut Builder,
    logits: &Value,
    params: &Value,
    vocab: usize,
    subgroup: bool,
) -> Result<Value> {
    if !subgroup || !builder.supports_x_workgroup(WG_THREADS)? {
        return Err(EpError::KernelFailed(
            "SampleLogits on Metal requires subgroup support and 256-thread workgroups".into(),
        ));
    }
    let vocab_i32 = i32::try_from(vocab)
        .map_err(|_| EpError::KernelFailed("SampleLogits vocab exceeds INT32".into()))?;
    let logits_flat = builder.reshape(logits, [1, 1, 1, vocab_i32])?;
    let params_flat = builder.reshape(params, [1, 1, 1, PARAMS_LEN as i32])?;

    let pass1_src = pass1_source(vocab);
    let partials_w = (PASS1_GROUPS as i32) * (TOPK_SLOTS as i32);
    // SAFETY: validated single-row FP32 logits [1,1,1,vocab] and [1,1,1,6] params;
    // each of the 64 workgroups writes its disjoint 64-entry slice in `partials`
    // and its unique non-finite flag entry in `flags`.
    let p1 = unsafe {
        builder.shader(
            &pass1_src,
            &[(c"logits", &logits_flat), (c"params", &params_flat)],
            &[
                (
                    c"partials",
                    Tensor::new([1, 1, partials_w, 4], Scalar::I32)?,
                ),
                (
                    c"flags",
                    Tensor::new([1, 1, PASS1_GROUPS as i32, 4], Scalar::I32)?,
                ),
            ],
            Some([WG_THREADS * PASS1_GROUPS, 1, 1]),
            Some([WG_THREADS, 1, 1]),
        )
    }?;
    let partials = &p1[0];
    let flags = &p1[1];

    let pass2_src = pass2_source(vocab);
    // SAFETY: Pass 2 reduces the 64 workgroup partial tables and flags into
    // `[1, 1, 1, 2]` (`[token_id, non_finite]`).
    let p2 = unsafe {
        builder.shader(
            &pass2_src,
            &[
                (c"partials", partials),
                (c"flags", flags),
                (c"params", &params_flat),
            ],
            &[(
                c"output",
                Tensor::new([1, 1, 1, RESULT_LEN as i32], Scalar::I32)?,
            )],
            Some([WG_THREADS, 1, 1]),
            Some([WG_THREADS, 1, 1]),
        )
    }?;
    Ok(p2.into_iter().next().expect("SampleLogits output"))
}

fn pass1_source(vocab: usize) -> String {
    let float_order = crate::top_k::FLOAT_ORDER_SNIPPET;
    format!(
        r#"
MAIN_FUNCTION($0) {{
  threadgroup uint tg_keys[{TOPK_BUF}];
  threadgroup int tg_idx[{TOPK_BUF}];
  threadgroup uint tg_best_k[8];
  threadgroup int tg_best_i[8];
  threadgroup int tg_nf[8];
  threadgroup int tg_hit[2];
  int local = ucl::GetLocalId<0>();
  int wg = ucl::GetGroupId<0>();
  int sg = local >> 5;
  int lane = local & 31;

  float4 p0 = args.params.Read(0, 0, 0);
  float4 p1 = args.params.Read(0, 0, 1);
  float temp = p0.x;
  int top_k = int(p0.y + 0.5f);
  bool is_greedy = (p1.x != 0.0f) || (temp <= 0.0f) || (top_k == 1);
  if (top_k > {TOPK_SLOTS}) top_k = {TOPK_SLOTS};
  if (top_k < 1) top_k = 1;

  int chunk_per_wg = ({vocab} + {PASS1_GROUPS} - 1) / {PASS1_GROUPS};
  // Align per-WG slice start to 4 so float4 reads are exact.
  chunk_per_wg = ((chunk_per_wg + 3) / 4) * 4;
  int start = wg * chunk_per_wg;
  int end = min(start + chunk_per_wg, {vocab});

  int local_nf = 0;
  if (is_greedy) {{
    uint best_key = 0u;
    int best_id = {vocab};
    for (int idx = start + local * 4; idx < end; idx += {WG_THREADS} * 4) {{
      float4 v = args.logits.Read(0, 0, idx >> 2);
      for (int c = 0; c < 4; ++c) {{
        int pos = idx + c;
        if (pos >= end) break;
        float val = v[c];
        if (!isfinite(val)) {{
          local_nf = 1;
        }} else {{
          uint order_bits = ucl::Reinterpret<float, uint>(val);
          uint key;
          {float_order}
          if (key > best_key || (key == best_key && pos < best_id)) {{
            best_key = key;
            best_id = pos;
          }}
        }}
      }}
    }}
    uint sg_best = simd_max(best_key);
    int sg_id = simd_min(best_key == sg_best ? best_id : {vocab});
    int sg_nf = simd_max(local_nf);
    if (lane == 0) {{
      tg_best_k[sg] = sg_best;
      tg_best_i[sg] = sg_id;
      tg_nf[sg] = sg_nf;
    }}
    ucl::SyncThreads<WorkGroup, Local>();
    if (local == 0) {{
      uint gk = 0u;
      int gi = {vocab};
      int gnf = 0;
      for (int s = 0; s < 8; ++s) {{
        gnf |= tg_nf[s];
        uint k = tg_best_k[s];
        int i = tg_best_i[s];
        if (k > gk || (k == gk && i < gi)) {{
          gk = k;
          gi = i;
        }}
      }}
      int4 out_p = int4(int(gk), gi, 0, 0);
      int4 out_f = int4(gnf, 0, 0, 0);
      args.partials.Write(out_p, wg * {TOPK_SLOTS}, 0, 0);
      args.flags.Write(out_f, wg, 0, 0);
    }}
    return;
  }}

  // Stochastic top-k (2..=64): threshold-skipping rolling bitonic merge in 1 KB SRAM.
  if (local < {TOPK_SLOTS}) {{
    int pos = start + local;
    uint key = 0u;
    int id = {vocab};
    if (pos < end) {{
      float val = args.logits.Read(0, 0, pos >> 2)[pos & 3];
      if (!isfinite(val)) {{
        local_nf = 1;
      }} else {{
        uint order_bits = ucl::Reinterpret<float, uint>(val);
        {float_order}
        id = pos;
      }}
    }}
    tg_keys[local] = key;
    tg_idx[local] = id;
  }}
  ucl::SyncThreads<WorkGroup, Local>();
  // Sort initial [0..64] descending.
  for (int width = 2; width <= {TOPK_SLOTS}; width *= 2) {{
    for (int stride = width / 2; stride > 0; stride /= 2) {{
      if (local < {TOPK_SLOTS} / 2) {{
        int left = local + (local / stride) * stride;
        int right = left + stride;
        uint a = tg_keys[left], b = tg_keys[right];
        int ia = tg_idx[left], ib = tg_idx[right];
        bool rw = (b > a) || (b == a && ib < ia);
        bool desc = (left & width) == 0;
        if (rw == desc) {{
          tg_keys[left] = b; tg_keys[right] = a;
          tg_idx[left] = ib; tg_idx[right] = ia;
        }}
      }}
      ucl::SyncThreads<WorkGroup, Local>();
    }}
  }}
  for (int base = start + {TOPK_SLOTS}; base < end; base += {TOPK_SLOTS}) {{
    uint thresh = tg_keys[top_k - 1];
    int thresh_id = tg_idx[top_k - 1];
    int hit = 0;
    uint key = 0u;
    int id = {vocab};
    if (local < {TOPK_SLOTS}) {{
      int pos = base + local;
      if (pos < end) {{
        float val = args.logits.Read(0, 0, pos >> 2)[pos & 3];
        if (!isfinite(val)) {{
          local_nf = 1;
        }} else {{
          uint order_bits = ucl::Reinterpret<float, uint>(val);
          {float_order}
          id = pos;
          if (key > thresh || (key == thresh && id < thresh_id)) hit = 1;
        }}
      }}
      tg_keys[{TOPK_SLOTS} + local] = key;
      tg_idx[{TOPK_SLOTS} + local] = id;
    }}
    if (sg < 2) {{
      int sg_h = simd_max(hit);
      if (lane == 0) tg_hit[sg] = sg_h;
    }}
    ucl::SyncThreads<WorkGroup, Local>();
    if ((tg_hit[0] | tg_hit[1]) == 0) {{
      ucl::SyncThreads<WorkGroup, Local>();
      continue;
    }}
    // Sort [64..128] ascending.
    for (int width = 2; width <= {TOPK_SLOTS}; width *= 2) {{
      for (int stride = width / 2; stride > 0; stride /= 2) {{
        if (local < {TOPK_SLOTS} / 2) {{
          int lp = local + (local / stride) * stride;
          int left = {TOPK_SLOTS} + lp;
          int right = left + stride;
          uint a = tg_keys[left], b = tg_keys[right];
          int ia = tg_idx[left], ib = tg_idx[right];
          bool rw = (b > a) || (b == a && ib < ia);
          bool desc = (lp & width) != 0;
          if (rw == desc) {{
            tg_keys[left] = b; tg_keys[right] = a;
            tg_idx[left] = ib; tg_idx[right] = ia;
          }}
        }}
        ucl::SyncThreads<WorkGroup, Local>();
      }}
    }}
    // Bitonic merge [0..64] (desc) with [64..128] (asc).
    if (local < {TOPK_SLOTS}) {{
      uint a = tg_keys[local], b = tg_keys[{TOPK_SLOTS} + local];
      int ia = tg_idx[local], ib = tg_idx[{TOPK_SLOTS} + local];
      if (b > a || (b == a && ib < ia)) {{
        tg_keys[local] = b;
        tg_idx[local] = ib;
      }}
    }}
    ucl::SyncThreads<WorkGroup, Local>();
    for (int stride = {TOPK_SLOTS} / 2; stride > 0; stride /= 2) {{
      if (local < {TOPK_SLOTS} / 2) {{
        int left = local + (local / stride) * stride;
        int right = left + stride;
        uint a = tg_keys[left], b = tg_keys[right];
        int ia = tg_idx[left], ib = tg_idx[right];
        if (b > a || (b == a && ib < ia)) {{
          tg_keys[left] = b; tg_keys[right] = a;
          tg_idx[left] = ib; tg_idx[right] = ia;
        }}
      }}
      ucl::SyncThreads<WorkGroup, Local>();
    }}
  }}
  int sg_nf = simd_max(local_nf);
  if (lane == 0) tg_nf[sg] = sg_nf;
  ucl::SyncThreads<WorkGroup, Local>();
  if (local < {TOPK_SLOTS}) {{
    int4 out_p = int4(int(tg_keys[local]), tg_idx[local], 0, 0);
    args.partials.Write(out_p, wg * {TOPK_SLOTS} + local, 0, 0);
  }}
  if (local == 0) {{
    int gnf = 0;
    for (int s = 0; s < 8; ++s) gnf |= tg_nf[s];
    int4 out_f = int4(gnf, 0, 0, 0);
    args.flags.Write(out_f, wg, 0, 0);
  }}
}}
"#
    )
}

fn pass2_source(vocab: usize) -> String {
    format!(
        r#"
MAIN_FUNCTION($0) {{
  threadgroup uint tg_keys[{TOPK_BUF}];
  threadgroup int tg_idx[{TOPK_BUF}];
  threadgroup int tg_nf;
  int local = ucl::GetLocalId<0>();

  float4 p0 = args.params.Read(0, 0, 0);
  float4 p1 = args.params.Read(0, 0, 1);
  float temp = p0.x;
  int top_k = int(p0.y + 0.5f);
  float top_p = p0.z;
  float min_p = p0.w;
  bool is_greedy = (p1.x != 0.0f) || (temp <= 0.0f) || (top_k == 1);
  float rng_val = clamp(p1.y, 0.0f, 1.0f);
  bool temp_last = (p1.z != 0.0f);
  if (top_k > {TOPK_SLOTS}) top_k = {TOPK_SLOTS};
  if (top_k < 1) top_k = 1;

  if (local == 0) {{
    int nf = 0;
    for (int g = 0; g < {PASS1_GROUPS}; ++g) {{
      nf |= args.flags.Read(g, 0, 0).x;
    }}
    tg_nf = nf;
  }}
  ucl::SyncThreads<WorkGroup, Local>();

  if (is_greedy) {{
    if (local == 0) {{
      uint gk = 0u;
      int gi = {vocab};
      for (int g = 0; g < {PASS1_GROUPS}; ++g) {{
        int4 entry = args.partials.Read(g * {TOPK_SLOTS}, 0, 0);
        uint k = uint(entry.x);
        int i = entry.y;
        if (i < {vocab} && (k > gk || (k == gk && i < gi))) {{
          gk = k;
          gi = i;
        }}
      }}
      int chosen = (gi < {vocab}) ? gi : 0;
      int4 res = int4(chosen, tg_nf, 0, 0);
      args.output.Write(res, 0, 0, 0);
    }}
    return;
  }}

  // Load group 0 into [0..64] (already sorted descending).
  if (local < {TOPK_SLOTS}) {{
    int4 entry = args.partials.Read(local, 0, 0);
    tg_keys[local] = uint(entry.x);
    tg_idx[local] = entry.y;
  }}
  ucl::SyncThreads<WorkGroup, Local>();

  // Rolling bitonic merge groups 1..63 into [0..64] descending.
  for (int g = 1; g < {PASS1_GROUPS}; ++g) {{
    if (local < {TOPK_SLOTS}) {{
      // Load group g reversed (descending -> ascending!) into [64..128] in 0 sort steps!
      int rev = ({TOPK_SLOTS} - 1) - local;
      int4 entry = args.partials.Read(g * {TOPK_SLOTS} + rev, 0, 0);
      tg_keys[{TOPK_SLOTS} + local] = uint(entry.x);
      tg_idx[{TOPK_SLOTS} + local] = entry.y;
    }}
    ucl::SyncThreads<WorkGroup, Local>();
    if (local < {TOPK_SLOTS}) {{
      uint a = tg_keys[local], b = tg_keys[{TOPK_SLOTS} + local];
      int ia = tg_idx[local], ib = tg_idx[{TOPK_SLOTS} + local];
      if (b > a || (b == a && ib < ia)) {{
        tg_keys[local] = b;
        tg_idx[local] = ib;
      }}
    }}
    ucl::SyncThreads<WorkGroup, Local>();
    for (int stride = {TOPK_SLOTS} / 2; stride > 0; stride /= 2) {{
      if (local < {TOPK_SLOTS} / 2) {{
        int left = local + (local / stride) * stride;
        int right = left + stride;
        uint a = tg_keys[left], b = tg_keys[right];
        int ia = tg_idx[left], ib = tg_idx[right];
        if (b > a || (b == a && ib < ia)) {{
          tg_keys[left] = b; tg_keys[right] = a;
          tg_idx[left] = ib; tg_idx[right] = ia;
        }}
      }}
      ucl::SyncThreads<WorkGroup, Local>();
    }}
  }}

  // Apply filters + categorical draw on thread 0 (<= 64 items):
  // - temp_last == false: Temperature -> TopP -> MinP -> Categorical
  // - temp_last == true:  TopP -> MinP -> Temperature -> Categorical (llama.cpp default)
  if (local == 0) {{
    float vals[{TOPK_SLOTS}];
    int ids[{TOPK_SLOTS}];
    int count = 0;
    for (int i = 0; i < top_k; ++i) {{
      int id = tg_idx[i];
      if (id >= {vocab}) break;
      uint k = tg_keys[i];
      uint bits = (k & 0x80000000u) != 0u ? (k ^ 0x80000000u) : ~k;
      float v = ucl::Reinterpret<uint, float>(bits);
      if (!temp_last && temp != 1.0f) v /= temp;
      vals[count] = v;
      ids[count] = id;
      count += 1;
    }}
    if (count == 0) {{
      int4 res = int4(0, tg_nf, 0, 0);
      args.output.Write(res, 0, 0, 0);
      return;
    }}
    float max_v = vals[0];
    float weights[{TOPK_SLOTS}];
    float sum_w = 0.0f;
    for (int i = 0; i < count; ++i) {{
      weights[i] = exp(vals[i] - max_v);
      sum_w += weights[i];
    }}
    // Top-P truncation (sorted descending by prob, keep at least 1).
    int p_count = count;
    if (top_p < 1.0f && sum_w > 0.0f) {{
      float cum = 0.0f;
      for (int i = 0; i < count; ++i) {{
        cum += weights[i] / sum_w;
        if (cum >= top_p) {{
          p_count = i + 1;
          break;
        }}
      }}
    }}
    // Min-P truncation relative to post-TopP renormalized max probability.
    float p_sum = 0.0f;
    for (int i = 0; i < p_count; ++i) p_sum += weights[i];
    float min_p_thresh = (min_p > 0.0f && p_sum > 0.0f) ? (min(min_p, 1.0f) * (weights[0] / p_sum)) : 0.0f;
    int surv_ids[{TOPK_SLOTS}];
    float surv_vals[{TOPK_SLOTS}];
    float surv_w[{TOPK_SLOTS}];
    int surv = 0;
    for (int i = 0; i < p_count; ++i) {{
      float prob = (p_sum > 0.0f) ? (weights[i] / p_sum) : 0.0f;
      if (min_p <= 0.0f || prob >= min_p_thresh || surv == 0) {{
        surv_ids[surv] = ids[i];
        surv_vals[surv] = vals[i];
        surv_w[surv] = weights[i];
        surv += 1;
      }}
    }}
    if (temp_last && temp != 1.0f) {{
      float max_s = surv_vals[0] / temp;
      for (int i = 0; i < surv; ++i) {{
        surv_w[i] = exp(surv_vals[i] / temp - max_s);
      }}
    }}
    // Sort survivors by ascending token ID to match CPU `sample_categorical` order.
    for (int i = 1; i < surv; ++i) {{
      int key_id = surv_ids[i];
      float key_w = surv_w[i];
      int j = i - 1;
      while (j >= 0 && surv_ids[j] > key_id) {{
        surv_ids[j + 1] = surv_ids[j];
        surv_w[j + 1] = surv_w[j];
        j -= 1;
      }}
      surv_ids[j + 1] = key_id;
      surv_w[j + 1] = key_w;
    }}
    float final_sum = 0.0f;
    for (int i = 0; i < surv; ++i) final_sum += surv_w[i];
    int chosen = surv_ids[surv - 1];
    if (final_sum > 0.0f) {{
      float cum = 0.0f;
      for (int i = 0; i < surv; ++i) {{
        cum += surv_w[i] / final_sum;
        if (rng_val < cum) {{
          chosen = surv_ids[i];
          break;
        }}
      }}
    }}
    int4 res = int4(chosen, tg_nf, 0, 0);
    args.output.Write(res, 0, 0, 0);
  }}
}}
"#
    )
}

type CompiledSampleLogits = Option<(Vec<usize>, Box<dyn Kernel>)>;

/// Standalone compiled kernel wrapper for single-node `SampleLogits` sessions.
pub(crate) struct SampleLogitsKernel {
    backend: Arc<crate::Backend>,
    compiled: std::sync::Mutex<CompiledSampleLogits>,
}

pub(crate) fn prepare(_node: &Node, backend: Arc<crate::Backend>) -> Result<Box<dyn Kernel>> {
    Ok(Box::new(SampleLogitsKernel {
        backend,
        compiled: std::sync::Mutex::new(None),
    }))
}

impl Kernel for SampleLogitsKernel {
    fn uses_workspace(&self) -> bool {
        false
    }

    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let [logits, _params] = inputs else {
            return Err(EpError::KernelFailed(
                "SampleLogits expects 2 inputs: logits and params".into(),
            ));
        };
        let [_out] = outputs else {
            return Err(EpError::KernelFailed(
                "SampleLogits expects 1 output: result".into(),
            ));
        };
        let _vocab = sample_logits::single_row_vocab(logits.shape).ok_or_else(|| {
            EpError::KernelFailed(format!(
                "SampleLogits requires single-row logits shape, got {:?}",
                logits.shape
            ))
        })?;
        let mut guard = self
            .compiled
            .lock()
            .map_err(|_| EpError::KernelFailed("SampleLogits cache lock poisoned".into()))?;
        if guard
            .as_ref()
            .is_none_or(|(shape, _)| shape.as_slice() != logits.shape)
        {
            let mut g = onnx_runtime_ir::Graph::new();
            g.set_opset_import(RUNTIME_DOMAIN, 1);
            let l_shape = Shape::from(
                logits
                    .shape
                    .iter()
                    .map(|&d| onnx_runtime_ir::Dim::Static(d))
                    .collect::<Vec<_>>(),
            );
            let l_id = g.create_value(DataType::Float32, l_shape);
            let p_id = g.create_value(
                DataType::Float32,
                onnx_runtime_ir::static_shape([PARAMS_LEN]),
            );
            let r_id = g.create_value(DataType::Int32, onnx_runtime_ir::static_shape([RESULT_LEN]));
            g.add_input(l_id);
            g.add_input(p_id);
            g.add_output(r_id);
            let mut n = Node::new(
                onnx_runtime_ir::NodeId(0),
                sample_logits::OP,
                vec![Some(l_id), Some(p_id)],
                vec![r_id],
            );
            n.set_domain(RUNTIME_DOMAIN);
            n.version = Some(1);
            g.insert_node(n);
            let kernel = crate::drift::graph::prepare(self.backend.primitive_api.clone(), &g)?;
            *guard = Some((logits.shape.to_vec(), kernel));
        }
        let (_, kernel) = guard.as_ref().expect("compiled above");
        kernel.execute(inputs, outputs)
    }
}
