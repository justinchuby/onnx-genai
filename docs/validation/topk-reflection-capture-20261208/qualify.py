import hashlib, json, os, shutil, subprocess
from pathlib import Path
source=Path("/private/tmp/nxrt-index-proof-mlx-source-20261208")
fusion=source/"rust/src/ops/packed/fusion.rs"
candidate=fusion.read_bytes()
baseline=Path("/private/tmp/nxrt-qwen4-regional-mlx-source/rust/src/ops/packed/fusion.rs").read_bytes()
out=Path("/tmp/nxrt-index-proof-qualified-v2-20261208");out.mkdir(exist_ok=False)
sha=lambda path:hashlib.sha256(Path(path).read_bytes()).hexdigest()
receipt={"arms":{},"ir_source_sha256":sha("/private/tmp/nxrt-architecture-followup-20261208/crates/onnx-runtime-ir/src/index_provenance.rs")}
command=["cargo","+1.100.1","build","--release","--offline","--message-format=json", "--config",'patch.crates-io.onnx-runtime-ir.path="/private/tmp/nxrt-architecture-followup-20261208/crates/onnx-runtime-ir"']
host="/tmp/nxrt-architecture-followup-target/release/build/onnx-runtime-session/3daa361c8b24f9ca/out/onnx_runtime_session-3daa361c8b24f9ca"
receipt["host_executable_sha256"]=sha(host)
try:
 for arm,payload in [("baseline",baseline),("candidate",candidate)]:
  fusion.write_bytes(payload)
  with (out/(arm+".build.jsonl")).open("w") as stdout,(out/(arm+".build.log")).open("w") as stderr:
   subprocess.run(command,cwd=source/"rust",stdout=stdout,stderr=stderr,check=True)
  events=[json.loads(line) for line in (out/(arm+".build.jsonl")).read_text().splitlines()]
  leaf=[event for event in events if event.get("reason")=="compiler-artifact" and event["target"]["name"]=="onnxruntime_mlx_ep"]
  assert len(leaf)==1 and not leaf[0]["fresh"],leaf
  library=out/(arm+".dylib")
  shutil.copy2("/tmp/nxrt-index-proof-mlx-target-20261208/release/libonnxruntime_mlx_ep.dylib",library)
  receipt["arms"][arm]={"plugin_sha256":sha(library),"fusion_source_sha256":sha(fusion),"fresh":False,"tests":{}}
  for storage,suffix in [("fixed","reuses_fixed_encoded_banks"),("mutable","matches_unfused_reference")]:
   env=os.environ.copy();env.update(NXRT_MLX_PLUGIN_PATH=str(library), ONNXRUNTIME_EP_MLX_TRACE=str(out/(arm+"-"+storage+".trace.json")), ONNX_GENAI_ORT_LIB="/tmp/nxrt-intentionally-missing-ort/libonnxruntime.dylib")
   with (out/(arm+"-"+storage+".log")).open("w") as log:
    result=subprocess.run([host,"executor::native_graph_tests::mlx_whole_packed_moe_"+suffix,"--ignored","--exact","--nocapture"],env=env,stdout=log,stderr=subprocess.STDOUT)
   receipt["arms"][arm]["tests"][storage]=result.returncode
   if result.returncode: raise RuntimeError(arm+" "+storage+" failed")
  (out/"receipt.json").write_text(json.dumps(receipt,indent=2)+"\n")
  print(arm+" qualified",flush=True)
finally:
 fusion.write_bytes(candidate)
