# Omnimodal World Model Studio

[`index.html`](index.html) is a self-contained browser UI (no framework, build
step, CDN, or stored credentials) for driving `onnx-genai-server` across every
world-model and multimodal API route:

| Tab | Route(s) | Ecosystem | Modalities |
|---|---|---|---|
| **Unified NIM** | `POST /v1/infer` | NVIDIA NIM | T2I, T2V, I2V, V2V / Sim-Transfer, Action Policy / Forward & Inverse Dynamics, Reason |
| **Video + Audio** | `POST /v1/videos`, `GET /v1/videos/{id}`, `GET /v1/videos/{id}/content`, `POST /v1/videos/sync` | OpenAI / SGLang / vLLM-Omni | Async job queue & direct sync MP4 stream (with muxed 48 kHz stereo audio), JSON & `multipart/form-data` |
| **Images** | `POST /v1/images/generations` | OpenAI / SGLang / vLLM-Omni | Synchronous Text-to-Image (`png` / `jpeg`, `b64_json`) |
| **Action Policy** | `POST /v1/actions/generations` | vLLM-Omni / Robotics | Synchronous action chunk prediction (`policy`, `forward_dynamics`, `inverse_dynamics`) with trajectory plot |
| **Reasoner Chat** | `POST /v1/chat/completions` | OpenAI | Multimodal text + image understanding |

## Launch

1. Start `onnx-genai-server` pointing at an exported omnimodal package (for
   example an exported `nvidia/Cosmos3-Nano` package from `onnxruntime/mobius`):

   ```bash
   cargo run --release -p onnx-genai-server -- \
     /path/to/cosmos3-nano-onnx --backend native --device cpu \
     --addr 127.0.0.1:8080 --model-id cosmos3-nano
   ```

   On Apple Silicon with the ML Drift Metal plugin, pass `--device ml_drift:metal`
   (or `--device cuda` on NVIDIA GPUs).

2. Serve this directory locally:

   ```bash
   python3 -m http.server 8766 --bind 127.0.0.1 --directory examples/world-model
   ```

3. Open **http://127.0.0.1:8766**, click **Check server** (or edit the Server
   URL), select the loaded model, and exercise any modality tab.

## Validation

Run the self-contained Python verification script:

```bash
python3 examples/world-model/test_demo.py
```
