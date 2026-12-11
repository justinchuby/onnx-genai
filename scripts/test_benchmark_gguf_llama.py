from pathlib import Path
import json
import struct
import tempfile
import unittest
from unittest.mock import patch

from benchmark_gguf_llama import model_shards, parser, read_probe, run, validate


class BenchmarkTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.model = self.root / "model.gguf"
        self.model.write_bytes(b"GGUF checkpoint")
        self.native = self.root / "native"
        self.llama = self.root / "llama"
        self.native.write_bytes(b"Native executable")
        self.llama.write_bytes(b"llama.cpp executable")
        self.args = parser().parse_args([
            "--model", str(self.model), "--native-probe", str(self.native),
            "--llama-probe", str(self.llama), "--out", str(self.root / "result"),
            "--host-bytes", "1024", "--gpu-layers", "0", "--context", "8",
            "--threads", "2", "--runs", "2", "--decode-steps", "2",
            "--atol", "0.0001", "--rtol", "0", "1", "3",
        ])

    def fake_probe(self, command, log, env):
        kind = log.stem
        native = kind == "native"
        self.assertEqual(command[-2:], ["1", "3"])
        self.assertEqual(command[1:5], ["--benchmark", "1", "2", "2"])
        self.assertEqual(env["ONNX_GENAI_CPU_DECODE_THREADS"], "2")
        self.assertNotIn("--gpu-layers", command)
        if self.args.kv_storage:
            position = command.index("--kv-storage")
            self.assertEqual(command[position + 1], self.args.kv_storage)
        if native:
            header = {
                "phase": "load", "provider": "native-cpu", "placement": "Cpu",
                "prompt_ids": [1, 3], "warmups": 1, "runs": 2, "decode_steps": 2,
            }
            (log.parent / "native.plan.json").write_text(json.dumps({
                "scope": "actual_compiled_native_graph_before_forward",
                "placement": "Cpu", "provider": "native-cpu", "context_ceiling": 8,
                "planned_prompt_ids": [1, 3], "planned_teacher_forced_id": 3,
                "benchmark": [1, 2, 2],
                "gguf_kv_storage": self.args.kv_storage,
            }))
        else:
            header = {
                "scope": "llama_cpp_checkpoint_benchmark", "width": 4,
                "context_capacity": 8, "threads": 2, "gpu_layers_requested": 0,
                "prompt_ids": [1, 3], "teacher_forced_id": 3,
                "kv_storage": self.args.kv_storage,
            }
        events = [header]
        for run_index in range(3):
            for step in range(3):
                row = {
                    "phase": "decode" if step else "prefill", "run": run_index, "step": step,
                    "warmup": run_index == 0, "wall_s": 60.0 if run_index == 0 else (0.125 if native else 0.25),
                    "past": 2 + step, "input_tokens": 1 if step else 2, "vocab": 4, "greedy": 2,
                }
                if native:
                    row["peak_rss_bytes"] = 4096 + run_index
                events.append(row)
                (log.parent / f"{kind}.run{run_index}.step{step}.f32").write_bytes(
                    struct.pack("<4f", 0.0, 1.0, 3.0, 2.0)
                )
        log.write_text("".join(json.dumps(event) + "\n" for event in events))

    def test_pairs_alternate_process_order_and_exclude_warmups(self):
        with patch("benchmark_gguf_llama.execute", side_effect=self.fake_probe) as execute:
            result = run(self.args)
        self.assertEqual([call.args[1].stem for call in execute.call_args_list],
                         ["native", "llama", "llama", "native"])
        self.assertEqual(result["status"], "passed")
        self.assertEqual(result["median_tok_s"], {
            "native": {"prefill_prompt_tok_s": 16.0, "cached_decode_tok_s": 8.0},
            "llama": {"prefill_prompt_tok_s": 8.0, "cached_decode_tok_s": 4.0},
        })
        self.assertEqual(result["median_paired_native_over_llama_tok_s"],
                         {"prefill_prompt_tok_s": 2.0, "cached_decode_tok_s": 2.0})
        for pair in result["pairs"]:
            self.assertEqual(pair["processes"]["native"]["peak_rss_bytes"], 4098)
            self.assertIsNone(pair["processes"]["llama"]["peak_rss_bytes"])
            self.assertEqual([(row["run"], row["step"]) for row in pair["complete_logits"]],
                             [(1, 0), (1, 1), (1, 2)])
        manifest = json.loads((self.args.out / "inputs.json").read_text())
        self.assertEqual(manifest["teacher_forced_id"], 3)
        self.assertEqual(manifest["model_shards"], [str(self.model)])
        self.assertEqual(set(manifest["artifacts"]), {str(self.model), str(self.native.resolve()), str(self.llama.resolve())})
        with self.assertRaises(FileExistsError):
            run(self.args)

    def test_uses_same_kv_storage_and_checks_reference_report(self):
        self.args.kv_storage = "float16"
        with patch("benchmark_gguf_llama.execute", side_effect=self.fake_probe):
            self.assertEqual(run(self.args)["status"], "passed")

        self.args.out = self.root / "mismatched-storage"
        def mismatched(command, log, env):
            self.fake_probe(command, log, env)
            if log.stem == "llama":
                lines = log.read_text().splitlines()
                header = json.loads(lines[0])
                header["kv_storage"] = "float32"
                lines[0] = json.dumps(header)
                log.write_text("\n".join(lines) + "\n")

        with patch("benchmark_gguf_llama.execute", side_effect=mismatched):
            with self.assertRaisesRegex(ValueError, "KV storage disagrees"):
                run(self.args)

    def test_compares_logits_outside_the_top_token(self):
        def changed(command, log, env):
            self.fake_probe(command, log, env)
            if log.stem == "native":
                (log.parent / "native.run1.step2.f32").write_bytes(
                    struct.pack("<4f", 0.0, 1.0, 3.0, 1.5)
                )

        with patch("benchmark_gguf_llama.execute", side_effect=changed):
            result = run(self.args)
        self.assertEqual(result["status"], "failed complete F32 logits tolerance")
        row = result["pairs"][0]["complete_logits"][2]
        self.assertEqual(row["failed_values"], 1)
        self.assertEqual(row["first_failed"]["index"], 3)
        self.assertTrue(row["greedy_agrees"])

    def test_rejects_bad_cache_history(self):
        log = self.root / "native.stdout"
        self.fake_probe([str(self.native), "--benchmark", "1", "2", "2", "1", "3"],
                        log, {"ONNX_GENAI_CPU_DECODE_THREADS": "2"})
        events = [json.loads(line) for line in log.read_text().splitlines()]
        events[2]["past"] = 2
        log.write_text("".join(json.dumps(event) + "\n" for event in events))
        with self.assertRaisesRegex(ValueError, "cache position.*run 0 step 1"):
            read_probe(log, "native", self.args)

    def test_preserves_symlink_names_when_discovering_shards(self):
        first = self.root / "checkpoint-00001-of-00002.gguf"
        second = self.root / "checkpoint-00002-of-00002.gguf"
        blob = self.root / "cache-blob"
        blob.write_bytes(b"GGUF second content")
        first.symlink_to(self.model)
        second.symlink_to(blob)
        self.assertEqual(model_shards(first), [first, second])
        with self.assertRaisesRegex(ValueError, "first shard"):
            model_shards(second)
        second.unlink()
        with self.assertRaises(FileNotFoundError):
            model_shards(first)

    def test_even_pairs_and_explicit_gpu_layer_config(self):
        self.args.pairs = 3
        with self.assertRaisesRegex(ValueError, "positive and even"):
            validate(self.args)
        with patch("sys.stderr"):
            with self.assertRaises(SystemExit):
                parser().parse_args([
                    "--model", str(self.model), "--native-probe", str(self.native),
                    "--llama-probe", str(self.llama), "--out", str(self.args.out),
                    "--host-bytes", "1024", "--atol", "0.1", "--rtol", "0.1", "1",
                ])


if __name__ == "__main__":
    unittest.main()
