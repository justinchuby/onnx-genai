import json
from pathlib import Path
import tempfile
import unittest

from compare_gguf_llama import graph_check, require_packed


class PackedPlanTests(unittest.TestCase):
    def check_operators(self, operators):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "native.plan.json"
            path.write_text(json.dumps({
                "scope": "actual_compiled_native_graph_before_forward",
                "placement": "Cpu",
                "provider": "native-cpu",
                "context_ceiling": 32,
                "planned_prompt_ids": [1, 3],
                "operators": operators,
            }))
            graph = graph_check(path, 32, [1, 3])
            require_packed(graph, path)
        return graph

    def test_accepts_packed_projection_and_selected_row_gather(self):
        packed = {"com.microsoft::BlockQuantizedMatMul": 2, "::DequantizePackedGather": 1}
        report = self.check_operators({**packed, "::MatMul": 1})
        self.assertEqual(report["recognized_packed_consumer_nodes"], packed)

    def test_rejects_mixed_plan_even_when_some_consumers_stay_packed(self):
        with self.assertRaisesRegex(ValueError, "zero full DequantizePacked nodes"):
            self.check_operators({"::DequantizePacked": 2, "::PackedGroupedMatMul": 1})

    def test_rejects_vacuous_dense_only_plan(self):
        with self.assertRaisesRegex(ValueError, "at least one recognized packed consumer"):
            self.check_operators({"::MatMul": 4})

    def test_rejects_zero_packed_count(self):
        with self.assertRaisesRegex(ValueError, "expected positive node count"):
            self.check_operators({"::PackedGroupedMatMul": 0})


if __name__ == "__main__":
    unittest.main()
