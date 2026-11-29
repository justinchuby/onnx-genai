#!/usr/bin/env python3
"""Keep optional-reference diagnostics honest without weakening fallback guards."""

import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import check_feature_gate_coverage as check


def source(fallback):
    return '''fn execute(&self) -> Result<()> {
    #[cfg(feature = "mlas")]
    {
        if reference(input, output)? {
            return Ok(());
        }
    }
''' + fallback + '''
    Ok(())
}
'''


class FeatureGateCoverageTests(unittest.TestCase):
    def run_check(self, fallback, exemption=False):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            kernel = root / "example.rs"
            kernel.write_text(source(fallback))
            exemptions = root / "exemptions.toml"
            if exemption:
                exemptions.write_text(
                    '[[exemption]]\n'
                    f'file = {json.dumps(str(kernel))}\n'
                    'line = 2\n'
                    'feature = "mlas"\n'
                    'reason = "Measured fallback cost is negligible for this fixture."\n'
                )
            output = io.StringIO()
            with patch.object(check, "KERNEL_DIR", root), \
                    patch.object(check, "EXEMPTION_FILE", exemptions), \
                    contextlib.redirect_stdout(output):
                result = check.main()
            violations = check.check_file(kernel)
            return result, output.getvalue(), violations

    def test_unmonitored_fallback_is_rejected_as_disabled_reference(self):
        result, output, violations = self.run_check("    scalar(input, output);")
        self.assertEqual(result, 1)
        self.assertEqual([(v["feature"], v["line"]) for v in violations], [("mlas", 2)])
        self.assertIn("optional 'mlas' reference feature is not enabled", output)
        self.assertIn("including shipped builds", output)
        self.assertNotIn("x86_64-linux-gnu only", output)
        self.assertNotIn("unreachable on macOS", output)

    def test_native_fast_path_and_monitored_fallback_still_pass(self):
        for fallback in [
            "    if native(input, output)? {\n        return Ok(());\n    }",
            "    FALLBACK_TEST_HITS.fetch_add(1, Ordering::Relaxed);\n    scalar(input, output);",
        ]:
            with self.subTest(fallback=fallback):
                result, output, violations = self.run_check(fallback)
                self.assertEqual(result, 0, output)
                self.assertEqual(violations, [])

    def test_justified_exemption_still_requires_a_detected_gate(self):
        result, output, violations = self.run_check("    scalar(input, output);", exemption=True)
        self.assertEqual(result, 0, output)
        self.assertEqual(len(violations), 1)
        self.assertIn("1 deliberate exemption(s)", output)

    def test_stale_exemption_is_still_rejected(self):
        result, output, violations = self.run_check(
            "    FALLBACK_TEST_HITS.fetch_add(1, Ordering::Relaxed);", exemption=True,
        )
        self.assertEqual(result, 1, output)
        self.assertEqual(violations, [])
        self.assertIn("stale exemption", output.lower())


if __name__ == "__main__":
    unittest.main()
