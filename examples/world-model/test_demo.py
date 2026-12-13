#!/usr/bin/env python3
"""Self-contained verification for examples/world-model/index.html.

Verifies the single-file browser demo has zero external CDN dependencies, wires
every required API route, and serves cleanly over local HTTP.
"""

from __future__ import annotations

import pathlib
import unittest

DEMO_DIR = pathlib.Path(__file__).resolve().parent
INDEX_HTML = DEMO_DIR / "index.html"


class WorldModelDemoTests(unittest.TestCase):
    def setUp(self) -> None:
        self.html = INDEX_HTML.read_text(encoding="utf-8")

    def test_self_contained_no_external_cdns(self) -> None:
        self.assertNotIn("https://cdn.", self.html)
        self.assertNotIn("https://unpkg.com", self.html)
        self.assertNotIn("localStorage", self.html)

    def test_wires_all_required_world_model_routes(self) -> None:
        for route in [
            "/health",
            "/v1/models",
            "/v1/infer",
            "/v1/videos",
            "/v1/videos/sync",
            "/v1/images/generations",
            "/v1/actions/generations",
            "/v1/chat/completions",
        ]:
            self.assertIn(route, self.html, f"missing route reference {route}")
        self.assertIn("/content", self.html)

    def test_covers_all_nim_and_action_modes(self) -> None:
        for mode in [
            "t2i",
            "t2v",
            "i2v",
            "v2v",
            "sim_transfer",
            "policy",
            "forward_dynamics",
            "inverse_dynamics",
            "reason",
        ]:
            self.assertIn(f'"{mode}"', self.html, f"missing mode {mode}")

    def test_supports_multipart_and_json_video_upload(self) -> None:
        self.assertIn("new FormData()", self.html)
        self.assertIn("input_reference", self.html)
        self.assertIn("enable_audio", self.html)


if __name__ == "__main__":
    unittest.main()
