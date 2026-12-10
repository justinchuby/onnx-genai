"""Focused browser acceptance; see README.md for optional Playwright setup."""

import base64
import functools
import http.server
import os
from pathlib import Path
import threading
import unittest

from playwright.sync_api import sync_playwright


MOCK_SOCKET = """
window.sent = [];
window.plays = [];
const startAudio = AudioBufferSourceNode.prototype.start;
AudioBufferSourceNode.prototype.start = function(...args) {
  window.plays.push({rate: this.buffer.sampleRate,
    samples: Array.from(this.buffer.getChannelData(0))});
  return startAudio.apply(this, args);
};
window.WebSocket = class {
  static OPEN = 1;
  readyState = 1;
  constructor() {
    window.testSocket = this;
    setTimeout(() => this.emit({type: "session.created"}), 0);
  }
  emit(event) { this.onmessage?.({data: JSON.stringify(event)}); }
  close() { this.readyState = 3; }
  send(text) {
    const event = JSON.parse(text);
    sent.push(event);
    if (event.type === "session.update") {
      setTimeout(() => this.emit({type: "session.updated", session: {audio: {
        input: {format: {type: "audio/pcm", rate: 16000}},
        output: {format: {type: "audio/pcm", rate: 32000}}
      }}}), 0);
    }
  }
};
"""


class QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *_):
        pass


class RealtimeDemo(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        handler = functools.partial(QuietHandler, directory=str(Path(__file__).parent))
        cls.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.playwright = sync_playwright().start()
        options = {
            "headless": True,
            "args": [
                "--use-fake-device-for-media-stream",
                "--use-fake-ui-for-media-stream",
                "--autoplay-policy=no-user-gesture-required",
            ],
        }
        if os.environ.get("REALTIME_DEMO_BROWSER"):
            options["executable_path"] = os.environ["REALTIME_DEMO_BROWSER"]
        cls.browser = cls.playwright.chromium.launch(**options)

    @classmethod
    def tearDownClass(cls):
        cls.browser.close()
        cls.playwright.stop()
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join()

    def setUp(self):
        self.context = self.browser.new_context(permissions=["microphone"])
        self.page = self.context.new_page()
        self.errors = []
        self.page.on("pageerror", lambda error: self.errors.append(str(error)))
        self.page.add_init_script(MOCK_SOCKET)
        self.page.goto(f"http://localhost:{self.server.server_port}/")

    def tearDown(self):
        self.context.close()
        self.assertEqual(self.errors, [])

    def connect(self):
        self.page.locator("#connect").click()
        self.page.wait_for_function("document.querySelector('#status').textContent === 'Connected. Ready.'")

    def emit(self, event):
        self.page.evaluate("event => testSocket.emit(event)", event)

    def begin(self, response_id="r1"):
        self.page.locator("#message").fill("What is two plus two?")
        self.page.locator("#send").click()
        self.emit({"type": "conversation.item.done", "item": {"role": "user"}})
        self.emit({"type": "response.created", "response": {"id": response_id}})

    def test_pcm_boundaries_clipping_and_resampling(self):
        result = self.page.evaluate("""async () => {
          const bytes = encodePcm16(new Float32Array([-2, -.5, 0, .5, 2]));
          const collector = new ResponseAudio();
          collector.begin("r");
          collector.append("stale", new Uint8Array([99]), 24000);
          collector.append("r", bytes.subarray(0, 3), 24000);
          collector.append("r", bytes.subarray(3), 24000);
          const joined = collector.finish("r", "completed");
          const samples = Float32Array.from({length: 4800}, (_, i) => Math.sin(i / 10) / 2);
          const converted = await resample(joinChunks([samples.subarray(0, 117), samples.subarray(117)], Float32Array), 48000, 16000);
          return {bytes: Array.from(joined), roundtrip: Array.from(decodePcm16(joined)),
            resampled: converted.length, finite: converted.every(Number.isFinite)};
        }""")
        self.assertEqual(result["bytes"], [0, 128, 0, 192, 0, 0, 0, 64, 255, 127])
        self.assertEqual(result["roundtrip"][:4], [-1, -0.5, 0, 0.5])
        self.assertEqual(result["resampled"], 1600)
        self.assertTrue(result["finite"])

    def test_text_buffered_playback_at_negotiated_rate_and_replay(self):
        self.connect()
        self.begin()
        self.emit({"type": "response.output_text.delta", "response_id": "r1", "delta": "<b>Four.</b>"})
        self.emit({"type": "response.output_audio.delta", "response_id": "r1", "delta": "AIAA"})
        self.emit({"type": "response.output_audio.delta", "response_id": "r1", "delta": "QA=="})
        self.assertEqual(self.page.locator("#answer").inner_text(), "<b>Four.</b>")
        self.assertEqual(self.page.locator("#answer b").count(), 0)
        self.assertEqual(self.page.evaluate("plays.length"), 0)
        self.emit({"type": "response.done", "response": {"id": "r1", "status": "completed"}})
        self.page.wait_for_function("plays.length === 1")
        self.assertEqual(self.page.evaluate("plays[0]"), {"rate": 32000, "samples": [-1, 0.5]})
        self.page.locator("#replay").click()
        self.page.wait_for_function("plays.length === 2")
        events = self.page.evaluate("sent")
        self.assertEqual(events[0]["session"]["audio"]["input"]["format"]["rate"], 16000)
        self.assertEqual(events[-1]["response"]["output_modalities"], ["text", "audio"])

    def test_cancel_drops_late_pcm_and_next_response_survives(self):
        self.connect()
        self.begin()
        delta = {"type": "response.output_audio.delta", "response_id": "r1", "delta": "AIAAQA=="}
        self.emit(delta)
        self.page.locator("#cancel").click()
        self.emit(delta)
        self.emit({"type": "response.done", "response": {"id": "r1", "status": "completed"}})
        self.assertEqual(self.page.evaluate("plays.length"), 0)
        self.assertTrue(self.page.locator("#replay").is_disabled())
        self.assertEqual(self.page.evaluate("sent.at(-1).type"), "response.cancel")
        self.begin("r2")
        self.emit(delta)
        self.emit({"type": "response.done", "response": {"id": "r1", "status": "completed"}})
        self.emit({"type": "response.output_text.delta", "response_id": "r2", "delta": "Next."})
        self.emit({"type": "response.done", "response": {"id": "r2", "status": "completed"}})
        self.assertEqual(self.page.locator("#answer").inner_text(), "Next.")
        self.assertTrue(self.page.locator("#send").is_enabled())

    def test_incomplete_response_discards_audio_and_stop_retains_completed_clip(self):
        self.connect()
        self.begin()
        delta = {"type": "response.output_audio.delta", "response_id": "r1",
                 "delta": base64.b64encode(b"\x00\x40" * 32000).decode()}
        self.emit(delta)
        self.emit({"type": "response.done", "response": {"id": "r1", "status": "incomplete"}})
        self.assertEqual(self.page.evaluate("plays.length"), 0)
        self.assertTrue(self.page.locator("#replay").is_disabled())
        self.begin("r2")
        self.emit({**delta, "response_id": "r2"})
        self.emit({"type": "response.done", "response": {"id": "r2", "status": "completed"}})
        self.page.wait_for_function("playback !== null")
        self.page.locator("#stopPlayback").click()
        self.assertTrue(self.page.evaluate("playback === null && playable !== null"))
        self.page.locator("#replay").click()
        self.page.wait_for_function("plays.length === 2")
        self.page.evaluate("window.oldAudioContext = playbackContext")
        self.page.locator("#disconnect").click()
        self.page.wait_for_function("oldAudioContext.state === 'closed'")
        self.assertTrue(self.page.evaluate("playable === null && playback === null"))

    def test_microphone_stop_commit_and_disconnect_release_tracks(self):
        self.connect()
        self.page.locator("#record").click()
        self.page.wait_for_function("capture?.samples > 24000")
        self.assertTrue(self.page.locator("#record").is_disabled())
        self.assertTrue(self.page.locator("#send").is_disabled())
        self.assertEqual(self.page.evaluate("sent.filter(e => e.type.includes('append')).length"), 0)
        self.page.evaluate("window.track = capture.stream.getTracks()[0]")
        self.page.locator("#stop").click()
        self.page.wait_for_function("recorded?.length > 0")
        samples = self.page.evaluate("recorded.length / 2")
        self.assertEqual(self.page.evaluate("track.readyState"), "ended")
        self.page.locator("#commit").click()
        events = self.page.evaluate("sent")
        chunks = [event for event in events if event["type"] == "input_audio_buffer.append"]
        self.assertEqual(sum(len(base64.b64decode(event["audio"])) for event in chunks), samples * 2)
        self.assertEqual(events[-1]["type"], "input_audio_buffer.commit")
        self.emit({"type": "input_audio_buffer.committed"})
        self.emit({"type": "response.created", "response": {"id": "r1"}})
        self.emit({"type": "response.done", "response": {"id": "r1", "status": "completed"}})
        self.page.locator("#record").click()
        self.page.wait_for_function("capture?.samples > 1000")
        self.page.evaluate("window.track2 = capture.stream.getTracks()[0]")
        self.page.locator("#disconnect").click()
        self.assertEqual(self.page.evaluate("track2.readyState"), "ended")
        self.assertEqual(self.page.evaluate("testSocket.readyState"), 3)

    def test_protocol_error_is_visible_and_releases_connection(self):
        self.connect()
        self.emit({"type": "error", "error": {"message": "Unsupported model setting"}})
        self.page.wait_for_function("document.querySelector('#error').textContent.includes('Unsupported model setting')")
        self.assertTrue(self.page.locator("#send").is_disabled())
        self.assertEqual(self.page.evaluate("testSocket.readyState"), 3)

    def test_disconnect_while_permission_is_pending_cannot_break_reconnect(self):
        self.connect()
        self.page.evaluate("""() => {
          navigator.mediaDevices.getUserMedia = () => new Promise((resolve, reject) => {
            window.denyOldPermission = reject;
          });
        }""")
        self.page.locator("#record").click()
        self.page.wait_for_function("typeof denyOldPermission === 'function'")
        self.page.locator("#disconnect").click()
        self.connect()
        self.page.evaluate("denyOldPermission(new DOMException('Denied old request', 'NotAllowedError'))")
        self.page.wait_for_timeout(100)
        self.assertEqual(self.page.locator("#error").inner_text(), "")
        self.assertTrue(self.page.locator("#send").is_enabled())
        self.assertEqual(self.page.evaluate("testSocket.readyState"), 1)


if __name__ == "__main__":
    unittest.main()
