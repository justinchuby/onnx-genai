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
window.socketCount = 0;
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
    socketCount++;
    window.testSocket = this;
    setTimeout(() => this.emit({type: "session.created"}), window.handshakeDelay || 0);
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
        self.assertEqual(self.page.locator("#connection").inner_text(), "Connected")
        self.assertEqual(self.page.locator("#phase").inner_text(), "Generating / buffering")
        self.assertFalse(self.page.locator("#progress").get_attribute("value"))
        self.assertIn("12 text characters", self.page.locator("#buffer").inner_text())
        self.assertIn("final length unknown", self.page.locator("#progressLabel").inner_text())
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
        self.assertIn("0.00 s audio buffered", self.page.locator("#buffer").inner_text())
        self.assertEqual(self.page.locator("#phase").inner_text(), "Cancelled / incomplete")
        self.assertTrue(self.page.locator("#replay").is_disabled())
        self.assertEqual(self.page.evaluate("sent.at(-1).type"), "response.cancel")
        self.begin("r2")
        self.emit(delta)
        self.emit({"type": "response.done", "response": {"id": "r1", "status": "completed"}})
        self.emit({"type": "response.output_text.delta", "response_id": "r2", "delta": "Next."})
        self.emit({"type": "response.done", "response": {"id": "r2", "status": "completed"}})
        self.assertEqual(self.page.locator("#answer").inner_text(), "Next.")
        self.assertTrue(self.page.locator("#send").is_enabled())

    def test_limit_feedback_keeps_valid_audio_and_distinguishes_exact_boundary_eos(self):
        self.connect()
        self.assertEqual(self.page.locator("#budget").input_value(), "1024")
        for index, (reason, state, expected) in enumerate([
            ("max_output_tokens", "completed", "reply truncated"),
            ("max_output_tokens", "incomplete", "reply truncated"),
            ("output_limit_reached", "completed", "did not distinguish"),
            (None, "completed", "did not distinguish"),
            ("model", "completed", "completed"),
        ]):
            with self.subTest(reason=reason, status=state):
                response_id = f"limit{index}"
                self.begin(response_id)
                self.emit({"type": "response.output_audio.delta", "response_id": response_id,
                           "delta": "AIAAQA=="})
                self.emit({"type": "response.done", "response": {
                    "id": response_id, "status": state, "stop_reason": reason,
                    "usage": {"output_tokens": 1024}}})
                self.page.wait_for_function(f"plays.length === {index + 1}")
                label = self.page.locator(".turnState").last.inner_text()
                self.assertIn(expected, label)
                if reason == "model":
                    self.assertNotIn("truncated", label)
                self.assertTrue(self.page.locator(".turnReplay").last.is_enabled())
                self.assertEqual(self.page.evaluate("socketCount"), 1)

    def test_observable_latency_separates_input_ack_from_response_processing(self):
        self.connect()
        self.page.locator("#mode").select_option("text")
        self.page.evaluate("window.tick = 100; performance.now = () => window.tick")
        self.page.locator("#message").fill("Explain a large language model.")
        self.page.locator("#send").click()
        self.page.evaluate("tick = 200")
        self.emit({"type": "conversation.item.done", "item": {"role": "user"}})
        self.emit({"type": "response.created", "response": {"id": "timed"}})
        self.page.evaluate("tick = 400")
        self.emit({"type": "response.output_text.delta", "response_id": "timed", "delta": "A"})
        self.assertIn("first text 0.30 s", self.page.locator("#metrics").inner_text())
        self.assertIn("first complete word none yet", self.page.locator("#metrics").inner_text())
        self.page.evaluate("tick = 500")
        self.emit({"type": "response.output_text.delta", "response_id": "timed", "delta": " language"})
        self.page.evaluate("tick = 800")
        self.emit({"type": "response.done", "response": {
            "id": "timed", "status": "completed", "stop_reason": "model"}})
        metrics = self.page.locator("#metrics").inner_text()
        self.assertIn("first complete word 0.40 s", metrics)
        self.assertIn("Input acknowledgement 0.10 s", metrics)
        self.assertIn("response processing 0.60 s", metrics)
        self.assertIn("total 0.70 s", metrics)
        self.assertIn("Prefill is not separately timed", metrics)

    def test_word_timing_requires_a_lexical_boundary_not_done_or_opening_punctuation(self):
        self.connect()
        self.page.evaluate("window.tick = 100; performance.now = () => tick")
        self.begin("word")
        self.page.evaluate("tick = 200")
        self.emit({"type": "response.output_text.delta", "response_id": "word", "delta": "   "})
        self.assertIn("first text none yet", self.page.locator("#metrics").inner_text())
        self.emit({"type": "response.output_text.delta", "response_id": "word", "delta": "( "})
        self.assertIn("first complete word none yet", self.page.locator("#metrics").inner_text())
        self.page.evaluate("tick = 400")
        self.emit({"type": "response.output_text.delta", "response_id": "word", "delta": "Four."})
        self.assertIn("first complete word 0.30 s", self.page.locator("#metrics").inner_text())
        self.page.evaluate("tick = 900")
        self.emit({"type": "response.done", "response": {
            "id": "word", "status": "completed", "stop_reason": "model"}})
        self.assertIn("first complete word 0.30 s", self.page.locator("#metrics").inner_text())
        self.begin("undelimited")
        self.emit({"type": "response.output_text.delta", "response_id": "undelimited", "delta": "Four"})
        self.page.evaluate("tick = 1200")
        self.emit({"type": "response.done", "response": {
            "id": "undelimited", "status": "completed", "stop_reason": "model"}})
        self.assertIn("first complete word none yet", self.page.locator("#metrics").inner_text())

    def test_incomplete_response_discards_audio_and_stop_retains_completed_clip(self):
        self.connect()
        self.begin()
        delta = {"type": "response.output_audio.delta", "response_id": "r1",
                 "delta": base64.b64encode(b"\x00\x40" * 32000).decode()}
        self.emit(delta)
        self.assertIn("1.00 s audio buffered", self.page.locator("#buffer").inner_text())
        self.emit({"type": "response.done", "response": {"id": "r1", "status": "incomplete"}})
        self.assertEqual(self.page.evaluate("plays.length"), 0)
        self.assertTrue(self.page.locator("#replay").is_disabled())
        self.begin("r2")
        self.emit({**delta, "response_id": "r2"})
        self.emit({"type": "response.done", "response": {"id": "r2", "status": "completed"}})
        self.page.wait_for_function("playback !== null")
        self.page.wait_for_function("document.querySelector('#progress').value > 0.1")
        self.assertEqual(self.page.locator("#phase").inner_text(), "Playing")
        self.assertEqual(self.page.locator("#progress").get_attribute("max"), "1")
        self.assertIn("/ 1.00 s", self.page.locator("#progressLabel").inner_text())
        self.page.locator("#stopPlayback").click()
        self.assertEqual(self.page.locator("#phase").inner_text(), "Ready")
        self.assertTrue(self.page.evaluate("playback === null && playable !== null"))
        self.page.locator("#replay").click()
        self.page.wait_for_function("plays.length === 2")
        self.page.evaluate("window.oldAudioContext = playbackContext")
        self.page.locator("#disconnect").click()
        self.page.wait_for_function("oldAudioContext.state === 'closed'")
        self.assertTrue(self.page.evaluate("playable === null && playback === null"))
        self.assertEqual(self.page.locator("#connection").inner_text(), "Disconnected")
        self.assertEqual(self.page.locator("#phase").inner_text(), "Idle")
        self.assertIn("0.00 s audio buffered; 0 text characters", self.page.locator("#buffer").inner_text())
        self.assertTrue(self.page.evaluate("playbackTimer === null"))

    def test_microphone_stop_commit_and_disconnect_release_tracks(self):
        self.connect()
        self.page.locator("#record").click()
        self.page.wait_for_function("capture?.samples > 24000")
        self.assertTrue(self.page.locator("#record").is_enabled())
        self.assertEqual(self.page.locator("#record").get_attribute("aria-pressed"), "true")
        self.assertEqual(self.page.locator("#record").inner_text(), "Stop recording")
        self.assertTrue(self.page.locator("#send").is_disabled())
        self.assertEqual(self.page.evaluate("sent.filter(e => e.type.includes('append')).length"), 0)
        self.page.evaluate("window.track = capture.stream.getTracks()[0]")
        self.page.locator("#record").click()
        self.page.wait_for_function("recorded?.length > 0")
        self.assertEqual(self.page.locator("#record").get_attribute("aria-pressed"), "false")
        samples = self.page.evaluate("recorded.length / 2")
        self.assertEqual(self.page.evaluate("track.readyState"), "ended")
        self.page.locator("#commit").click()
        self.assertIn("Recorded audio:", self.page.locator('.turn[data-role="user"]').inner_text())
        self.assertIn("no transcription", self.page.locator('.turn[data-role="user"]').inner_text())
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

    def test_persistent_connection_indicator_shows_connecting_and_network_error(self):
        self.page.evaluate("window.handshakeDelay = 500")
        self.page.locator("#connect").click()
        self.page.wait_for_function("document.querySelector('#connection').textContent === 'Connecting'")
        self.page.wait_for_function("document.querySelector('#connection').textContent === 'Connected'")
        self.page.evaluate("testSocket.onerror()")
        self.assertEqual(self.page.locator("#connection").inner_text(), "Error")
        self.assertEqual(self.page.locator("#phase").inner_text(), "Error")
        self.assertIn("WebSocket connection failed", self.page.locator("#error").inner_text())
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

    def test_multiturn_retains_history_and_per_turn_audio_on_one_socket(self):
        self.connect()
        self.begin("first")
        self.emit({"type": "response.output_text.delta", "response_id": "first", "delta": "First answer."})
        self.emit({"type": "response.output_audio.delta", "response_id": "first", "delta": "AIAAQA=="})
        self.emit({"type": "response.done", "response": {"id": "first", "status": "completed"}})
        self.page.wait_for_function("!pending && !response")
        self.begin("second")
        self.emit({"type": "response.output_text.delta", "response_id": "first", "delta": "STALE"})
        self.emit({"type": "response.output_text.delta", "response_id": "second", "delta": "Second answer."})
        self.emit({"type": "response.done", "response": {"id": "second", "status": "completed"}})
        self.assertEqual(self.page.evaluate("socketCount"), 1)
        self.assertEqual(self.page.locator('.turn[data-role="user"]').count(), 2)
        self.assertEqual(self.page.locator('.turn[data-role="assistant"] .turnText').all_inner_texts(),
                         ["First answer.", "Second answer."])
        self.page.locator(".turnReplay").first.click()
        self.page.wait_for_function("plays.length === 2")
        self.assertEqual(self.page.evaluate("plays[1].samples"), [-1, 0.5])
        self.page.locator("#reset").click()
        self.assertEqual(self.page.locator(".turn").count(), 0)
        self.assertEqual(self.page.evaluate("testSocket.readyState"), 3)

    def test_local_form_mic_and_playback_errors_preserve_conversation(self):
        self.connect()
        self.begin()
        self.emit({"type": "response.output_text.delta", "response_id": "r1", "delta": "Keep me."})
        self.emit({"type": "response.output_audio.delta", "response_id": "r1", "delta": "AIAAQA=="})
        self.emit({"type": "response.done", "response": {"id": "r1", "status": "completed"}})
        self.page.wait_for_function("playback === null && playable !== null")
        self.page.locator("#message").fill("")
        self.page.locator("#send").click()
        self.page.wait_for_function("document.querySelector('#error').textContent.includes('Enter a text')")
        self.page.locator("#message").fill("Next")
        self.page.locator("#budget").fill("0")
        self.page.locator("#send").click()
        self.page.wait_for_function("document.querySelector('#error').textContent.includes('Output slots')")
        self.page.locator("#budget").fill("64")
        self.page.evaluate("""() => {
          navigator.mediaDevices.getUserMedia = async () => { throw new DOMException("Denied", "NotAllowedError"); };
        }""")
        self.page.locator("#record").click()
        self.page.wait_for_function("document.querySelector('#error').textContent.includes('Allow microphone')")
        self.page.evaluate("() => { playbackContext.resume = async () => { throw new Error('Autoplay blocked'); }; }")
        self.page.locator(".turnReplay").click()
        self.page.wait_for_function("document.querySelector('#error').textContent.includes('Autoplay blocked')")
        self.assertTrue(self.page.evaluate("ready && playable !== null && turns[0].clip !== null && !recordingBusy"))
        self.assertEqual(self.page.evaluate("socketCount"), 1)
        self.assertEqual(self.page.locator("#answer").inner_text(), "Keep me.")
        self.page.evaluate("delete playbackContext.resume")
        self.page.locator(".turnReplay").click()
        self.page.wait_for_function("plays.length === 2")

    def test_empty_recording_is_recoverable(self):
        self.connect()
        self.page.locator("#record").click()
        self.page.wait_for_function("capture !== null && !recordingBusy")
        self.page.evaluate("""() => {
          capture.node.port.onmessage = null; capture.chunks = [];
          document.querySelector('#stop').click();
        }""")
        self.page.wait_for_function("document.querySelector('#error').textContent.includes('Recording is empty')")
        self.assertTrue(self.page.evaluate("ready && !recordingBusy && capture === null"))
        self.assertTrue(self.page.locator("#record").is_enabled())
        self.assertEqual(self.page.evaluate("testSocket.readyState"), 1)

    def test_connection_reservation_survives_double_start_and_pending_resume_reset(self):
        self.page.evaluate("""() => {
          window.resumeCalls = 0;
          AudioContext.prototype.resume = function() {
            resumeCalls++;
            return new Promise(resolve => { window.resumeConnection = resolve; });
          };
          window.connectionAttempts = [connect(), connect()];
        }""")
        self.assertEqual(self.page.evaluate("resumeCalls"), 1)
        self.assertTrue(self.page.locator("#connect").is_disabled())
        self.page.locator("#disconnect").click()
        self.page.evaluate("resumeConnection(); Promise.all(connectionAttempts)")
        self.assertEqual(self.page.evaluate("socketCount"), 0)
        self.assertTrue(self.page.evaluate("playbackContext === null && !connecting"))
        self.assertEqual(self.page.locator("#connection").inner_text(), "Disconnected")

    def test_response_options_are_snapshotted_before_input_ack(self):
        self.connect()
        self.page.locator("#message").fill("Question")
        self.page.locator("#send").click()
        self.assertTrue(self.page.locator("#mode").is_disabled())
        self.assertTrue(self.page.locator("#budget").is_disabled())
        self.page.evaluate("document.querySelector('#mode').value = 'audio'; document.querySelector('#budget').value = '0'")
        self.emit({"type": "conversation.item.done", "item": {"role": "user"}})
        self.assertEqual(self.page.evaluate("sent.at(-1).response"),
                         {"output_modalities": ["text", "audio"], "max_output_tokens": 1024})
        self.assertEqual(self.page.evaluate("testSocket.readyState"), 1)

    def test_history_audio_eviction_preserves_recent_replay_and_turn_limit_is_recoverable(self):
        self.connect()
        self.begin("first")
        self.emit({"type": "response.done", "response": {"id": "first", "status": "completed"}})
        self.page.evaluate("""() => {
          turns[0].clip = {samples: new Float32Array(MAX_HISTORY_AUDIO_BYTES / 4), rate: outputRate};
          addUserTurn("Next"); addAssistantTurn();
          retainClip({samples: new Float32Array([0.5]), rate: outputRate}); controls();
        }""")
        self.assertIn("Audio released", self.page.locator(".turnReplay").first.inner_text())
        self.assertTrue(self.page.locator(".turnReplay").first.is_disabled())
        self.page.locator(".turnReplay").last.click()
        self.page.wait_for_function("plays.length === 1")
        self.assertEqual(self.page.evaluate("plays[0].samples"), [0.5])
        self.page.evaluate("while (turns.length < MAX_TURNS) { addUserTurn('Previous'); addAssistantTurn(); }")
        self.page.locator("#message").fill("Beyond history limit")
        self.page.locator("#send").click()
        self.page.wait_for_function("document.querySelector('#error').textContent.includes('New conversation')")
        self.assertEqual(self.page.evaluate("testSocket.readyState"), 1)
        self.assertEqual(self.page.evaluate("turns.length"), 20)

    def test_compact_composer_enter_shift_enter_ime_and_spaces(self):
        self.page.set_viewport_size({"width": 390, "height": 844})
        self.connect()
        self.assertTrue(self.page.evaluate("document.documentElement.scrollWidth <= innerWidth"))
        self.page.locator("#message").fill("Hello")
        self.page.locator("#message").press("Space")
        self.assertEqual(self.page.locator("#message").input_value(), "Hello ")
        self.page.locator("#message").press("Shift+Enter")
        self.page.locator("#message").type("again")
        self.page.locator("#message").dispatch_event("keydown", {"key": "Enter", "isComposing": True})
        self.assertEqual(self.page.evaluate("sent.filter(e => e.type === 'conversation.item.create').length"), 0)
        self.assertTrue(self.page.evaluate("capture === null"))
        self.page.locator("#message").press("Enter")
        self.page.wait_for_function("sent.some(e => e.type === 'conversation.item.create')")
        self.page.locator("#message").dispatch_event("keydown", {"key": "Enter", "repeat": True})
        items = self.page.evaluate("sent.filter(e => e.type === 'conversation.item.create')")
        self.assertEqual(len(items), 1)
        self.assertEqual(items[0]["item"]["content"][0]["text"], "Hello \nagain")

    def test_transcript_toggle_preserves_turns_and_does_not_change_session(self):
        self.connect()
        self.begin("first")
        self.emit({"type": "response.output_text.delta", "response_id": "first", "delta": "Still here."})
        self.emit({"type": "response.done", "response": {"id": "first", "status": "completed"}})
        self.page.locator("#toggleTranscript").click()
        self.assertTrue(self.page.locator("#conversation").is_hidden())
        self.assertEqual(self.page.locator("#toggleTranscript").get_attribute("aria-expanded"), "false")
        self.begin("second")
        self.emit({"type": "response.output_text.delta", "response_id": "second", "delta": "Another turn."})
        self.emit({"type": "response.done", "response": {"id": "second", "status": "completed"}})
        self.page.locator("#toggleTranscript").click()
        self.assertTrue(self.page.locator("#conversation").is_visible())
        self.assertEqual(self.page.locator('.turn[data-role="assistant"] .turnText').all_inner_texts(),
                         ["Still here.", "Another turn."])
        self.assertEqual(self.page.evaluate("socketCount"), 1)


if __name__ == "__main__":
    unittest.main()
