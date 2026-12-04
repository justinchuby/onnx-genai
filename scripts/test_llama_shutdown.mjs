#!/usr/bin/env node
// Actual Native generation + queued HTTP + replay readers across SIGINT/SIGTERM.
// node scripts/test_llama_shutdown.mjs BINARY RECEIPT
import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import { once } from "node:events";
import { readFile, writeFile, rm } from "node:fs/promises";
import { resolve } from "node:path";
import { createHash } from "node:crypto";
import { setTimeout as delay } from "node:timers/promises";
import {
  longContextFixture,
  unusedPort,
  waitForServer,
} from "./test_llama_chat.mjs";
const [binary, receiptPath] = process.argv.slice(2);
assert(binary && receiptPath, "Expected BINARY RECEIPT");
const hash = (bytes) => createHash("sha256").update(bytes).digest("hex");
const env = {
  RUST_LOG: "info", // The completion witness must be visible regardless of the caller environment.
  NXRT_ORT_LIB_DIR: "/nxrt-deliberately-missing-ort",
  ONNX_GENAI_ORT_LIB: "/nxrt-deliberately-missing-ort/libonnxruntime.dylib",
};
const proof = {
  status: "running",
  binary: { path: resolve(binary), sha256: hash(await readFile(binary)) },
  nativeEnvironment: env,
  cases: [],
};
async function bounded(promise, ms, message) {
  let timer;
  try {
    return await Promise.race([
      promise,
      new Promise((_, reject) => {
        timer = setTimeout(() => reject(Error(message)), ms);
      }),
    ]);
  } finally {
    clearTimeout(timer);
  }
}
async function collect(reader) {
  let wire = "";
  for (;;) {
    const chunk = await reader.read();
    if (chunk.done) return wire;
    wire += Buffer.from(chunk.value).toString();
  }
}
async function metrics(origin) {
  const response = await fetch(origin + "/metrics", {
    signal: AbortSignal.timeout(3000),
  });
  assert(response.ok);
  const wire = await response.text();
  const one = (name) => {
    const value = wire.match(new RegExp(`^llamacpp:${name} ([0-9]+)$`, "m"));
    assert(value, `missing ${name}`);
    return Number(value[1]);
  };
  return {
    selected: one("tokens_predicted_total"),
    processing: one("requests_processing"),
    queued: one("requests_deferred"),
  };
}
try {
  for (const signal of ["SIGINT", "SIGTERM"]) {
    const fixture = await longContextFixture();
    let child,
      diagnostics = "";
    try {
      const port = await unusedPort();
      const origin = `http://127.0.0.1:${port}`;
      child = spawn(
        resolve(binary),
        [
          "serve",
          fixture.directory,
          "--backend",
          "native",
          "--parallel",
          "1",
          "--metrics",
          "--addr",
          `127.0.0.1:${port}`,
          "--max-output-tokens",
          String(fixture.outputTokens),
          "--max-queue-depth",
          "2",
          "--replay-buffer-bytes",
          String(32 * 1024 * 1024),
        ],
        { stdio: ["ignore", "pipe", "pipe"], env: { ...process.env, ...env } },
      );
      for (const stream of [child.stdout, child.stderr])
        stream.on(
          "data",
          (bytes) => (diagnostics = (diagnostics + bytes).slice(-64000)),
        );
      const exited = once(child, "exit");
      await waitForServer(origin, child, () => diagnostics);
      const conversation = "shutdown-" + signal.toLowerCase();
      const body = {
        messages: [{ role: "user", content: "hello" }],
        max_tokens: fixture.outputTokens,
        temperature: 0,
        ignore_eos: true,
        logit_bias: { 5: 100 },
        stream: true,
      };
      const active = await fetch(origin + "/v1/chat/completions", {
        method: "POST",
        headers: {
          "content-type": "application/json",
          "x-conversation-id": conversation,
        },
        body: JSON.stringify(body),
      });
      assert.equal(active.status, 200);
      const reader = active.body.getReader();
      let delivered = "",
        offset = 0;
      while (!delivered.includes("world")) {
        const chunk = await bounded(
          reader.read(),
          10000,
          "no actual Native token before shutdown",
        );
        assert(!chunk.done);
        offset += chunk.value.byteLength;
        delivered += Buffer.from(chunk.value).toString();
      }
      // Keep the original response open and unread until the process exits.
      const replay = await fetch(
        `${origin}/v1/stream?conv_id=${conversation}&from=${offset}`,
      );
      assert.equal(replay.status, 200);
      const replayDone = collect(replay.body.getReader());
      let replayResolved = false;
      replayDone.then(
        () => (replayResolved = true),
        () => {},
      );
      const replay2 = await fetch(
        `${origin}/v1/stream?conv_id=${conversation}&from=${offset}`,
      );
      assert.equal(replay2.status, 200);
      const replay2Done = collect(replay2.body.getReader());
      replayDone.catch(() => {});
      replay2Done.catch(() => {});
      let queuedResolved = false;
      const queued = fetch(origin + "/v1/chat/completions", {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({ ...body, stream: false }),
      }).then(async (response) => {
        queuedResolved = true;
        return { status: response.status, body: await response.text() };
      });
      queued.catch(() => {});
      const until = Date.now() + 10000;
      let before;
      for (;;) {
        before = await metrics(origin);
        if (before.queued === 1 && before.processing === 1) break;
        assert(
          Date.now() < until,
          "actual queued HTTP request was not observed",
        );
        assert(!queuedResolved);
        await delay(10);
      }
      assert(
        before.selected > 0 && before.selected < fixture.outputTokens,
        "shutdown must interrupt actual unfinished Native selection",
      );
      assert(
        !replayResolved,
        "reader ended before shutdown",
      );
      assert(child.kill(signal));
      const pending = await bounded(
        queued,
        10000,
        "queued HTTP never resolved during cooperative shutdown",
      );
      assert.equal(
        pending.status,
        503,
        `queued request did not receive typed shutdown: ${JSON.stringify(pending)}`,
      );
      assert.match(pending.body, /server is stopping/);
      const tails = await bounded(
        Promise.all([replayDone, replay2Done]),
        10000,
        "pending SSE/replay reader did not wake",
      );
      for (const wire of tails)
        assert(
          !wire.includes("data: [DONE]"),
          "shutdown fabricated successful generation completion",
        );
      const [code, exitSignal] = await bounded(
        exited,
        10000,
        "server did not finish actual worker joins",
      );
      assert.equal(code, 0, diagnostics);
      assert.equal(exitSignal, null, "OS signal exit is not graceful shutdown");
      const originalTail = await bounded(collect(reader), 10000, "held original reader did not finish after exit");
      assert(!originalTail.includes("data: [DONE]"));
      assert.match(
        diagnostics,
        /server shutdown complete: HTTP drained, model transfers settled, engine owners exited/,
        "no actual coordinator completion witness",
      );
      proof.cases.push({
        signal,
        status: "passed",
        heldOriginalReaderUntilExit: true,
        replayReadersResolved: 2,
        before,
        queued: pending,
        readersResolved: 3,
        exit: { code, signal: exitSignal },
        shutdownCompleted: true,
        initialBytes: offset,
        diagnostics,
      });
      await writeFile(receiptPath, JSON.stringify(proof, null, 2));
    } catch (error) {
      proof.cases.push({
        signal,
        status: "failed",
        diagnostics,
        error: String(error.stack ?? error),
      });
      throw error;
    } finally {
      if (child && child.exitCode === null && child.signalCode === null) {
        const done = once(child, "exit");
        child.kill("SIGKILL");
        await done;
      }
      await rm(fixture.directory, { recursive: true, force: true });
    }
  }
  assert.equal(hash(await readFile(binary)), proof.binary.sha256);
  proof.status = "passed";
} catch (error) {
  proof.status = "failed";
  proof.error = String(error.stack ?? error);
  throw error;
} finally {
  await writeFile(receiptPath, JSON.stringify(proof, null, 2));
}
