#!/usr/bin/env node
// Actual Native producer + official UI. Faults alter transport only, never model output.
// node scripts/test_llama_ui_recovery.mjs PLAYWRIGHT BINARY RECEIPT [VENDOR_ROOT]
import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import { createServer, request as httpRequest } from "node:http";
import { once } from "node:events";
import { readFile, writeFile, rm } from "node:fs/promises";
import { resolve } from "node:path";
import { pathToFileURL } from "node:url";
import { createHash } from "node:crypto";
import { setTimeout as delay } from "node:timers/promises";
import {
  longContextFixture,
  unusedPort,
  waitForServer,
  executionSnapshot,
} from "./test_llama_chat.mjs";
const [playwright, binary, receiptPath, vendorArg] = process.argv.slice(2);
assert(
  playwright && binary && receiptPath,
  "Expected PLAYWRIGHT BINARY RECEIPT [VENDOR_ROOT]",
);
const vendor = resolve(
  vendorArg ?? "crates/onnx-genai-server/vendor/llama-chat",
);
const hash = async (path) =>
  createHash("sha256")
    .update(await readFile(path))
    .digest("hex");
const proof = {
  status: "running",
  upstream: JSON.parse(
    await readFile(resolve(vendor, "PROVENANCE.json"), "utf8"),
  ),
  binary: { path: resolve(binary), sha256: await hash(binary) },
  assetManifestSha256: await hash(resolve(vendor, "SHA256SUMS.json")),
  cases: [],
  openAcceptance: [
    "Native model-returned function-key tool-call rendering in the official chat-only UI",
    "background/frozen-tab visibility lifecycle and mobile installed-app lifecycle",
    "embedded b12974 assets require a rebuilt server after packet application",
  ],
  nativeEnvironment: {
    NXRT_ORT_LIB_DIR: "/nxrt-deliberately-missing-ort",
    ONNX_GENAI_ORT_LIB: "/nxrt-deliberately-missing-ort/libonnxruntime.dylib",
  },
};
assert.equal(proof.upstream.commit, "c8abb2d842ab729f9a5fb819f6348fd0d62518ef");
const { chromium } = await import(pathToFileURL(resolve(playwright)).href);
const { createChatServer } = await import(
  pathToFileURL(resolve(vendor, "cli/server.mjs")).href
);
const fixture = await longContextFixture();
let browser,
  backend,
  ui,
  proxy,
  diagnostics = "";
async function closeServer(server) {
  if (!server) return;
  const done = once(server, "close");
  server.close();
  server.closeAllConnections();
  await done;
}
try {
  const port = await unusedPort();
  const backendOrigin = `http://127.0.0.1:${port}`;
  let activeCase;
  proxy = createServer(async (req, res) => {
    const path = new URL(req.url, "http://localhost").pathname;
    const c = activeCase;
    if (path === "/v1/stream" && req.method === "GET" && c) {
      c.replays.push({
        at: Date.now(),
        from: new URL(req.url, "http://localhost").searchParams.get("from"),
      });
      if (c.mode === "empty") {
        res.writeHead(200, {
          "content-type": "text/event-stream",
          "access-control-allow-origin": req.headers.origin ?? "*",
        });
        res.end();
        return;
      }
      if (c.mode === "410") {
        res.writeHead(410, {
          "access-control-allow-origin": req.headers.origin ?? "*",
        });
        res.end("injected terminal replay status");
        return;
      }
    }
    let body;
    if (path === "/v1/chat/completions" && req.method === "POST") {
      const chunks = [];
      for await (const chunk of req) chunks.push(chunk);
      const value = JSON.parse(Buffer.concat(chunks));
      delete value.max_completion_tokens;
      Object.assign(value, {
        max_tokens: fixture.outputTokens,
        temperature: 0,
        ignore_eos: true,
        logit_bias: { 5: 100 },
      });
      body = Buffer.from(JSON.stringify(value));
      c.posts++;
      c.conversation = req.headers["x-conversation-id"];
      assert(c.conversation);
    }
    const headers = { ...req.headers, host: `127.0.0.1:${port}` };
    if (body) headers["content-length"] = String(body.length);
    const upstream = httpRequest(
      {
        hostname: "127.0.0.1",
        port,
        path: req.url,
        method: req.method,
        headers,
      },
      (response) => {
        res.writeHead(response.statusCode, response.headers);
        res.flushHeaders();
        if (body && c) {
          let seen = "";
          response.on("data", (bytes) => {
            if (!res.destroyed) res.write(bytes);
            seen += bytes.toString();
            if (!c.ready && seen.includes("world")) {
              c.ready = true;
              c.cut = () => {
                res.end();
                response.destroy();
              };
              c.resolveReady();
            }
          });
          response.on("end", () => res.end());
        } else response.pipe(res);
        res.on("close", () => response.destroy());
      },
    );
    upstream.on("error", (error) => {
      if (!res.destroyed) {
        if (!res.headersSent) res.writeHead(502);
        res.end(error.message);
      }
    });
    if (body) upstream.end(body);
    else req.pipe(upstream);
  });
  proxy.listen(0, "127.0.0.1");
  await once(proxy, "listening");
  const api = `http://127.0.0.1:${proxy.address().port}`;
  ui = createChatServer({ distDir: resolve(vendor, "assets"), server: api });
  ui.listen(0, "127.0.0.1");
  await once(ui, "listening");
  const origin = `http://127.0.0.1:${ui.address().port}`;
  backend = spawn(
    resolve(binary),
    [
      "serve",
      fixture.directory,
      "--metrics",
      "--backend",
      "native",
      "--addr",
      `127.0.0.1:${port}`,
      "--cors-origins",
      origin,
      "--max-output-tokens",
      String(fixture.outputTokens),
      "--replay-buffer-bytes",
      String(32 * 1024 * 1024),
    ],
    {
      stdio: ["ignore", "pipe", "pipe"],
      env: {
        ...process.env,
        ...proof.nativeEnvironment,
        ORT_DYLIB_PATH: "/nonexistent-ui-native-ort",
        NXRT_ORT_DYLIB_PATH: "/nonexistent-ui-native-ort",
      },
    },
  );
  for (const stream of [backend.stdout, backend.stderr])
    stream.on("data", (x) => (diagnostics = (diagnostics + x).slice(-32000)));
  await waitForServer(backendOrigin, backend, () => diagnostics);
  browser = await chromium.launch({ channel: "chrome", headless: true });
  for (const mode of ["offline", "404", "410", "empty"]) {
    const context = await browser.newContext();
    const ledger = [],
      errors = [],
      forbidden = [];
    let ledgerOverflow = false;
    context.on("request", (request) => {
      const path = new URL(request.url()).pathname;
      if (/^\/tools(?:\/|$)/.test(path) || path === "/cors-proxy")
        forbidden.push(request.url());
      if (ledger.length >= 2048) {
        ledgerOverflow = true;
        return;
      }
      ledger.push({ method: request.method(), url: request.url() });
    });
    const page = await context.newPage();
    page.on("pageerror", (e) => errors.push(e.message));
    const c = { mode, posts: 0, replays: [], ready: false };
    const ready = new Promise((r) => (c.resolveReady = r));
    activeCase = c;
    await page.goto(origin, { waitUntil: "networkidle" });
    await page.getByRole("textbox").last().fill("hello");
    await page.getByRole("textbox").last().press("Enter");
    await Promise.race([
      ready,
      delay(30000).then(() => {
        throw Error("no actual Native content before fault");
      }),
    ]);
    await page.waitForFunction(
      () => document.body.innerText.includes("world"),
      null,
      { timeout: 30000 },
    );
    assert.equal(
      (await executionSnapshot(backendOrigin)).processing,
      1,
      "fault must interrupt live producer",
    );
    if (mode === "offline") {
      await context.setOffline(true);
      c.cut();
      await delay(2500);
      assert.equal(
        c.replays.length,
        0,
        "offline must not burn replay attempts",
      );
      const resumed = page.waitForResponse(
        (r) => new URL(r.url()).pathname === "/v1/stream" && r.status() === 200,
        { timeout: 30000 },
      );
      await context.setOffline(false);
      await page.bringToFront();
      await resumed;
      const replay = await fetch(
        `${backendOrigin}/v1/stream?conv_id=${encodeURIComponent(c.conversation)}&from=0`,
        { signal: AbortSignal.timeout(600000) },
      );
      assert.equal(replay.status, 200);
      const wire = await replay.text();
      assert(wire.includes("data: [DONE]"));
      const answer = wire
        .split("\n")
        .filter((x) => x.startsWith("data: ") && x !== "data: [DONE]")
        .flatMap((x) => JSON.parse(x.slice(6)).choices ?? [])
        .map((x) => x.delta?.content ?? "")
        .join("");
      await page
        .getByRole("button", { name: "Stop", exact: true })
        .waitFor({ state: "hidden", timeout: 600000 });
      const messages = page.getByLabel("Assistant message with actions", {
        exact: true,
      });
      assert.equal(await messages.count(), 1);
      const rendered = await messages.last().innerText();
      assert(rendered.includes(answer), "recovery lost or duplicated text");
      assert.equal(
        (rendered.match(/\bworld\b/g) ?? []).length,
        fixture.outputTokens,
      );
      assert(c.replays.some((x) => Number(x.from) > 0));
    } else {
      // Remove a real live producer. 404 is returned by nxrt; 410 and empty-200
      // are explicitly transport fault cases over the same completed real forward.
      const cancelled = await fetch(
        `${backendOrigin}/v1/stream?conv_id=${encodeURIComponent(c.conversation)}`,
        { method: "DELETE" },
      );
      assert.equal(cancelled.status, 204);
      assert.equal(
        (
          await fetch(
            `${backendOrigin}/v1/stream?conv_id=${encodeURIComponent(c.conversation)}&from=0`,
          )
        ).status,
        404,
      );
      c.cut();
      await page
        .getByRole("button", { name: "Stop", exact: true })
        .waitFor({ state: "hidden", timeout: 65000 });
      assert.equal(
        c.replays.length,
        mode === "empty" ? 6 : 1,
        "incorrect bounded/terminal replay count",
      );
      const before = c.replays.length;
      await delay(2500);
      assert.equal(c.replays.length, before, "terminal UI kept polling");
      if (mode === "empty") {
        assert(
          c.replays.every((x) => x.from === c.replays[0].from),
          "no-progress replay changed byte offset",
        );
      }
      if (mode === "empty")
        for (let i = 1; i < c.replays.length; i++)
          assert(
            c.replays[i].at - c.replays[i - 1].at >= i * 2000 - 250,
            "retry backoff missing",
          );
    }
    assert.equal(c.posts, 1, "reconnect repeated generation POST");
    assert.deepEqual(forbidden, [], "forbidden tool runtime requests");
    assert.equal(ledgerOverflow, false, "network ledger overflow");
    assert.deepEqual(errors, []);
    assert.equal((await executionSnapshot(backendOrigin)).processing, 0);
    proof.cases.push({
      mode,
      posts: c.posts,
      replays: c.replays,
      network: ledger,
      errors,
      claim:
        mode === "410"
          ? "UI handling of injected 410 only"
          : "actual Native generation and transport",
    });
    await context.close();
    activeCase = undefined;
    await writeFile(receiptPath, JSON.stringify(proof, null, 2));
  }
  assert.equal(await hash(binary), proof.binary.sha256);
  assert.equal(
    await hash(resolve(vendor, "SHA256SUMS.json")),
    proof.assetManifestSha256,
  );
  proof.status = "passed";
} catch (error) {
  proof.status = "failed";
  proof.error = String(error.stack ?? error);
  proof.backendDiagnostics = diagnostics;
  throw error;
} finally {
  await writeFile(receiptPath, JSON.stringify(proof, null, 2));
  if (browser) await browser.close();
  await closeServer(proxy);
  await closeServer(ui);
  if (backend && backend.exitCode === null) {
    const done = once(backend, "exit");
    backend.kill("SIGTERM");
    await Promise.race([done, delay(5000).then(() => backend.kill("SIGKILL"))]);
  }
  await rm(fixture.directory, { recursive: true, force: true });
}
