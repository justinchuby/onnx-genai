#!/usr/bin/env node
// Real Native function-key inference, official chat-only UI, no execution harness.
// Usage: node scripts/test_llama_toolcall_ui.mjs PLAYWRIGHT BINARY RECEIPT [VENDOR] [--embedded]
import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import { once } from "node:events";
import { mkdtemp, cp, readFile, writeFile, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { resolve, join } from "node:path";
import { pathToFileURL } from "node:url";
import { createHash } from "node:crypto";
import { setTimeout as delay } from "node:timers/promises";
import {
  unusedPort,
  waitForServer,
  executionSnapshot,
} from "./test_llama_chat.mjs";
const [playwright, binary, receiptPath, vendorArg, ...flags] =
  process.argv.slice(2);
assert(
  playwright && binary && receiptPath,
  "Expected PLAYWRIGHT BINARY RECEIPT [VENDOR] [--embedded]",
);
const embedded = flags.includes("--embedded");
const vendor = resolve(
  vendorArg ?? "crates/onnx-genai-server/vendor/llama-chat",
);
const hash = (bytes) => createHash("sha256").update(bytes).digest("hex");
const nativeEnvironment = {
  NXRT_ORT_LIB_DIR: "/nxrt-deliberately-missing-ort",
  ONNX_GENAI_ORT_LIB: "/nxrt-deliberately-missing-ort/libonnxruntime.dylib",
};
const proof = {
  status: "running",
  mode: embedded ? "embedded" : "separate official static host",
  upstream: JSON.parse(await readFile(join(vendor, "PROVENANCE.json"), "utf8")),
  assetManifestSha256: hash(await readFile(join(vendor, "SHA256SUMS.json"))),
  binary: { path: resolve(binary), sha256: hash(await readFile(binary)) },
  nativeEnvironment,
  requests: [],
  responses: [],
};
assert.equal(proof.upstream.commit, "c8abb2d842ab729f9a5fb819f6348fd0d62518ef");
const dir = await mkdtemp(join(tmpdir(), "nxrt-native-toolcall-ui-"));
let browser,
  backend,
  ui,
  diagnostics = "";
try {
  await cp("tests/fixtures/tiny-llm", dir, { recursive: true });
  const tokenizer = JSON.parse(
    await readFile(join(dir, "tokenizer.json"), "utf8"),
  );
  for (const [id, text] of [
    [22, "@source@"],
    [23, "@bad@"],
    [24, "@other@"],
  ]) {
    const old = Object.entries(tokenizer.model.vocab).find(
      ([, value]) => value === id,
    )?.[0];
    assert(old);
    delete tokenizer.model.vocab[old];
    tokenizer.model.vocab[text] = id;
  }
  const stopMarker = "<fixture-stop>";
  const wire =
    'before<|tools_prefix|>[{"read":{"city":"Paris"}}]<|tools_suffix|>after' + stopMarker;
  const bad =
    'before<|tools_prefix|>[{"read":{"city":"wrong"}}]<|tools_suffix|>after' + stopMarker;
  tokenizer.decoder = {
    type: "Sequence",
    decoders: [
      { type: "ByteFallback" },
      { type: "Fuse" },
      { type: "Replace", pattern: { String: "@source@" }, content: wire },
      { type: "Replace", pattern: { String: "@bad@" }, content: bad },
    ],
  };
  tokenizer.added_tokens = [
    {
      id: 3,
      content: "<eos>",
      special: true,
      single_word: false,
      lstrip: false,
      rstrip: false,
      normalized: false,
    },
  ];
  await writeFile(join(dir, "tokenizer.json"), JSON.stringify(tokenizer));
  await writeFile(
    join(dir, "tokenizer_config.json"),
    JSON.stringify({
      chat_template:
        "{% if tools is defined and tools %}{{ tools[0].function.name }} {% endif %}{{ messages[-1].content }}",
    }),
  );
  const metadata = await readFile(join(dir, "inference_metadata.yaml"), "utf8");
  assert(!/^schema_version:|^package:/m.test(metadata));
  await writeFile(
    join(dir, "inference_metadata.yaml"),
    "schema_version: v1.3\npackage:\n  tokenizer:\n    special_tokens:\n      eos_token_id: [3]\n  tool_protocol:\n    identity: function-key-json\n    version: v1\n" +
      metadata,
  );
  proof.fixture = {
    origin:
      "tests/fixtures/build_literal_decoder.rs and server/tests/function_key_protocol_http.rs",
    modelSha256: hash(await readFile(join(dir, "model.onnx.textproto"))),
    tokenizerSha256: hash(await readFile(join(dir, "tokenizer.json"))),
    metadataSha256: hash(await readFile(join(dir, "inference_metadata.yaml"))),
    goodToken: 22,
    invalidHigherBiasToken: 23,
  };
  const port = await unusedPort();
  const api = `http://127.0.0.1:${port}`;
  let origin = api;
  if (!embedded) {
    const { createChatServer } = await import(
      pathToFileURL(join(vendor, "cli/server.mjs")).href
    );
    ui = createChatServer({ distDir: join(vendor, "assets"), server: api });
    ui.listen(0, "127.0.0.1");
    await once(ui, "listening");
    origin = `http://127.0.0.1:${ui.address().port}`;
  }
  backend = spawn(
    resolve(binary),
    [
      "serve",
      dir,
      "--metrics",
      "--backend",
      "native",
      "--parallel",
      "1",
      "--addr",
      `127.0.0.1:${port}`,
      "--model-id",
      "native-function-key",
      "--cors-origins",
      origin,
      "--max-output-tokens",
      "8",
    ],
    {
      stdio: ["ignore", "pipe", "pipe"],
      env: { ...process.env, ...nativeEnvironment },
    },
  );
  for (const stream of [backend.stdout, backend.stderr])
    stream.on(
      "data",
      (data) => (diagnostics = (diagnostics + data).slice(-32000)),
    );
  await waitForServer(api, backend, () => diagnostics);
  const { chromium } = await import(pathToFileURL(resolve(playwright)).href);
  browser = await chromium.launch({ channel: "chrome", headless: true });
  const context = await browser.newContext();
  let overflow = false;
  const forbidden = [],
    errors = [],
    posts = [];
  proof.posts = posts; proof.rawErrors = errors; proof.forbiddenRequests = forbidden;
  context.on("request", (request) => {
    const path = new URL(request.url()).pathname;
    if (/^\/tools(?:\/|$)/.test(path) || path === "/cors-proxy")
      forbidden.push(request.url());
    if (proof.requests.length >= 2048) {
      overflow = true;
      return;
    }
    proof.requests.push({ method: request.method(), url: request.url() });
    if (path === "/v1/chat/completions" && request.method() === "POST")
      posts.push(request.postDataJSON());
  });
  const custom = {
    max_tokens: 2,
    stop: [stopMarker],
    temperature: 0,
    logit_bias: { 22: 1000, 23: 1001 },
    tool_choice: "required",
    parallel_tool_calls: false,
    tools: [
      {
        type: "function",
        function: {
          name: "read",
          parameters: {
            type: "object",
            properties: { city: { const: "Paris" } },
            required: ["city"],
            additionalProperties: false,
          },
        },
      },
    ],
  };
  // Configure the official persisted Custom JSON setting, not an inference route
  // override or an injected response. The application builds and sends its request.
  await context.addInitScript((value) => {
    localStorage.setItem(
      "LlamaUi.config",
      JSON.stringify({
        customJson: JSON.stringify(value),
        autoTitle: false,
        preEncodeConversation: false,
      }),
    );
    localStorage.setItem(
      "LlamaUi.userOverrides",
      JSON.stringify(["customJson"]),
    );
  }, custom);
  const page = await context.newPage();
  page.on("pageerror", (error) => errors.push(error.message));
  await page.goto(origin, { waitUntil: "networkidle" });
  if (embedded) {
    const expected = await readFile(join(vendor, "assets/index.html"), "utf8");
    const actual = await (await fetch(origin)).text();
    assert.equal(
      actual,
      expected,
      "binary must embed the exact b12974 index, not old assets",
    );
  }
  const baseline = await executionSnapshot(api);
  const completion = page.waitForResponse(
    (response) =>
      new URL(response.url()).pathname === "/v1/chat/completions" &&
      response.request().headers()["x-conversation-id"],
    { timeout: 30000 },
  );
  await page.getByRole("textbox").last().fill("hello");
  await page.getByRole("textbox").last().press("Enter");
  const response = await completion;
  assert(
    response.ok(),
    `chat failed ${response.status()} ${await response.text()}`,
  );
  await response.finished();
  const stream = await response.text();
  proof.responses.push({ status: response.status(), wire: stream });
  const rows = stream
    .split("\n")
    .filter((x) => x.startsWith("data: ") && x !== "data: [DONE]")
    .map((x) => JSON.parse(x.slice(6)));
  const calls = rows.flatMap((x) => x.choices?.[0]?.delta?.tool_calls ?? []);
  let name = "",
    argumentsText = "";
  for (const call of calls) {
    name += call.function?.name ?? "";
    argumentsText += call.function?.arguments ?? "";
  }
  assert.equal(name, "read");
  assert.deepEqual(JSON.parse(argumentsText), { city: "Paris" });
  assert(rows.some((x) => x.choices?.[0]?.finish_reason === "tool_calls"));
  assert(
    !stream.includes("wrong"),
    "higher-biased schema-invalid candidate was admitted",
  );
  await page
    .getByRole("button", { name: "Stop", exact: true })
    .waitFor({ state: "hidden", timeout: 30000 });
  const message = page
    .getByLabel("Assistant message with actions", { exact: true })
    .last();
  await message.waitFor();
  assert((await message.innerText()).includes("before"));
  assert((await message.innerText()).includes("after"));
  proof.renderedBeforeExpand = await message.innerText();
  const buttons = message.getByRole("button");
  for (let index = 0; index < (await buttons.count()); index++) {
    const button = buttons.nth(index);
    const text = (await button.innerText()).trim();
    if (/read/i.test(text)) {
      await button.click();
      break;
    }
  }
  await message
    .getByText("Paris", { exact: false })
    .first()
    .waitFor({ timeout: 10000 });
  proof.rendered = await message.innerText();
  assert(/read/i.test(proof.rendered));
  assert(!proof.rendered.includes("<|tools_"));
  assert(!proof.rendered.includes(stopMarker), "the actual stop marker must not render");
  await page.reload({ waitUntil: "networkidle" });
  const restored = page
    .getByLabel("Assistant message with actions", { exact: true })
    .last();
  await restored.waitFor();
  proof.restored = await restored.innerText();
  assert(/read/i.test(proof.restored), "persisted call missing after reload");
  assert(!proof.restored.includes(stopMarker), "the stop marker must not persist");
  assert.deepEqual(forbidden, []);
  assert.equal(overflow, false);
  assert.deepEqual(errors, []);
  assert.equal(
    posts.filter((x) => x.tools?.some((t) => t.function?.name === "read"))
      .length,
    1,
    "UI or harness submitted another tool-bearing generation",
  );
  assert(
    !posts.some((x) => x.messages.some((m) => m.role === "tool")),
    "UI executed/injected a tool result",
  );
  const toolPost = posts.find((x) => x.tools?.some((t) => t.function?.name === "read"));
  assert.equal(toolPost.max_tokens, 2);
  assert.deepEqual(toolPost.stop, [stopMarker]);
  assert.equal(toolPost.tool_choice, "required");
  const after = await executionSnapshot(api);
  assert.equal(
    after.predicted - baseline.predicted,
    1,
    "call must come from one actual Native selected token",
  );
  assert.equal(after.processing, 0);
  proof.metrics = { baseline, after };
  proof.posts = posts;
  proof.errors = errors;
  assert.equal(hash(await readFile(binary)), proof.binary.sha256);
  proof.status = "passed";
  await page.screenshot({ path: receiptPath + ".png", fullPage: true });
} catch (error) {
  proof.status = "failed";
  proof.error = String(error.stack ?? error);
  proof.backendDiagnostics = diagnostics;
  throw error;
} finally {
  proof.posts = (proof.posts ?? []).slice(0, 64); proof.rawErrors = (proof.rawErrors ?? []).slice(0, 64); proof.forbiddenRequests = (proof.forbiddenRequests ?? []).slice(0, 64); proof.backendDiagnostics = diagnostics;
  await writeFile(receiptPath, JSON.stringify(proof, null, 2));
  if (browser) await browser.close();
  if (ui) {
    const done = once(ui, "close");
    ui.close();
    ui.closeAllConnections();
    await done;
  }
  if (backend && backend.exitCode === null) {
    const done = once(backend, "exit");
    backend.kill("SIGTERM");
    await Promise.race([done, delay(5000).then(() => backend.kill("SIGKILL"))]);
  }
  await rm(dir, { recursive: true, force: true });
}
