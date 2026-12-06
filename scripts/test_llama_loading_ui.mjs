#!/usr/bin/env node
// Real official application UI load operation + actual Native registry SSE and inference.
// No request interception, inference proxy, response stub or browser fetch monkeypatch.
// Usage: node scripts/test_llama_loading_ui.mjs PLAYWRIGHT SERVER RECEIPT.json [VENDOR_ROOT]
import assert from 'node:assert/strict';
import { spawn, execFileSync } from 'node:child_process';
import { readFile, writeFile, mkdir, rm, realpath } from 'node:fs/promises';
import { createReadStream } from 'node:fs';
import { createHash } from 'node:crypto';
import { resolve, dirname, relative, isAbsolute } from 'node:path';
import { pathToFileURL } from 'node:url';
import { setTimeout as delay } from 'node:timers/promises';
import { once } from 'node:events';
import { serveOfficialUi, assetRoot as defaultAssets } from './llama_chat/standalone-host.mjs';
import { longContextFixture, unusedPort, waitForServer, executionSnapshot } from './test_llama_chat.mjs';

const root = process.cwd();
const assetRoot = resolve(process.argv[5] ?? resolve(defaultAssets, '..'), 'assets');
assert(process.argv[3], 'Pass the actual server binary explicitly: node scripts/test_llama_loading_ui.mjs PLAYWRIGHT SERVER RECEIPT.json [VENDOR_ROOT]');
const binary = await realpath(resolve(process.argv[3]));
assert(process.argv[4], 'Pass an external receipt path: node scripts/test_llama_loading_ui.mjs PLAYWRIGHT SERVER /tmp/loading-ui.json');
const receiptPath = resolve(process.argv[4]);
const receiptRelative = relative(root, receiptPath);
assert(receiptRelative.startsWith('..') || isAbsolute(receiptRelative), 'Keep browser receipts outside the source checkout');
const { chromium } = await import(process.argv[2] ? pathToFileURL(resolve(process.argv[2])).href : 'playwright');
const key = 'separate-official-ui-fixture-key';
const hash = bytes => createHash('sha256').update(bytes).digest('hex');
async function fileHash(path) {
  const digest = createHash('sha256');
  for await (const bytes of createReadStream(path)) digest.update(bytes);
  return digest.digest('hex');
}
function sourceState() {
  const git = (...args) => execFileSync('git', args, { cwd: root, encoding: 'utf8' }).trim();
  assert.equal(git('status', '--porcelain'), '', 'Browser evidence requires a clean source checkout');
  return { head: git('rev-parse', 'HEAD'), tree: git('rev-parse', 'HEAD^{tree}') };
}
const before = sourceState();
const manifest = JSON.parse(await readFile(resolve(assetRoot, '../SHA256SUMS.json'), 'utf8'));
for (const [name, expected] of Object.entries(manifest)) assert.equal(await fileHash(resolve(assetRoot, name)), expected, `official asset changed: ${name}`);
const provenance = JSON.parse(await readFile(resolve(assetRoot, '../PROVENANCE.json'), 'utf8'));
assert.equal(provenance.commit, 'c8abb2d842ab729f9a5fb819f6348fd0d62518ef');
assert.deepEqual(provenance.build_environment, { VITE_PUBLIC_AGENTIC: 'false' });
assert.equal(await fileHash(resolve(defaultAssets, '../cli/server.mjs')), await fileHash(resolve(assetRoot, '../cli/server.mjs')), 'the separate host must run the same official CLI bytes as the supplied assets');
assert.equal(provenance.patch_sha256, await fileHash('scripts/llama_chat/server-config.patch'));
assert.equal(provenance.static_server_sha256, await fileHash(resolve(assetRoot, '../cli/server.mjs')));
assert.deepEqual(JSON.parse(await readFile(resolve(assetRoot, 'config.json'), 'utf8')), {});
assert(!Object.hasOwn(manifest, 'nxrt-api-origin.js'), 'use the upstream configuration mechanism without a fetch monkeypatch');
const binaryHash = await fileHash(binary);
const proof = { status: 'running', source: before, binary: { path: binary, sha256: binaryHash }, officialUi: provenance, assetManifestSha256: await fileHash(resolve(assetRoot, '../SHA256SUMS.json')), assertions: {} };
async function save() { await mkdir(dirname(receiptPath), { recursive: true }); await writeFile(receiptPath, JSON.stringify(proof, null, 2) + '\n'); }
await save();
let fixture;
let ui;
let child;
let browser;
let interrupted;
let feedAbort;
let feedTask;
let feedError;
const feed = [];
const alpha = 'loading-alpha';
const beta = 'loading-beta';
let diagnostics = '';
function signalServer(signal) {
  if (!child?.pid || child.exitCode !== null || child.signalCode !== null) return;
  try { if (process.platform !== 'win32') process.kill(-child.pid, signal); else child.kill(signal); }
  catch (error) { if (error.code !== 'ESRCH') throw error; }
}
function interrupt(signal) { interrupted = new Error(`Separate official UI acceptance interrupted by ${signal}`); signalServer('SIGTERM'); if (browser) void browser.close(); }
const sigint = () => interrupt('SIGINT');
const sigterm = () => interrupt('SIGTERM');
process.on('SIGINT', sigint);
process.on('SIGTERM', sigterm);

const observation = { requests: 0, staticUnknown: 0, forbiddenHarness: 0, limit: 512 };
let observationFailure;
const browserErrors = [];
const apiRequests = [];
const timeout = async (predicate, label, milliseconds = 15000) => {
  const deadline = Date.now() + milliseconds;
  while (!predicate()) {
    if (observationFailure) throw observationFailure;
    if (feedError) throw feedError;
    if (interrupted) throw interrupted;
    assert(Date.now() < deadline, label);
    await delay(20);
  }
};
async function collectFeed(backend) {
  const response = await fetch(`${backend}/models/sse`, { headers: { Authorization: `Bearer ${key}` }, signal: feedAbort.signal });
  assert.equal(response.status, 200);
  assert((response.headers.get('content-type') ?? '').startsWith('text/event-stream'));
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = '', bytes = 0;
  try {
    while (!feedAbort.signal.aborted) {
      const { value, done } = await reader.read();
      if (done) throw new Error('actual model-status feed ended before acceptance completed');
      bytes += value.length;
      assert(bytes <= 1024 * 1024, 'model-status observation exceeded its coarse 1 MiB bound');
      buffer += decoder.decode(value, { stream: true });
      buffer = buffer.replace(/\r\n/g, '\n');
      assert(buffer.length <= 65536, 'model-status SSE frame exceeded its coarse bound');
      let index;
      while ((index = buffer.indexOf('\n\n')) >= 0) {
        const frame = buffer.slice(0, index); buffer = buffer.slice(index + 2);
        const data = frame.split('\n').filter(line => line.startsWith('data:')).map(line => line.slice(5).trimStart()).join('\n');
        if (!data) continue;
        assert(feed.length < 128, 'model-status event observation overflow');
        feed.push({ at: Date.now(), value: JSON.parse(data) });
      }
    }
  } finally { await reader.cancel().catch(() => {}); reader.releaseLock(); }
}
async function scenario() {
  fixture = await longContextFixture();
  // Keep the actual transformer computation, with a declared additive output
  // bias so this fixture cannot finish by EOS before the requested bounded completion finishes.
  const tokenizer = JSON.parse(await readFile(resolve(fixture.directory, 'tokenizer.json'), 'utf8'));
  const vocabulary = tokenizer.model.vocab;
  const chosen = vocabulary.world;
  assert(Number.isSafeInteger(chosen), 'tiny fixture must explicitly declare its world token');
  const width = Math.max(...Object.values(vocabulary)) + 1;
  const bias = Buffer.alloc(width * 4);
  bias.writeFloatLE(1000, chosen * 4);
  const raw = [...bias].map(value => `\\${value.toString(8).padStart(3, '0')}`).join('');
  let graph = await readFile(resolve(fixture.directory, 'model.onnx.textproto'), 'utf8');
  let renamed = 0;
  graph = graph.replace(/^  node \{\n[\s\S]*?^  \}/gm, block => {
    if (!block.includes('output: "logits"')) return block;
    renamed++;
    return block.replace('output: "logits"', 'output: "separate_ui_unbiased_logits"');
  });
  assert.equal(renamed, 1, 'fixture must expose one actual logits producer');
  const extra = `\n  node { input: "separate_ui_unbiased_logits" input: "separate_ui_bias" output: "logits" op_type: "Add" }\n  initializer { dims: ${width} data_type: 1 name: "separate_ui_bias" raw_data: "${raw}" }\n`;
  assert(graph.includes('\n  output {'), 'fixture must contain graph outputs');
  graph = graph.replace('\n  output {', extra + '\n  output {');
  await writeFile(resolve(fixture.directory, 'model.onnx.textproto'), graph);
  const config = { models: [
    { id: alpha, path: fixture.directory, eager: true },
    { id: beta, path: fixture.directory, eager: false }
  ] };
  const configuration = resolve(fixture.directory, 'loading-models.json');
  await writeFile(configuration, JSON.stringify(config));
  proof.fixture = { directory: fixture.directory, graph_sha256: await fileHash(resolve(fixture.directory, 'model.onnx.textproto')), metadata_sha256: await fileHash(resolve(fixture.directory, 'inference_metadata.yaml')), tokenizer_sha256: await fileHash(resolve(fixture.directory, 'tokenizer.json')), models_config_sha256: await fileHash(configuration) };
  const backend = `http://127.0.0.1:${await unusedPort()}`;
  ui = await serveOfficialUi({ backend, root: assetRoot, onRequest(request) {
    if (++observation.requests > observation.limit) { observationFailure = new Error('static-host request observation overflow'); return; }
    if (!request.asset || !['GET', 'HEAD'].includes(request.method)) observation.staticUnknown++;
  } });
  const env = { ...process.env, ONNX_GENAI_EP: 'cpu', ONNX_GENAI_CPU_DECODE_THREADS: '1', ONNX_GENAI_ORT_LIB: '/nxrt-deliberately-missing-ort/libonnxruntime.dylib' };
  for (const name of Object.keys(env)) if (name.startsWith('LLAMA_ARG_CORS_') || ['LLAMA_ARG_NO_CORS_CREDENTIALS', 'LLAMA_API_KEY', 'LLAMA_ARG_API_KEY_FILE'].includes(name)) delete env[name];
  child = spawn(binary, ['serve', '--models-config', configuration, '--enable-admin-endpoints', '--metrics', '--backend', 'native', '--addr', new URL(backend).host, '--api-key', key, '--cors-origins', ui.origin, '--max-output-tokens', '8'], { env, detached: process.platform !== 'win32', stdio: ['ignore', 'pipe', 'pipe'] });
  child.on('error', error => { diagnostics += String(error); });
  for (const stream of [child.stdout, child.stderr]) stream.on('data', data => { diagnostics = (diagnostics + data).slice(-24000); });
  await waitForServer(backend, child, () => diagnostics);
  feedAbort = new AbortController();
  feedTask = collectFeed(backend).catch(error => { if (!feedAbort.signal.aborted) feedError = error; });
  await timeout(() => feed.some(x => x.value.model === beta && x.value.event === 'model_status' && x.value.data.status === 'unloaded'), 'real lazy model must be observed unloaded before the browser initiates loading');
  browser = await chromium.launch({ channel: 'chrome', headless: true });
  const page = await browser.newPage({ viewport: { width: 1360, height: 900 } });
  page.on('pageerror', error => { if (browserErrors.length < 64) browserErrors.push(error.message); else observationFailure = new Error('browser error observation overflow'); });
  page.on('request', request => {
    const url = new URL(request.url());
    if (url.origin !== backend) return;
    if (apiRequests.length >= 512) { observationFailure = new Error('browser API observation overflow'); return; }
    if (/^\/tools(?:\/|$)/.test(url.pathname) || url.pathname === '/cors-proxy') observation.forbiddenHarness++;
    try { apiRequests.push({ path: url.pathname, method: request.method(), model: request.method() === 'POST' ? request.postDataJSON()?.model ?? null : null }); }
    catch (error) { observationFailure = error; }
  });
  await page.addInitScript(() => {
    localStorage.setItem('LlamaUi.config', JSON.stringify({ max_tokens: 2, temperature: 0 }));
    localStorage.setItem('LlamaUi.userOverrides', JSON.stringify(['max_tokens', 'temperature']));
  });
  const unauthorized = page.waitForResponse(r => new URL(r.url()).origin === backend && r.status() === 401);
  await page.goto(ui.origin, { waitUntil: 'networkidle' });
  await unauthorized;
  await page.getByRole('button', { name: 'Enter API Key', exact: true }).click();
  await page.getByLabel('API Key', { exact: true }).fill(key);
  const propsPromise = page.waitForResponse(r => new URL(r.url()).origin === backend && new URL(r.url()).pathname === '/props' && r.status() === 200);
  await page.getByRole('button', { name: 'Save & Retry', exact: true }).click();
  assert.equal((await (await propsPromise).json()).role, 'router');
  // Use the application's real model picker and real context-menu Load action.
  // These locators are scoped to current pinned source roles/labels, not store imports.
  await page.getByRole('button', { name: /loading-alpha|select a model/i }).first().click();
  const row = page.getByRole('option').filter({ hasText: beta }).first();
  await row.waitFor({ state: 'visible' });
  await row.click({ button: 'right' });
  await page.getByRole('menuitem', { name: 'Load', exact: true }).waitFor({ state: 'visible' });
  const loadingDom = page.evaluate(model => new Promise((resolve, reject) => {
    const deadline = setTimeout(() => { observer.disconnect(); reject(new Error('actual UI never rendered its pending model-load operation')); }, 15000);
    const check = () => {
      for (const row of document.querySelectorAll('[role="option"], [role="button"]')) {
        if (!row.textContent?.includes(model)) continue;
        const state = [...row.querySelectorAll('.animate-spin, [title="Cancel loading model"]')].find(el => el.getClientRects().length > 0);
        if (state) { clearTimeout(deadline); observer.disconnect(); resolve({ model, observed_at: Date.now(), marker: state.getAttribute('title') ?? 'visible spinner', scope: 'real UI operation state, not server-emitted stage telemetry' }); return; }
      }
    };
    const observer = new MutationObserver(check);
    observer.observe(document.body, { subtree: true, attributes: true, childList: true }); check();
  }), beta);
  void loadingDom.catch(() => {});
  const loadRequest = page.waitForResponse(r => new URL(r.url()).origin === backend && new URL(r.url()).pathname === '/models/load' && r.request().method() === 'POST');
  void loadRequest.catch(() => {});
  await page.getByRole('menuitem', { name: 'Load', exact: true }).click();
  proof.actualUiLoading = await loadingDom;
  const response = await loadRequest;
  const loadBody = await response.text();
  proof.loadHttp = { status: response.status(), url: response.url(), postDataJSON: response.request().postDataJSON(), body: loadBody.slice(0, 65536), bodyCharacters: loadBody.length, bodyTruncated: loadBody.length > 65536 };
  await save();
  assert.equal(response.status(), 200); assert.equal(response.request().postDataJSON().model, beta);
  await timeout(() => feed.some(x => x.value.model === beta && x.value.event === 'model_status' && x.value.data.status === 'loaded'), 'real Native load must publish loaded status');
  await row.hover();
  await row.getByTitle('Unload model', { exact: true }).waitFor({ state: 'attached' });
  assert.equal(await row.locator('.animate-spin').count(), 0, 'UI pending-load state must settle after the actual loaded feed');
  await row.click(); // Pick the now-loaded model for actual generation.
  const metricHeaders = { Authorization: `Bearer ${key}` };
  const before = await executionSnapshot(backend, metricHeaders);
  const generated = page.waitForResponse(r => new URL(r.url()).origin === backend && new URL(r.url()).pathname === '/v1/chat/completions' && r.request().method() === 'POST');
  void generated.catch(() => {});
  const input = page.getByRole('textbox').last(); await input.fill('hello'); await input.press('Enter');
  const completion = await generated;
  assert.equal(completion.status(), 200); assert.equal(completion.request().postDataJSON().model, beta);
  await completion.finished(); const wire = await completion.text(); assert(wire.includes('data: [DONE]')); assert(!wire.includes('"error"'));
  const chunks = wire.split('\n').filter(line => line.startsWith('data: ') && line !== 'data: [DONE]').map(line => JSON.parse(line.slice(6)));
  const answer = chunks.flatMap(x => x.choices ?? []).map(x => x.delta?.content ?? '').join('');
  assert(answer.trim().length > 0, 'the authored Native output-bias fixture must generate visible content');
  const rendered = await page.getByLabel('Assistant message with actions', { exact: true }).last().innerText();
  assert(rendered.includes(answer), 'the official UI must render the actual post-load Native SSE text');
  const after = await executionSnapshot(backend, metricHeaders); assert(after.predicted > before.predicted, 'subsequent completion must select real Native tokens'); assert.equal(after.processing, 0);
  if (observationFailure) throw observationFailure; if (feedError) throw feedError;
  assert.equal(observation.staticUnknown, 0); assert.equal(observation.forbiddenHarness, 0); assert.deepEqual(browserErrors, []);
  assert(apiRequests.some(x => x.path === '/models/sse'), 'the actual application must subscribe to model status');
  proof.statusTransitions = feed.filter(x => x.value.model === beta);
  assert(proof.statusTransitions[0].value.data.status === 'unloaded');
  proof.serverLoadingStatusSeen = proof.statusTransitions.some(x => x.value.data.status === 'loading');
  proof.stageTelemetryScope = 'No stage events or percentage values are fabricated. Current backend emits unloaded/loaded; UI pending-load state is observed separately.';
  proof.realNativeGeneration = { before, after, wire_sha256: hash(wire), model: beta };
  proof.observation = observation; proof.apiRequests = apiRequests;
  proof.assertions = { originalNativeLazyLoad: true, actualUiPendingThenLoaded: true, actualRegistryUnloadedThenLoaded: true, subsequentNativeGeneration: true, noExternalHarnessRequests: true };
}
let failure;
try { await scenario(); }
catch (error) { failure = error; proof.error = error.message; proof.serverDiagnostics = diagnostics; }
finally {
  try {
    if (feedAbort) feedAbort.abort(); if (feedTask) await feedTask;
    if (child?.pid && child.exitCode === null && child.signalCode === null) {
      const exited = once(child, 'exit'); signalServer('SIGTERM');
      await Promise.race([exited, delay(5000, undefined, { ref: false })]);
      if (child.exitCode === null && child.signalCode === null) signalServer('SIGKILL'); await exited;
    }
    if (browser) await browser.close();
    if (ui) { const closed = once(ui.server, 'close'); ui.server.close(); ui.server.closeAllConnections(); await closed; }
    if (fixture) await rm(fixture.directory, { recursive: true, force: true });
    assert.deepEqual(sourceState(), before); assert.equal(await fileHash(binary), binaryHash);
  } catch (error) { failure ??= error; proof.cleanupError = error.message; }
  process.off('SIGINT', sigint); process.off('SIGTERM', sigterm);
}
proof.apiRequests = apiRequests.slice(0, 512); proof.statusFeed = feed.slice(0, 512); proof.browserErrors = browserErrors.slice(0, 64);
proof.observation = observation; proof.observationError = observationFailure?.stack ?? null; proof.feedError = feedError?.stack ?? null; proof.serverDiagnostics = diagnostics;
proof.status = failure ? 'failed' : 'passed actual Native UI loading operation and real registry loaded state';
await save(); if (failure) throw failure;
