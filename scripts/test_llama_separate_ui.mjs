#!/usr/bin/env node
// Real official application on a separate origin → authenticated Native server.
// No request interception, inference proxy, response stub or browser fetch monkeypatch.
// Usage: node scripts/test_llama_separate_ui.mjs [playwright/index.mjs] SERVER RECEIPT.json [SCREENSHOT.png]
import assert from 'node:assert/strict';
import { spawn, execFileSync } from 'node:child_process';
import { readFile, writeFile, mkdir, rm, realpath } from 'node:fs/promises';
import { createReadStream } from 'node:fs';
import { createHash } from 'node:crypto';
import { resolve, dirname, relative, isAbsolute } from 'node:path';
import { pathToFileURL } from 'node:url';
import { setTimeout as delay } from 'node:timers/promises';
import { once } from 'node:events';
import { serveOfficialUi, assetRoot } from './llama_chat/standalone-host.mjs';
import { longContextFixture, unusedPort, waitForServer, executionSnapshot } from './test_llama_chat.mjs';

const root = process.cwd();
const binary = await realpath(resolve(process.argv[3] ?? 'target/debug/onnx-genai'));
assert(process.argv[4], 'Pass an external receipt path: node scripts/test_llama_separate_ui.mjs PLAYWRIGHT SERVER /tmp/separate-ui.json');
const receiptPath = resolve(process.argv[4]);
const receiptRelative = relative(root, receiptPath);
assert(receiptRelative.startsWith('..') || isAbsolute(receiptRelative), 'Keep browser receipts outside the source checkout');
if (process.argv[5]) {
  const screenshotRelative = relative(root, resolve(process.argv[5]));
  assert(screenshotRelative.startsWith('..') || isAbsolute(screenshotRelative), 'Keep browser screenshots outside the source checkout');
}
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
const uiObservation = { received: 0, dropped: 0, unknown: 0, limit: 512 };
let failUiRequest;
const uiRequestFault = new Promise((_resolve, reject) => { failUiRequest = reject; });
async function runScenario() {
  fixture = await longContextFixture();
  // Keep the actual transformer computation, with a declared additive output
  // bias so this fixture cannot finish by EOS before a real Stop click.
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
  proof.fixture = { outputTokens: fixture.outputTokens, chosenToken: chosen, graphSha256: hash(graph), metadataSha256: await fileHash(resolve(fixture.directory, 'inference_metadata.yaml')), tokenizerSha256: await fileHash(resolve(fixture.directory, 'tokenizer.json')) };
  const backend = `http://127.0.0.1:${await unusedPort()}`;
  ui = await serveOfficialUi({ backend, onRequest(request) {
    uiObservation.received++;
    let failure;
    if (!request.asset || !['GET', 'HEAD'].includes(request.method)) {
      uiObservation.unknown++;
      failure = new Error(`Official UI sent an unknown/API request to its static host: ${request.method} ${request.path}; the official config.json transport must route real APIs directly to the trusted backend`);
    }
    if (uiObservation.received > uiObservation.limit) {
      uiObservation.dropped++;
      failure ??= new Error('Static UI observation exceeded its bounded 512-request acceptance window; do not infer no-proxy behavior from truncated diagnostics');
    }
    if (failure) {
      failUiRequest(failure);
      if (browser) void browser.close().catch(() => {});
    }
  } });
  assert.notEqual(ui.origin, backend);
  proof.origins = { ui: ui.origin, api: backend };
  const env = { ...process.env };
  for (const name of Object.keys(env)) if (name.startsWith('LLAMA_ARG_CORS_') || ['LLAMA_ARG_NO_CORS_CREDENTIALS', 'LLAMA_API_KEY', 'LLAMA_ARG_API_KEY_FILE'].includes(name)) delete env[name];
  child = spawn(binary, ['serve', fixture.directory, '--metrics', '--backend', 'native', '--addr', new URL(backend).host, '--api-key', key, '--cors-origins', ui.origin, '--max-output-tokens', String(fixture.outputTokens)], { env, detached: process.platform !== 'win32', stdio: ['ignore', 'pipe', 'pipe'] });
  child.on('error', error => { diagnostics += `\nspawn: ${error.message}`; });
  assert(child.pid, 'Could not start the supplied server binary; build an executable Native server and check its permissions');
  for (const stream of [child.stdout, child.stderr]) stream.on('data', data => { diagnostics = (diagnostics + data).slice(-24000); });
  await waitForServer(backend, child, () => diagnostics);
  if (interrupted) throw interrupted;
  browser = await chromium.launch({ channel: 'chrome', headless: true });
  const page = await browser.newPage({ viewport: { width: 1360, height: 900 } });
  // These are the application's real persisted generation settings, not a
  // replacement request body. API credentials are entered through the UI.
  await page.addInitScript(() => {
    if (!localStorage.getItem('LlamaUi.config')) {
      localStorage.setItem('LlamaUi.config', JSON.stringify({ max_tokens: 4, temperature: 0 }));
      localStorage.setItem('LlamaUi.userOverrides', JSON.stringify(['max_tokens', 'temperature']));
    }
  });
  const errors = [];
  const apiResponses = [];
  const preflightIds = new Set();
  const preflights = [];
  page.on('pageerror', error => errors.push(error.message));
  page.on('response', response => {
    const url = new URL(response.url());
    if (url.origin === backend) apiResponses.push(response);
  });
  const network = await page.context().newCDPSession(page);
  await network.send('Network.enable');
  network.on('Network.requestWillBeSent', event => { if (event.request.method === 'OPTIONS' && new URL(event.request.url).origin === backend) preflightIds.add(event.requestId); });
  network.on('Network.responseReceived', event => { if (preflightIds.has(event.requestId)) preflights.push(event.response.status); });
  const unauthorized = page.waitForResponse(response => new URL(response.url()).origin === backend && response.status() === 401, { timeout: 30000 });
  const configuration = page.waitForResponse(response => response.url() === `${ui.origin}/config.json` && response.status() === 200, { timeout: 30000 });
  await page.goto(ui.origin, { waitUntil: 'networkidle' });
  const configured = await configuration;
  assert.deepEqual(await configured.json(), { server: backend });
  assert((configured.headers()['cache-control'] ?? '').includes('no-cache'));
  // SvelteKit wraps fetch itself; do not mistake its framework implementation
  // for an integration override. Verified official assets contain no injected
  // adapter, and the actual requests below must go directly to the backend.
  proof.assertions.officialServerConfigWithoutIntegrationFetchOverride = true;
  await unauthorized;
  await page.getByRole('button', { name: 'Enter API Key' }).click();
  await page.getByLabel('API Key', { exact: true }).fill(key);
  const propsPromise = page.waitForResponse(response => response.url().startsWith(`${backend}/props`) && response.status() === 200, { timeout: 30000 });
  const modelsPromise = page.waitForResponse(response => response.url().startsWith(`${backend}/v1/models`) && response.status() === 200, { timeout: 30000 });
  await page.getByRole('button', { name: 'Save & Retry', exact: true }).click();
  const propsResponse = await propsPromise;
  const props = await propsResponse.json();
  const modelsResponse = await modelsPromise;
  const models = await modelsResponse.json();
  assert.equal(props.nxrt_capabilities.server_tools, false);
  assert.equal(props.model_path, fixture.directory, 'official UI discovery must preserve the admitted model source path');
  proof.assertions.admittedModelPath = true;
  assert(models.data.length > 0, 'official application must discover a real model');
  const input = page.getByRole('textbox').last();
  await input.waitFor({ state: 'visible', timeout: 30000 });
  const completionPromise = page.waitForResponse(response => new URL(response.url()).pathname === '/v1/chat/completions' && new URL(response.url()).origin === backend && response.request().method() === 'POST', { timeout: 30000 });
  await input.fill('hello');
  await input.press('Enter');
  const response = await completionPromise;
  assert.equal(response.status(), 200);
  assert((response.headers()['content-type'] ?? '').startsWith('text/event-stream'));
  assert.equal(response.request().postDataJSON().stream, true);
  assert.equal((await response.request().allHeaders()).authorization, `Bearer ${key}`);
  const body = response.request().postDataJSON();
  assert(!body.tools?.length, 'official application must not attach undeclared browser tools');
  await response.finished();
  const wire = await response.text();
  assert(wire.includes('data: [DONE]'));
  const events = wire.split('\n').filter(line => line.startsWith('data: ') && line !== 'data: [DONE]').map(line => JSON.parse(line.slice(6)));
  const answer = events.flatMap(event => event.choices ?? []).map(choice => choice.delta?.content ?? '').join('');
  assert(answer.trim().length > 0);
  await page.getByRole('button', { name: 'Stop', exact: true }).waitFor({ state: 'hidden', timeout: 30000 });
  const rendered = await page.getByLabel('Assistant message with actions', { exact: true }).first().innerText();
  assert(rendered.includes(answer), 'official application must render the actual SSE text');
  proof.assertions.authUi401ThenKeyLogin = true;
  proof.assertions.modelsAndProps = true;
  proof.assertions.authenticatedCrossOriginChatSseRendered = true;
  proof.assertions.noUndeclaredTools = true;
  // Change only the application's persisted setting, then let its real store
  // reload and construct the next full-length request itself.
  await page.evaluate(tokens => {
    const config = JSON.parse(localStorage.getItem('LlamaUi.config'));
    config.max_tokens = tokens;
    localStorage.setItem('LlamaUi.config', JSON.stringify(config));
    const overrides = new Set(JSON.parse(localStorage.getItem('LlamaUi.userOverrides') ?? '[]'));
    overrides.add('max_tokens');
    localStorage.setItem('LlamaUi.userOverrides', JSON.stringify([...overrides]));
  }, fixture.outputTokens);
  await page.reload({ waitUntil: 'networkidle' });
  const started = page.waitForResponse(response => response.url() === `${backend}/v1/chat/completions` && response.request().method() === 'POST', { timeout: 30000 });
  await page.getByRole('textbox').last().fill('Continue until I press Stop');
  const metricHeaders = { Authorization: `Bearer ${key}` };
  const baseline = await executionSnapshot(backend, metricHeaders);
  assert.equal(baseline.processing, 0);
  await page.getByRole('textbox').last().press('Enter');
  const active = await started;
  assert.equal(active.status(), 200);
  assert.equal(active.request().postDataJSON().max_tokens, fixture.outputTokens, 'the official application must honor its actual persisted output setting');
  const conversationId = (await active.request().allHeaders())['x-conversation-id'];
  assert(conversationId);
  const activeTurns = async () => {
    const result = await fetch(`${backend}/v1/status`, { headers: { Authorization: `Bearer ${key}` }, signal: AbortSignal.timeout(5000) });
    assert(result.ok);
    const workers = (await result.json()).workers;
    assert(workers.length > 0);
    return workers.reduce((total, worker) => total + worker.active_turns, 0);
  };
  const stop = page.getByRole('button', { name: 'Stop', exact: true });
  await stop.waitFor({ state: 'visible', timeout: 10000 });
  const activeCount = await activeTurns();
  if (activeCount !== 1) {
    proof.unexpectedCompletedStream = await active.text();
    proof.unexpectedCompletedRequest = active.request().postDataJSON();
  }
  assert.equal(activeCount, 1, 'Stop must cancel active real Native execution, not an already completed stream; inspect unexpectedCompletedStream in the receipt');
  const beforeStop = await executionSnapshot(backend, metricHeaders);
  assert.equal(beforeStop.processing, 1);
  assert(beforeStop.predicted > baseline.predicted && beforeStop.predicted - baseline.predicted < fixture.outputTokens, 'official Stop must interrupt actual token selection before the budget finishes');
  const cancelled = page.waitForResponse(response => response.url().startsWith(`${backend}/v1/stream?`) && response.request().method() === 'DELETE', { timeout: 10000 });
  await stop.click();
  assert.equal((await cancelled).status(), 204);
  await stop.waitFor({ state: 'hidden', timeout: 10000 });
  const deadline = Date.now() + 10000;
  while (await activeTurns()) { assert(Date.now() < deadline, 'cancelled Native execution did not release its worker'); await delay(25); }
  const replay = await fetch(`${backend}/v1/stream?conv_id=${encodeURIComponent(conversationId)}&from=0`, { headers: { Authorization: `Bearer ${key}` } });
  assert.equal(replay.status, 404, 'cancelled conversation replay must be discarded');
  const afterStop = await executionSnapshot(backend, metricHeaders);
  assert.equal(afterStop.processing, 0);
  assert(afterStop.predicted >= beforeStop.predicted && afterStop.predicted - baseline.predicted < fixture.outputTokens, 'actual cancelled selection must end below the full output budget');
  proof.actualSelectionAtStop = { requested: fixture.outputTokens, before: beforeStop.predicted - baseline.predicted, after: afterStop.predicted - baseline.predicted };
  assert(preflights.includes(200), 'Chrome must observe allowed independent-origin preflight');
  assert.equal(uiObservation.unknown, 0, 'static UI host must neither receive nor proxy API requests');
  assert.equal(uiObservation.dropped, 0, 'truncated observations cannot prove no-proxy behavior');
  assert(uiObservation.received > 0);
  assert.deepEqual(errors, []);
  if (process.argv[5]) await page.screenshot({ path: resolve(process.argv[5]), fullPage: true });
  assert.deepEqual(sourceState(), before);
  assert.equal(await fileHash(binary), binaryHash, 'server binary changed during browser acceptance');
  proof.status = 'passed';
  Object.assign(proof.assertions, { actualNativeActiveStop: true, cancelledReplay404: true, workerReleased: true, separateStaticHostWithoutApiProxy: true, allowedPreflight: true, browserErrors: errors });
  proof.staticUiObservation = { ...uiObservation };
  proof.preflightStatuses = preflights;
  proof.observedApiRequests = apiResponses.map(item => ({ path: new URL(item.url()).pathname, method: item.request().method(), status: item.status() }));
  await save();
  console.log(JSON.stringify({ status: proof.status, source: before.head, assertions: proof.assertions, receipt: receiptPath }));
}
try {
  await Promise.race([runScenario(), uiRequestFault]);
} catch (error) {
  proof.staticUiObservation = { ...uiObservation };
  proof.status = 'failed'; proof.error = error.message; proof.serverDiagnostics = diagnostics;
  await save();
  throw error;
} finally {
  if (child?.pid && child.exitCode === null && child.signalCode === null) {
    const exited = once(child, 'exit'); signalServer('SIGTERM');
    await Promise.race([exited, delay(5000, undefined, { ref: false })]);
    if (child.exitCode === null && child.signalCode === null) signalServer('SIGKILL');
    await exited;
  }
  if (browser) await browser.close();
  if (ui) { const closed = once(ui.server, 'close'); ui.server.close(); ui.server.closeAllConnections(); await closed; }
  if (fixture) await rm(fixture.directory, { recursive: true, force: true });
  process.off('SIGINT', sigint); process.off('SIGTERM', sigterm);
}
