#!/usr/bin/env node
// Official multi-file chooser → ordered multiple images plus audio → Native decoding.
// Usage: node scripts/test_llama_image_batch_ui.mjs PLAYWRIGHT CLI RECEIPT.json [SCREENSHOT_PREFIX]
import assert from 'node:assert/strict';
import { spawn, execFileSync } from 'node:child_process';
import { once } from 'node:events';
import { readFile, writeFile, mkdir, realpath } from 'node:fs/promises';
import { resolve, dirname, relative, isAbsolute } from 'node:path';
import { pathToFileURL } from 'node:url';
import { createHash } from 'node:crypto';
import { setTimeout as delay } from 'node:timers/promises';
import { unusedPort, waitForServer, executionSnapshot } from './test_llama_chat.mjs';

const root = process.cwd();
const binary = await realpath(resolve(process.argv[3] ?? 'target/debug/onnx-genai'));
assert(process.argv[4], 'Pass an external receipt path after the Playwright module and CLI binary');
const receiptPath = resolve(process.argv[4]);
for (const output of [receiptPath, ...(process.argv[5] ? [resolve(process.argv[5])] : [])]) {
  const path = relative(root, output);
  assert(path.startsWith('..') || isAbsolute(path), 'Keep receipts and screenshots outside the source checkout');
}
const { chromium } = await import(pathToFileURL(resolve(process.argv[2])).href);
const hash = bytes => createHash('sha256').update(bytes).digest('hex');
const git = (...args) => execFileSync('git', args, { cwd: root, encoding: 'utf8' }).trim();
assert.equal(git('status', '--porcelain'), '', 'Require a clean frozen source checkout');
const source = { head: git('rev-parse', 'HEAD'), tree: git('rev-parse', 'HEAD^{tree}') };
const fixture = resolve('tests/fixtures/onnx_genai_workflows/image_batch_decoder');
const proof = { status: 'running', source, binary: { path: binary, sha256: hash(await readFile(binary)) }, fixture: {}, cases: [] };
for (const name of ['model.onnx.textproto', 'inference_metadata.yaml', 'tokenizer.json', 'tokenizer_config.json', 'transcription_config.json', 'policies/kv_initializer.onnx.textproto', 'policies/sequence_inputs.onnx.textproto']) proof.fixture[name] = hash(await readFile(resolve(fixture, name)));
const assets = resolve('crates/onnx-genai-server/vendor/llama-chat');
const manifest = JSON.parse(await readFile(resolve(assets, 'SHA256SUMS.json'), 'utf8'));
for (const [name, expected] of Object.entries(manifest)) assert.equal(hash(await readFile(resolve(assets, 'assets', name))), expected, `official asset changed: ${name}`);
proof.officialUi = JSON.parse(await readFile(resolve(assets, 'PROVENANCE.json'), 'utf8'));
async function save() { await mkdir(dirname(receiptPath), { recursive: true }); await writeFile(receiptPath, JSON.stringify(proof, null, 2) + '\n'); }
function silenceWav() {
  const pcm = Buffer.alloc(512 * 2);
  const header = Buffer.alloc(44);
  header.write('RIFF', 0); header.writeUInt32LE(36 + pcm.length, 4); header.write('WAVEfmt ', 8);
  header.writeUInt32LE(16, 16); header.writeUInt16LE(1, 20); header.writeUInt16LE(1, 22);
  header.writeUInt32LE(16000, 24); header.writeUInt32LE(32000, 28); header.writeUInt16LE(2, 32); header.writeUInt16LE(16, 34);
  header.write('data', 36); header.writeUInt32LE(pcm.length, 40);
  return Buffer.concat([header, pcm]);
}
const black = await readFile('tests/fixtures/onnx_genai_workflows/decision_images/black.png');
const white = await readFile('tests/fixtures/onnx_genai_workflows/decision_images/white.png');
const mp3 = await readFile('tests/fixtures/audio/stereo-tone.mp3');
const vocabulary = JSON.parse(await readFile(resolve(fixture, 'tokenizer.json'), 'utf8')).model.vocab;
function fixtureToken(id) {
  const matches = Object.entries(vocabulary).filter(([, value]) => value === id);
  assert.equal(matches.length, 1, `fixture must uniquely spell token id ${id}`);
  return matches[0][0];
}
const cases = [
  { name: 'black-white-silence.wav', preview: 'black-white-silence.wav', mime: 'audio/wav', format: 'wav', bytes: silenceWav(), images: [black, white], expected: fixtureToken(6) },
  { name: 'white-black-silence.wav', preview: 'white-black-silence.wav', mime: 'audio/wav', format: 'wav', bytes: silenceWav(), images: [white, black], expected: fixtureToken(5) },
  { name: 'black-black-silence.wav', preview: 'black-black-silence.wav', mime: 'audio/wav', format: 'wav', bytes: silenceWav(), images: [black, black], expected: fixtureToken(4) },
  { name: 'white-white-silence.wav', preview: 'white-white-silence.wav', mime: 'audio/wav', format: 'wav', bytes: silenceWav(), images: [white, white], expected: fixtureToken(7) },
  { name: 'black-white-signal.mp3', preview: 'black-white-signal.mp3', mime: 'audio/mpeg', format: 'mp3', bytes: mp3, images: [black, white], expected: fixtureToken(14) }
];
const port = await unusedPort();
const origin = `http://127.0.0.1:${port}`;
let diagnostics = '';
let browser;
let startupError;
const env = { ...process.env };
for (const name of Object.keys(env)) if (name.startsWith('LLAMA_ARG_CORS_') || ['LLAMA_API_KEY', 'LLAMA_ARG_API_KEY_FILE', 'LLAMA_ARG_NO_CORS_CREDENTIALS'].includes(name)) delete env[name];
const child = spawn(binary, ['serve', fixture, '--backend', 'native', '--device', 'cpu', '--parallel', '1', '--addr', `127.0.0.1:${port}`, '--model-id', 'official-mixed-ui', '--max-output-tokens', '4', '--reasoning-budget', '0', '--metrics'], { env, stdio: ['ignore', 'pipe', 'pipe'] });
child.on('error', error => { startupError = error; });
for (const stream of [child.stdout, child.stderr]) stream.on('data', bytes => { diagnostics = (diagnostics + bytes).slice(-32000); });
await save();
try {
  await waitForServer(origin, child, () => `${startupError ?? ''}\n${diagnostics}`);
  browser = await chromium.launch({ channel: 'chrome', headless: true });
  for (const item of cases) {
    const context = await browser.newContext({ viewport: { width: 1360, height: 900 } });
    const page = await context.newPage();
    const errors = [];
    page.on('pageerror', error => errors.push(error.message));
    try {
      const propsPromise = page.waitForResponse(response => new URL(response.url()).pathname === '/props' && response.ok());
      await page.goto(origin, { waitUntil: 'networkidle' });
      const props = await (await propsPromise).json();
      assert.equal(props.modalities.audio, true, 'real properties must advertise the audio input');
      assert.equal(props.modalities.vision, true, 'real properties must advertise the image input');
      await page.getByRole('button', { name: 'Add files or prompts', exact: true }).click();
      const chooserPromise = page.waitForEvent('filechooser');
      await page.getByRole('menuitem', { name: /^Add files/ }).click();
      const chooser = await chooserPromise;
      const accept = await chooser.element().getAttribute('accept');
      assert(accept == null || accept.trim() === '' || accept === '*/*' || /audio|wav|mp3/i.test(accept), `the actual file picker must allow audio: ${accept}`);
      assert(chooser.isMultiple(), 'official chooser must admit the mixed file selection');
      await chooser.setFiles([...item.images.map((buffer, index) => ({ name: `scene-${index}.png`, mimeType: 'image/png', buffer })), { name: item.name, mimeType: item.mime, buffer: item.bytes }]);
      await page.getByText(item.preview, { exact: true }).first().waitFor({ state: 'visible', timeout: 30000 });
      const baseline = await executionSnapshot(origin);
      assert.equal(baseline.processing, 0);
      const completion = page.waitForResponse(response => new URL(response.url()).pathname === '/v1/chat/completions' && response.request().method() === 'POST');
      await page.getByRole('button', { name: 'Send', exact: true }).click();
      const response = await completion;
      const payload = response.request().postDataJSON();
      const parts = payload.messages.flatMap(message => Array.isArray(message.content) ? message.content : []).filter(part => part.type === 'input_audio');
      assert.equal(parts.length, 1, 'one recording in the mixed file selection must become one real input_audio content part');
      const imageParts = payload.messages.flatMap(message => Array.isArray(message.content) ? message.content : []).filter(part => part.type === 'image_url');
      assert.equal(imageParts.length, item.images.length, 'all ordered image files must reach the actual completion request');
      const imageBytes = imageParts.map((part, index) => {
        assert(part.image_url.url.startsWith('data:image/png;base64,'));
        const bytes = Buffer.from(part.image_url.url.split(',')[1], 'base64');
        assert(bytes.equals(item.images[index]), `image ${index}: original bytes and chooser order must reach the backend unchanged`);
        return bytes;
      });
      assert.equal(parts[0].input_audio.format, item.format);
      const encoded = Buffer.from(parts[0].input_audio.data, 'base64');
      assert(encoded.equals(item.bytes), 'original WAV/MP3 bytes must reach the actual mixed-media backend unchanged');
      assert(!payload.tools?.length, 'mixed-media model must not receive undeclared browser tools');
      assert(!payload.logit_bias || Object.keys(payload.logit_bias).length === 0, 'model-selected output must not be forced with a test bias');
      await response.finished();
      const wire = await response.text();
      assert.equal(response.status(), 200, wire);
      assert.equal(wire.split('\n').filter(line => line === 'data: [DONE]').length, 1, wire);
      const events = wire.split('\n').filter(line => line.startsWith('data: ') && line !== 'data: [DONE]').map(line => JSON.parse(line.slice(6)));
      assert(events.every(event => !event.error), wire);
      const content = events.flatMap(event => event.choices ?? []).map(choice => choice.delta?.content ?? '').join('').trim();
      assert(content && content.split(/\s+/).every(word => word === item.expected), `${item.name}: independent image and audio must drive actual visible content: ${wire}`);
      await page.getByRole('button', { name: 'Stop', exact: true }).waitFor({ state: 'hidden' });
      const assistant = page.getByLabel('Assistant message with actions', { exact: true }).last();
      await assistant.waitFor({ state: 'visible' });
      assert((await assistant.innerText()).includes(content), 'official application must render the actual mixed-media-conditioned SSE content');
      const final = await executionSnapshot(origin);
      assert.equal(final.processing, 0);
      assert.equal(final.predicted - baseline.predicted, 4, 'the real decoder must execute the configured four-token budget');
      assert.deepEqual(errors, [], 'browser runtime errors');
      if (process.argv[5]) await page.screenshot({ path: `${resolve(process.argv[5])}-${item.name}.png`, fullPage: true });
      proof.cases.push({ file: item.name, inputSha256: hash(item.bytes), imageInputSha256: item.images.map(hash), imageWireSha256: imageBytes.map(hash), wireFormat: parts[0].input_audio.format, wireSha256: hash(encoded), originalBytes: true, expected: item.expected, content, actualSelectedTokens: final.predicted - baseline.predicted, filePickerAccept: accept, browserErrors: errors });
      await save();
    } catch (error) {
      proof.failurePage = { url: page.url(), body: (await page.locator('body').innerText()).slice(0, 5000), errors };
      throw error;
    } finally { await context.close(); }
  }
  assert.equal(git('status', '--porcelain'), '');
  assert.equal(git('rev-parse', 'HEAD'), source.head);
  assert.equal(hash(await readFile(binary)), proof.binary.sha256, 'binary changed during browser acceptance');
  proof.status = 'passed'; await save(); console.log(JSON.stringify({ status: proof.status, source: source.head, cases: proof.cases }));
} catch (error) {
  proof.status = 'failed'; proof.error = error.message; proof.serverDiagnostics = diagnostics; await save(); throw error;
} finally {
  if (browser) await browser.close();
  if (child.pid && child.exitCode === null && child.signalCode === null) {
    const exited = once(child, 'exit'); child.kill('SIGTERM');
    await Promise.race([exited, delay(5000, undefined, { ref: false })]);
    if (child.exitCode === null && child.signalCode === null) child.kill('SIGKILL');
    await exited;
  }
}
