import assert from 'node:assert/strict';
import { createServer } from 'node:http';
import { once } from 'node:events';
import { readFile } from 'node:fs/promises';
import test from 'node:test';
import { apiOrigin, assetRoot, serveOfficialUi } from './standalone-host.mjs';

async function close(server) {
  const closed = once(server, 'close');
  server.close();
  server.closeAllConnections();
  await closed;
}

test('static deployment accepts a trusted backend origin and rejects ambiguous configuration', () => {
  assert.equal(apiOrigin(' https://api.example/ '), 'https://api.example');
  for (const value of ['relative', 'file:///tmp/api', 'https://user:secret@api.example', 'https://api.example/prefix', 'https://api.example/?key=secret', 'https://api.example/#fragment']) {
    assert.throws(() => apiOrigin(value), /one trusted http\(s\) origin/);
  }
});

test('official static server delivers config.json without rewriting the upstream application', async () => {
  const ui = await serveOfficialUi({ backend: 'http://127.0.0.1:8080' });
  try {
    const config = await fetch(`${ui.origin}/config.json`);
    assert.equal(config.status, 200);
    assert.deepEqual(await config.json(), { server: 'http://127.0.0.1:8080' });
    assert.match(config.headers.get('cache-control'), /no-cache/);
    assert.equal(await (await fetch(ui.origin)).text(), await readFile(`${assetRoot}/index.html`, 'utf8'));
    assert.equal((await fetch(`${ui.origin}/nxrt-api-origin.js`)).status, 404);
    assert.deepEqual(JSON.parse(await readFile(`${assetRoot}/config.json`, 'utf8')), {});
  } finally { await close(ui.server); }
});

test('static API and tool requests are rejected without contacting the configured backend', async () => {
  let backendRequests = 0;
  const backend = createServer((_req, res) => { backendRequests++; res.end('unexpected forwarded request'); });
  backend.listen(0, '127.0.0.1');
  await once(backend, 'listening');
  const observed = [];
  const ui = await serveOfficialUi({ backend: `http://127.0.0.1:${backend.address().port}`, onRequest: request => observed.push(request) });
  try {
    for (const path of ['/props', '/tools', '/cors-proxy', '/unknown']) assert.equal((await fetch(ui.origin + path)).status, 404);
    assert.equal((await fetch(`${ui.origin}/v1/chat/completions`, { method: 'POST', body: '{}' })).status, 405);
    assert.equal((await fetch(`${ui.origin}/tools`, { method: 'POST', body: '{}' })).status, 405);
    assert.equal(backendRequests, 0, 'the static host must never proxy inference or tools');
    assert.equal(observed.length, 6);
    assert(observed.every(request => request.asset === false));
  } finally { await close(ui.server); await close(backend); }
});
