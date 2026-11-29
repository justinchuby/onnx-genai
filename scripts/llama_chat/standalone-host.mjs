#!/usr/bin/env node
// Deploy the pinned official assets separately; API requests go browser→backend, never through this host.
import { createChatServer } from '../../crates/onnx-genai-server/vendor/llama-chat/cli/server.mjs';
import { readFile } from 'node:fs/promises';
import { resolve, dirname } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { once } from 'node:events';
export const assetRoot = resolve(dirname(fileURLToPath(import.meta.url)), '../../crates/onnx-genai-server/vendor/llama-chat/assets');
export function apiOrigin(value) {
  const help = 'API origin must be one trusted http(s) origin without userinfo, path prefix, query or fragment; configure keys in the official application login';
  try {
    value = value.trim();
    const url = new URL(value);
    const authority = value.match(/^[a-z][a-z0-9+.-]*:\/\/([^/?#]*)/i)?.[1];
    const suffix = authority === undefined ? null : value.slice(value.indexOf('://') + 3 + authority.length);
    if (!['http:', 'https:'].includes(url.protocol) || !authority || authority.includes('@') || !['', '/'].includes(suffix) || url.pathname !== '/' || value.includes('?') || value.includes('#')) throw new Error(help);
    return url.origin;
  } catch (cause) { throw new Error(help, { cause }); }
}
export async function serveOfficialUi({ backend, host = '127.0.0.1', port = 0, root = assetRoot, onRequest }) {
  const origin = apiOrigin(backend);
  const manifest = JSON.parse(await readFile(resolve(root, '../SHA256SUMS.json'), 'utf8'));
  if (!Object.hasOwn(manifest, 'config.json')) throw new Error('Official assets lack config.json; regenerate them with scripts/update_llama_chat.py');
  const server = createChatServer({ distDir: root, server: origin });
  if (onRequest) server.prependListener('request', req => {
    const path = new URL(req.url, 'http://localhost').pathname;
    const name = path === '/' ? 'index.html' : path.slice(1);
    onRequest({ method: req.method, path, asset: Object.hasOwn(manifest, name) });
  });
  server.listen(port, host);
  await once(server, 'listening');
  return { server, origin: `http://${host}:${server.address().port}` };
}
if (process.argv[1] && import.meta.url === pathToFileURL(resolve(process.argv[1])).href) {
  if (!process.argv[2]) throw new Error('Usage: node scripts/llama_chat/standalone-host.mjs https://trusted-api.example [port]; configure matching nxrt --cors-origins and use the official UI API-key login');
  const ui = await serveOfficialUi({ backend: process.argv[2], port: Number(process.argv[3] ?? 8081) });
  console.log(`Official Llama Chat: ${ui.origin}; browser API origin: ${apiOrigin(process.argv[2])}; official config.json transport, no API proxy or runtime tool execution`);
}
