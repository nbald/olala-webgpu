import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import { once } from 'node:events';
import { createServer } from 'node:http';
import { mkdtemp, readFile, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

export async function inBrowser(
  scenario,
  publicBase = '',
  browserFlags = ['--headless', '--disable-gpu'],
) {
  const profile = await mkdtemp(join(tmpdir(), 'olala-storage-'));
  const completed = Promise.withResolvers();
  const page = `<script type="module">(${scenario.toString()})().then(value=>{if(value.next)location.replace('?visit='+value.next);else return fetch('/result',{method:'POST',body:JSON.stringify(value)})},error=>fetch('/result',{method:'POST',body:JSON.stringify({error:error.stack??String(error)})}));</script>`;
  const server = createServer(async (req, res) => {
    if (req.url === '/empty.html') {
      res.setHeader('Content-Type', 'text/html');
      res.end('<!doctype html><title>Storage peer</title>');
    } else if (req.url === '/public-test-base') {
      res.setHeader('Content-Type', 'application/json');
      res.end(JSON.stringify(publicBase));
    } else if (req.url === '/stream-test-weights') {
      const total = 6 * 1024 ** 2 + 37;
      const range = /^bytes=(\d+)-(\d+)$/.exec(req.headers.range || '');
      const [start, end] = range ? range.slice(1).map(Number) : [];
      if (!range || start > end || end >= total) {
        res.writeHead(416).end();
        return;
      }
      res.writeHead(206, {
        'Content-Type': 'application/octet-stream',
        'Content-Length': end - start + 1,
        'Content-Range': `bytes ${start}-${end}/${total}`,
      });
      const chunk = Buffer.alloc(64 * 1024);
      for (let i = 0; i < chunk.length; i++) chunk[i] = (start + i) % 256;
      for (let at = start; at <= end; at += chunk.length)
        res.write(chunk.subarray(0, Math.min(chunk.length, end - at + 1)));
      res.end();
    } else if (req.url === '/result') {
      const body = [];
      for await (const chunk of req) body.push(chunk);
      res.end();
      completed.resolve(JSON.parse(Buffer.concat(body).toString()));
    } else if (
      [
        '/hf-model.js',
        '/hf-quant.js',
        '/memory-budget.js',
        '/adapter.js',
        '/memory-probe.js',
        '/memory-probe-worker.js',
        '/hf-storage.js',
        '/hf-range.js',
        '/hf-stage.js',
        '/hf-opfs.js',
        '/hf-opfs-worker.js',
        '/hf-opfs-coverage.js',
        '/hf-coverage.js',
        '/model-origin.js',
      ].includes(req.url)
    ) {
      res.setHeader('Content-Type', 'text/javascript');
      res.end(await readFile(new URL('..' + req.url, import.meta.url)));
    } else {
      res.setHeader('Content-Type', 'text/html');
      res.end(page);
    }
  });
  server.listen(0, '127.0.0.1');
  await once(server, 'listening');
  const browser = spawn(
    process.env.CHROMIUM ?? 'chromium',
    [
      ...browserFlags,
      `--user-data-dir=${profile}`,
      '--no-first-run',
      '--no-default-browser-check',
      `http://127.0.0.1:${server.address().port}/`,
    ],
    { stdio: 'ignore' },
  );
  const closed = once(browser, 'close');
  const timer = setTimeout(
    () => completed.reject(Error('Timeout waiting for Chromium storage tests')),
    45000,
  );
  try {
    const outcome = await Promise.race([
      completed.promise,
      closed.then(([code]) => {
        throw Error('Chromium exited ' + code);
      }),
    ]);
    assert.equal(outcome.error, undefined, outcome.error);
    assert.equal(outcome.success, true);
  } finally {
    clearTimeout(timer);
    browser.kill('SIGTERM');
    await closed;
    server.closeAllConnections();
    server.close();
    await rm(profile, { recursive: true, force: true, maxRetries: 3 });
  }
}
