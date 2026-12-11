import assert from 'node:assert/strict';
import test from 'node:test';
import { HubFile, WeightSourceRouter } from '../hf-range.js';
import { modelObjectURL } from '../model-origin.js';

const url = `https://huggingface.co/OVHaiLLM/test/resolve/${'a'.repeat(40)}/weights`;
const unavailableHEAD = new Response(null, { status: 405 });
function partial(bytes, span) {
  const headers = span ? { 'Content-Range': span } : {};
  return new Response(Uint8Array.from(bytes), { status: 206, headers });
}

const q4 =
  'https://huggingface.co/OVHaiLLM/Olala-v1.0-mini-7A1B-MLX/resolve/9878ae6397873e31547cde7e6daef5e7e3eb381b/q4e8/';
const bucket = 'https://s3.gra.io.cloud.ovh.net/demo';

test('combines disk and HTTP bytes in file order, including subranges of stored fragments', async (t) => {
  const blob = new Blob([Uint8Array.of(90, 11, 12, 91, 15, 16, 92)]);
  const parts = [
    { start: 10, size: 2, blob, offset: 1 },
    { start: 12, size: 2 },
    { start: 14, size: 2, blob, offset: 4 },
  ];
  const transfers = [],
    stats = {};
  const file = new HubFile(url, 100, (type, n) => transfers.push([type, n]));
  t.mock.method(file, 'networkRead', async (start, size) => {
    assert.deepEqual([start, size], [12, 2]);
    return Uint8Array.of(13, 14).buffer;
  });
  const coverage = () => Promise.resolve({ parts, epoch: null });
  const bytes = await file.readCovered(10, 6, undefined, stats, coverage);
  assert.deepEqual([...new Uint8Array(bytes)], [11, 12, 13, 14, 15, 16]);
  assert.deepEqual(stats, { originHits: 1, originMisses: 1, hubBytes: 2 });
  assert.deepEqual(transfers, [
    ['disk', 2],
    ['disk', 2],
  ]);
  const single = () => Promise.resolve({ parts: [parts[0]], epoch: null });
  const subrange = await file.readCovered(10, 2, undefined, {}, single);
  assert.deepEqual([...new Uint8Array(subrange)], [11, 12]);
});

test('cancelling a fragmented disk read stops before its next network gap', async () => {
  const controller = new AbortController();
  const file = new HubFile(url, 100, () => controller.abort());
  file.networkRead = () => assert.fail('network read after abort');
  const coverage = async () => ({
    parts: [
      { start: 0, size: 1, blob: new Blob([Uint8Array.of(7)]), offset: 0 },
      { start: 1, size: 1 },
    ],
    epoch: null,
  });
  await assert.rejects(
    file.readCovered(0, 2, controller.signal, {}, coverage),
    { name: 'AbortError' },
  );
});

test('aborting the final cache fragment releases the caller during the disk read', async () => {
  const controller = new AbortController();
  const started = Promise.withResolvers(), finished = Promise.withResolvers();
  const blob = new Blob(['ab']);
  blob.arrayBuffer = () => {
    started.resolve();
    return finished.promise;
  };
  const file = new HubFile(url, 2, () => assert.fail('transfer counted after abort'));
  const getParts = async () => ({ parts: [{ start: 0, size: 2, blob }], epoch: null });
  const read = file.readCovered(0, 2, controller.signal, {}, getParts);
  await started.promise;
  controller.abort();
  await assert.rejects(read, { name: 'AbortError' });
  finished.resolve(new ArrayBuffer(2));
});

test('the public bucket serves the pinned Q4 pair, preserving cache keys and validating Range', async (t) => {
  const calls = [];
  t.mock.method(globalThis, 'fetch', async (target, init) => {
    assert.equal(init.method ?? 'GET', 'GET');
    assert.equal(init.credentials, 'omit');
    assert.equal(init.redirect, 'error');
    assert.equal(new URL(target).search, '');
    calls.push([target, init.headers.Range]);
    return partial(
      [13, 14],
      init.headers.Range.replace('=', ' ') +
        (target.endsWith('.json') ? '/2' : '/20'),
    );
  });
  const router = new WeightSourceRouter();
  router.setMode('ovh');
  for (const [name, total, start] of [
    ['model.safetensors', 20, 12],
    ['tokenizer.json', 2, 0],
  ]) {
    const file = new HubFile(q4 + name, total, undefined, bucket + '/', router);
    assert.equal(file.url, q4 + name);
    assert.deepEqual([...new Uint8Array(await file.read(start, 2))], [13, 14]);
  }
  assert.deepEqual(calls, [
    [bucket + new URL(q4).pathname + 'model.safetensors', 'bytes=12-13'],
    [bucket + new URL(q4).pathname + 'tokenizer.json', 'bytes=0-1'],
  ]);
  const bf16 =
    'https://huggingface.co/OVHaiLLM/Olala-v1.0-mini-7A1B/resolve/b40f8165ee2254c18601220e19842600c6d91794/model.safetensors';
  assert.equal(new HubFile(bf16, 20, undefined, bucket).objectURL, null);
  assert.equal(modelObjectURL(q4 + 'other-file', bucket), null);
  assert.equal(
    modelObjectURL(
      q4.replace('9878ae63', 'abcd0123') + 'model.safetensors',
      bucket,
    ),
    null,
  );
  assert.equal(modelObjectURL(q4 + 'model.safetensors', ''), null);
});

test('rejects private or signed bucket URLs and retries a rejected mirrored range on the Hub', async (t) => {
  const canonical = q4 + 'model.safetensors';
  for (const base of [
    'http://cdn.example.com',
    bucket + '?sig=abc',
    bucket + '#private',
    'https://user:pw@cdn.example.com',
    'https://localhost:443',
    'https://192.168.1.1/bucket',
    'https://[::1]/bucket',
    'https://test.internal/',
  ])
    assert.throws(
      () => new HubFile(canonical, 20, undefined, base),
      /invalide/,
    );
  const calls = [],
    router = new WeightSourceRouter();
  router.setMode('ovh');
  t.mock.method(globalThis, 'fetch', async (target, init) => {
    calls.push([target, init.method ?? 'GET', init.headers?.Range]);
    if (target.startsWith(bucket)) return new Response(null, { status: 403 });
    if (init.method === 'HEAD') return unavailableHEAD;
    return partial([42], 'bytes 0-0/20');
  });
  const file = new HubFile(canonical, 20, undefined, bucket, router);
  assert.deepEqual([...new Uint8Array(await file.read(0, 1))], [42]);
  assert.deepEqual(calls, [
    [bucket + new URL(canonical).pathname, 'GET', 'bytes=0-0'],
    [canonical + '?download=true', 'HEAD', undefined],
    [canonical + '?slice=0-0', 'GET', 'bytes=0-0'],
  ]);
  assert.equal(router.status().ovh.failed, 1);
  assert.equal(router.status().hf.reads, 1);
  assert.equal(router.status().hf.bytes, 1);
});

test('overlapping reads inspect coverage after the earlier write; independent ranges run concurrently', async () => {
  const file = new HubFile(url, 100);
  const entered = [];
  const gate = Promise.withResolvers();
  file.readCovered = async (start, size) => {
    entered.push(start);
    if (start === 0) await gate.promise;
    return new ArrayBuffer(size);
  };
  const first = file.read(0, 5);
  const overlap = file.read(2, 6);
  const disjoint = file.read(10, 5);
  await disjoint;
  assert.deepEqual(entered, [0, 10]);
  gate.resolve();
  await Promise.all([first, overlap]);
  assert.deepEqual(entered, [0, 10, 2]);
  assert.equal(file.reads.size, 0);
});

test('aborting an overlapping waiter leaves the first reader active', async () => {
  const file = new HubFile(url, 100);
  const entered = [];
  const gate = Promise.withResolvers();
  file.readCovered = async (start, size) => {
    entered.push(start);
    await gate.promise;
    return new ArrayBuffer(size);
  };
  const first = file.read(0, 5);
  const controller = new AbortController();
  const overlap = file.read(2, 4, controller.signal);
  controller.abort();
  await assert.rejects(overlap, { name: 'AbortError' });
  assert.equal(file.reads.size, 1);
  gate.resolve();
  assert.equal((await first).byteLength, 5);
  assert.deepEqual(entered, [0]);
  assert.equal(file.reads.size, 0);
});

test('share one unrestricted HEAD and reuse its signed destination across different ranges', async (t) => {
  const file = new HubFile(url, 100),
    calls = [],
    stats = {};
  const cdn = 'https://us.aws.cdn.hf.co/test';
  t.mock.method(globalThis, 'fetch', async (target, init) => {
    assert.equal(init.credentials, 'omit');
    calls.push([target, init]);
    if (init.method === 'HEAD')
      return {
        ok: true,
        redirected: true,
        url: cdn,
        headers: new Headers({ 'Content-Length': '100' }),
      };
    const span = init.headers.Range.replace('=', ' ');
    return partial([1, 2], span + '/100');
  });
  const buffers = await Promise.all([
    file.read(2, 2, null, stats),
    file.read(6, 2, null, stats),
  ]);
  assert.deepEqual(
    buffers.map((b) => [...new Uint8Array(b)]),
    [
      [1, 2],
      [1, 2],
    ],
  );
  assert.deepEqual(
    calls.map(([u]) => u),
    [url + '?download=true', cdn, cdn],
  );
  assert.deepEqual(stats, { originMisses: 2, hubBytes: 4 });
});

test('fall back to a range-specific Hub redirect if the signed CDN rejects a request', async (t) => {
  const file = new HubFile(url, 10),
    calls = [];
  const cdn = 'https://us.aws.cdn.hf.co/test';
  t.mock.method(globalThis, 'fetch', async (target, options) => {
    calls.push(target);
    if (options.method === 'HEAD')
      return { ok: true, redirected: true, url: cdn, headers: new Headers() };
    if (target === cdn) return new Response(null, { status: 403 });
    return partial([255], null); // Content-Range can be hidden by CORS.
  });
  assert.deepEqual([...new Uint8Array(await file.read(7, 1))], [255]);
  await file.read(8, 1);
  assert.deepEqual(calls, [
    url + '?download=true',
    cdn,
    url + '?slice=7-7',
    url + '?slice=8-8',
  ]);
});

test('cancel an ignored Range before reading any body, and reject a wrong range or total', async (t) => {
  const file = new HubFile(url, 87);
  let cancels = 0;
  const cancelled = {
    cancel: () => cancels++,
    getReader: () => assert.fail('read an unverified body'),
  };
  const responses = [
    { status: 200, headers: new Headers(), body: cancelled },
    {
      status: 206,
      headers: new Headers({ 'Content-Range': 'bytes 0-7/88' }),
      body: cancelled,
    },
    {
      status: 206,
      headers: new Headers({ 'Content-Range': 'bytes 1-8/87' }),
      body: cancelled,
    },
  ];
  t.mock.method(globalThis, 'fetch', async (_u, init) =>
    init.method === 'HEAD' ? unavailableHEAD : responses.shift(),
  );
  for (let i = 0; i < 3; i++)
    await assert.rejects(file.read(0, 8), /HTTP 200|incorrecte/);
  assert.equal(cancels, 3);
});

test('bound actual bytes even when HTTP length and range are hidden', async (t) => {
  const file = new HubFile(url, 10);
  t.mock.method(globalThis, 'fetch', async (_u, init) =>
    init.method === 'HEAD' ? unavailableHEAD : partial([1, 2, 3], null),
  );
  await assert.rejects(file.read(3, 2), /dépasse/);
});

test('retry transient failures and reject truncated bodies after a bounded number of reads', async (t) => {
  const file = new HubFile(url, 10);
  let gets = 0;
  t.mock.method(globalThis, 'fetch', async (_u, init) => {
    if (init.method === 'HEAD') return unavailableHEAD;
    gets++;
    return gets === 1
      ? new Response(null, { status: 503 })
      : partial([4], null);
  });
  await assert.rejects(file.read(1, 2), /incomplète/);
  assert.equal(gets, 3);
});

test('support an entire small compressed file whose decoded size is pinned', async (t) => {
  const file = new HubFile(url, 4);
  t.mock.method(globalThis, 'fetch', async (u, init) => {
    assert.equal(u, url);
    assert.deepEqual(init.headers, {});
    return new Response(Uint8Array.from([1, 2, 3, 4]), {
      headers: { 'Content-Length': '24' },
    });
  });
  assert.deepEqual([...new Uint8Array(await file.read(0, 4))], [1, 2, 3, 4]);
});

test('invalid URLs, oversize and out-of-file spans never issue requests', async (t) => {
  t.mock.method(globalThis, 'fetch', assert.fail);
  for (const u of [
    url.replace('https:', 'http:'),
    url.replace(/a{40}/, 'main'),
    url.replace('huggingface.co', 'foo.invalid'),
  ]) {
    assert.throws(() => new HubFile(u, 10), /invalide/);
  }
  const file = new HubFile(url, 4868688892);
  for (const [start, size] of [
    [0, 0],
    [-1, 1],
    [Number.MAX_SAFE_INTEGER, 2],
    [0, 4868688892],
  ]) {
    await assert.rejects(file.read(start, size), /invalide/);
  }
});

test('cancellation during the shared HEAD releases the caller without opening a GET', async (t) => {
  const file = new HubFile(url, 10),
    controller = new AbortController();
  let announce;
  const headStarted = new Promise((resolve) => {
    announce = resolve;
  });
  t.mock.method(globalThis, 'fetch', async (_url, options) => {
    assert.equal(options.method, 'HEAD');
    announce();
    return new Promise(() => {});
  });
  const pending = file.read(0, 1, controller.signal);
  await headStarted;
  controller.abort();
  await assert.rejects(pending, { name: 'AbortError' });
  await assert.rejects(file.read(0, 1, controller.signal), {
    name: 'AbortError',
  });
});

test('both mirrors contribute distinct half ranges of the same large read', async (t) => {
  const router = new WeightSourceRouter();
  router.setMode('both');
  const total = 3 * 1024 ** 2,
    split = total / 2;
  const calls = [];
  t.mock.method(globalThis, 'fetch', async (url, init) => {
    if (init.method === 'HEAD') return unavailableHEAD;
    const source = url.startsWith(bucket) ? 'ovh' : 'hf';
    const [start, end] = init.headers.Range.slice(6).split('-').map(Number);
    calls.push([source, start, end]);
    return new Response(
      new Uint8Array(end - start + 1).fill(source === 'hf' ? 2 : 1),
      {
        status: 206,
        headers: { 'Content-Range': `bytes ${start}-${end}/${total}` },
      },
    );
  });
  const file = new HubFile(
    q4 + 'model.safetensors',
    total,
    undefined,
    bucket,
    router,
  );
  const bytes = new Uint8Array(await file.read(0, total));
  assert.equal(bytes.length, total);
  assert.deepEqual(
    [bytes[0], bytes[split - 1], bytes[split], bytes[total - 1]],
    [1, 1, 2, 2],
  );
  assert.deepEqual(calls, [
    ['ovh', 0, split - 1],
    ['hf', split, total - 1],
  ]);
  assert.equal(router.status().hf.bytes, split);
  assert.equal(router.status().ovh.bytes, split);
});

test('auto learns latency and throughput from useful reads without duplicating them', async (t) => {
  const router = new WeightSourceRouter(),
    calls = [];
  let clock = 1000;
  t.mock.method(performance, 'now', () => clock);
  t.mock.method(globalThis, 'fetch', async (url, init) => {
    if (init.method === 'HEAD') return unavailableHEAD;
    const id = url.startsWith(bucket) ? 'ovh' : 'hf';
    calls.push(id);
    const [start, end] = init.headers.Range.slice(6).split('-').map(Number);
    const data = new Uint8Array(end - start + 1);
    clock += id === 'ovh' ? 80 : 10;
    let done = false;
    return {
      status: 206,
      headers: new Headers(),
      body: {
        getReader: () => ({
          read: async () => {
            if (done) return { done: true };
            done = true;
            clock += id === 'ovh' ? 5 : 100;
            return { done: false, value: data };
          },
          releaseLock() {},
        }),
      },
    };
  });
  const file = new HubFile(
    q4 + 'model.safetensors',
    16 * 1024 ** 2,
    undefined,
    bucket,
    router,
  );
  await file.read(0, 1024 ** 2);
  await file.read(1024 ** 2, 1024 ** 2);
  assert.equal(router.choose(file.sources, 10), 'hf');
  assert.equal(router.choose(file.sources, 8 * 1024 ** 2), 'ovh');
  assert.deepEqual(calls, ['ovh', 'hf']);
});

test('bucket-only published experts never fall back to a nonexistent Hub pack', async (t) => {
  const pack =
    'https://huggingface.co/OVHaiLLM/Olala-v1.0-mini-7A1B/resolve/b40f8165ee2254c18601220e19842600c6d91794/q8-g64-v1/0-3.pack';
  const router = new WeightSourceRouter();
  router.setMode('hf');
  const calls = [];
  t.mock.method(globalThis, 'fetch', async (url) => {
    calls.push(url);
    return new Response(null, { status: 404 });
  });
  const file = new HubFile(pack, 20, undefined, bucket, router);
  await assert.rejects(file.read(0, 10), /OVHcloud S3 · HTTP 404/);
  assert.deepEqual(calls, [bucket + new URL(pack).pathname]);
});

test('a concurrent reader reuses a complete in-flight interval even without IndexedDB', async () => {
  const file = new HubFile(url, 10);
  const bytes = Uint8Array.of(20, 21, 22, 23);
  const gate = Promise.withResolvers();
  let calls = 0;
  file.readCovered = async () => {
    calls++;
    await gate.promise;
    return bytes.buffer;
  };
  const owner = file.read(3, 4),
    subset = file.read(4, 2);
  gate.resolve();
  assert.deepEqual([...new Uint8Array(await subset)], [21, 22]);
  assert.deepEqual([...new Uint8Array(await owner)], [...bytes]);
  assert.equal(calls, 1);
});

test('both mode sends small consecutive intervals to each mirror without duplicating a GET', async (t) => {
  const router = new WeightSourceRouter();
  router.setMode('both');
  const calls = [];
  t.mock.method(globalThis, 'fetch', async (target, opts) => {
    if (opts.method === 'HEAD') return unavailableHEAD;
    calls.push([new URL(target).hostname, opts.headers.Range]);
    return partial([7], opts.headers.Range.replace('=', ' ') + '/20');
  });
  const file = new HubFile(
    q4 + 'model.safetensors',
    20,
    undefined,
    bucket,
    router,
  );
  for (const i of [0, 1, 2, 3]) await file.read(i, 1);
  assert.deepEqual(
    calls.map((c) => c[0]),
    [
      's3.gra.io.cloud.ovh.net',
      'huggingface.co',
      's3.gra.io.cloud.ovh.net',
      'huggingface.co',
    ],
  );
  assert.deepEqual(
    calls.map((c) => c[1]),
    ['bytes=0-0', 'bytes=1-1', 'bytes=2-2', 'bytes=3-3'],
  );
  assert.equal(router.status().hf.bytesPerSecond, null);
  assert.ok(Number.isFinite(router.status().hf.latencyMs));
});

test('without a private filesystem each GET is verified and committed in at most 512 KiB', async (t) => {
  const block = 512 * 1024,
    size = 2 * block + 17;
  const file = new HubFile(q4 + 'model.safetensors', size, undefined, bucket);
  const ranges = [],
    writes = [];
  t.mock.method(globalThis, 'fetch', async (u, init) => {
    if (init.method === 'HEAD') return unavailableHEAD;
    const [lo, hi] = init.headers.Range.slice(6).split('-').map(Number);
    ranges.push([lo, hi]);
    return new Response(new Uint8Array(hi - lo + 1), {
      status: 206,
      headers: { 'Content-Range': `bytes ${lo}-${hi}/${size}` },
    });
  });
  await file.streamRange(0, size, undefined, async (offset, blob) =>
    writes.push([offset, blob.size]),
  );
  assert.deepEqual(ranges, [
    [0, block - 1],
    [block, 2 * block - 1],
    [2 * block, 2 * block + 16],
  ]);
  assert.deepEqual(writes, [
    [0, block],
    [block, block],
    [2 * block, 17],
  ]);
});

test('staged pinning validates complete ranges, resumes a broken transfer, and cleans temporary files', async (t) => {
  const block = 512 * 1024,
    size = 2 * block + 17;
  const events = [],
    files = new Set(['olala-range-orphan', 'olala-range-active']);
  let writeCount = 0;
  const dir = {
    async *keys() {
      yield* files;
    },
    async removeEntry(name) {
      files.delete(name);
    },
    async getFileHandle(name) {
      files.add(name);
      const bytes = new Uint8Array(size);
      let length = 0;
      return {
        async createWritable() {
          return {
            async write({ position, data }) {
              assert.ok(data.byteLength <= block);
              events.push(['stage', position, data.byteLength]);
              bytes.set(data, position);
              length = Math.max(length, position + data.byteLength);
              writeCount++;
            },
            close: async () => events.push(['valid']),
            abort: async () => {},
          };
        },
        async getFile() {
          return new Blob([bytes.subarray(0, length)]);
        },
      };
    },
  };
  t.mock.getter(globalThis, 'navigator', () => ({
    storage: {
      getDirectory: async () => ({ getDirectoryHandle: async () => dir }),
    },
    locks: {
      request: async (name, options, cb) =>
        cb ? cb(name.endsWith('-active') ? null : { name }) : options({ name }),
    },
  }));
  const router = new WeightSourceRouter();
  router.setMode('ovh');
  const file = new HubFile(
    q4 + 'model.safetensors',
    size,
    undefined,
    bucket,
    router,
  );
  let simulate = 'short';
  const ranges = [];
  t.mock.method(globalThis, 'fetch', async (target, opts) => {
    if (opts.method === 'HEAD') return unavailableHEAD;
    const [lo, hi] = opts.headers.Range
      ? opts.headers.Range.slice(6).split('-').map(Number)
      : [0, size - 1];
    ranges.push([lo, hi]);
    const n = hi - lo + 1;
    const length =
      simulate === 'short' && ranges.length === 1
        ? block
        : simulate === 'excess'
          ? n + 1
          : n;
    return new Response(new Uint8Array(length).fill(lo === 0 ? 1 : 2), {
      status: 206,
      headers: { 'Content-Range': `bytes ${lo}-${hi}/${size}` },
    });
  });
  const canonical = [];
  await file.streamRange(0, size, undefined, async (offset, blob) => {
    assert.ok(events.some(([name]) => name === 'valid'));
    canonical.push([
      offset,
      blob.size,
      new Uint8Array(await blob.arrayBuffer())[0],
    ]);
  });
  assert.deepEqual(ranges, [
    [0, size - 1],
    [block, size - 1],
  ]);
  assert.deepEqual(canonical, [
    [0, block, 1],
    [block, block, 2],
    [2 * block, 17, 2],
  ]);
  assert.deepEqual([...files], ['olala-range-active']);
  simulate = 'excess';
  ranges.length = 0;
  await assert.rejects(
    file.streamRange(0, size, undefined, () =>
      assert.fail('corrupt range committed'),
    ),
    /dépasse/,
  );
  assert.deepEqual([...files], ['olala-range-active']);
  simulate = 'normal';
  ranges.length = 0;
  const ctl = new AbortController();
  await assert.rejects(
    file.streamRange(0, size, ctl.signal, async () => ctl.abort()),
    { name: 'AbortError' },
  );
  assert.deepEqual([...files], ['olala-range-active']);
  const quota = new DOMException('test', 'QuotaExceededError');
  ranges.length = 0;
  await assert.rejects(
    file.streamRange(0, size, undefined, async () => {
      throw quota;
    }),
    (e) => e === quota,
  );
  assert.equal(ranges.length, 1);
  assert.ok(writeCount >= 6);
});
