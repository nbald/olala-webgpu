import { createHash } from 'node:crypto';
import { existsSync } from 'node:fs';
import { open, readFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import assert from 'node:assert/strict';
import test from 'node:test';
import { DirectModel, DIRECT_SOURCE } from '../hf-model.js';

test('switching fixed weights releases embeddings while retaining storage and transfer totals', () => {
  const model = new DirectModel();
  const file = model.file;
  model.setPagedWeights(false);
  model.mobile = true; // The phone still limits concurrent transfers in resident mode.
  model.embeddings = new Uint8Array(128);
  model.embeddingBytes = model.embeddings.byteLength;
  model.ready = Promise.resolve({});
  model.prepared('tokenizer', 0, 11421883);
  model.prepared('fixed/0', 1024, 256);
  model.prepared('bank/0', 2048, 512);
  model.counts.diskBytes = 312;
  model.counts.networkBytes = 193;

  assert.equal(model.setPagedWeights(false), false);
  assert.equal(model.embeddingBytes, 128);
  assert.equal(model.setPagedWeights(true), true);
  assert.equal(model.file, file);
  assert.equal(model.mobile, true);
  assert.equal(model.embeddings, undefined);
  assert.equal(model.embeddingBytes, 0);
  assert.equal(model.ready, undefined);
  assert.deepEqual([...model.loaded], ['tokenizer@0']);
  assert.equal(model.counts.baseBytes, 11421883);
  assert.equal(model.counts.bankBytes, 0);
  assert.equal(model.counts.diskBytes, 312);
  assert.equal(model.counts.networkBytes, 193);
  assert.equal(model.setPagedWeights(false), true);
  assert.equal(model.mobile, true);
});

test('direct model rejects a changed checkpoint index before loading weights', async () => {
  const model = new DirectModel();
  model.file.read = async (start, size) => {
    assert.equal(start, 0);
    const bytes = new ArrayBuffer(size);
    new DataView(bytes).setBigUint64(0, BigInt(size - 8), true);
    return bytes;
  };
  await assert.rejects(model.get('manifest', true), /SHA-256/);
  assert.equal(model.ready, undefined);
});

const revision = '9878ae6397873e31547cde7e6daef5e7e3eb381b';
const directory =
  process.env.OLALA_MODEL_DIR ||
  join(tmpdir(), 'olala-q4e8-' + process.getuid?.());
const checkpoint = join(directory, revision + '.safetensors');
const digest = (bytes) =>
  createHash('sha256').update(new Uint8Array(bytes)).digest('hex');

test('physical HTTP payload advances while an invalid header adds zero prepared bytes', async (t) => {
  const reports = [];
  const model = new DirectModel(undefined, (snapshot) =>
    reports.push(snapshot),
  );
  const size = 128764;
  const bytes = new Uint8Array(size);
  new DataView(bytes.buffer).setBigUint64(0, BigInt(size - 8), true);
  t.mock.method(globalThis, 'fetch', async (_url, options) => {
    if (options.method === 'HEAD') return new Response(null, { status: 404 });
    const stream = new ReadableStream({
      start(controller) {
        controller.enqueue(bytes.subarray(0, 8));
        controller.enqueue(bytes.subarray(8));
        controller.close();
      },
    });
    return new Response(stream, {
      status: 206,
      headers: { 'Content-Range': 'bytes 0-128763/4868688892' },
    });
  });
  await assert.rejects(model.get('manifest', true), /SHA-256/);
  assert.ok(reports.some((s) => s.networkBytes > 0 && s.networkBytes < size));
  assert.deepEqual(model.transferInfo(), {
    baseTotal: 1482724535,
    baseBytes: 0,
    bankTotal: 3397386240,
    bankBytes: 0,
    networkBytes: size,
    diskBytes: 0,
  });
});

test('full pin resumes both files and reports committed bytes against a stable total', async () => {
  const model = new DirectModel();
  const total = 4880110775;
  const initial = [1024, 16 * 1024 ** 2];
  const final = [11421883, 4868688892];
  const files = [model.tokenizerFile, model.file];
  for (const [i, file] of files.entries()) {
    let committed = initial[i];
    file.pinnedBytes = async () => (committed === final[i] ? final[i] : 0);
    file.availableBytes = async () => committed;
    file.pin = async (_signal, progress) => {
      progress(committed);
      committed = final[i];
      progress(committed);
    };
  }
  const updates = [];
  const initialInfo = await model.storageInfo();
  assert.equal(initialInfo.pinnedBytes, 0);
  assert.equal(initialInfo.availableBytes, initial[0] + initial[1]);
  assert.equal(initialInfo.complete, false);
  assert.equal(initialInfo.cachedBytes, 0);
  assert.equal(initialInfo.storedBytes, 0);
  const complete = await model.pin(undefined, (done, size) => {
    assert.equal(size, total);
    updates.push(done);
  });
  assert.equal(updates[0], initial[0] + initial[1]);
  assert.deepEqual(
    updates,
    updates.toSorted((a, b) => a - b),
  );
  assert.equal(updates.at(-1), total);
  assert.equal(complete.complete, true);
  assert.equal(complete.availableBytes, total);
  assert.equal(model.transferInfo().baseBytes, 0);
});

// Integration check against the pinned local fixture, when available. Expected
// payload digests were generated independently by model_store.py ChatWeights.
test(
  'direct browser layouts match mirror payloads and embedding selects are private',
  {
    skip: existsSync(checkpoint) ? false : 'poids Q4 locaux absents',
  },
  async (t) => {
    const file = await open(checkpoint, 'r');
    t.after(() => file.close());
    const progress = [];
    const model = new DirectModel((done) => progress.push(done));
    let reads = 0;
    model.file.read = async (start, size) => {
      reads++;
      assert.ok(size <= 16 * 1024 ** 2);
      const buf = new Uint8Array(size);
      const { bytesRead } = await file.read(buf, 0, buf.length, start);
      assert.equal(bytesRead, size);
      return buf.buffer;
    };
    t.mock.method(globalThis, 'fetch', async (url) => {
      assert.equal(
        url.pathname,
        new URL('../precision-profile.json', import.meta.url).pathname,
      );
      return new Response(await readFile(url));
    });
    const manifest = await model.get('manifest', true);
    assert.equal(manifest.revision, revision);
    assert.equal(manifest.source, DIRECT_SOURCE);
    assert.ok(manifest.residentBanks);
    assert.equal(manifest.layers.length, 36);
    assert.equal(
      digest(new TextEncoder().encode(JSON.stringify(manifest.layers))),
      'bb4e13d58852a90332f19b9f7eb7c19159d7bbc5965a819fd6f63bea3810b857',
    );
    assert.equal(progress[0], 0);
    assert.equal(progress.at(-1), 151936 * 1632);
    assert.equal(model.transferInfo().baseBytes, 151936 * 1632 + 128764);
    const expected = {
      'embedding/1':
        '25a44a0b8d91aa0925672a99f225339bad5e27fe055bc90347f213cb7658c19b',
      'embedding/47459':
        '47c11648b87984649ddeb74e860af9bd2f17dada7fdcd226d0dddfefa3331187',
      'embedding/151935':
        '8a7250300292abd26af141bb66c9ecd1f207be9b3e971753bd2014cdabfc8d7c',
      'fixed/0':
        '1d0dab4fdca99152d2efe29b7a59a3c96d723c2459670f025de561baac5b62b0',
      'bank/1':
        'b0aa74b32d094cfea7ae8000bf7c41b69d0f747d31db230d36349fbec72e5c92',
      'experts/0/254,0,1,2,30,29':
        'b95c359a520796ba81e0fc6d27d8eafb926677fc255d157f77cd7bd98ec13c95',
      'head/147456':
        '6168c615ddbee3b8f9718e7bb57f0aeaaa9e92f95eedebeebf3b93d1486ab746',
    };
    for (const [route, expectedDigest] of Object.entries(expected)) {
      const before = reads;
      assert.equal(digest(await model.get(route)), expectedDigest, route);
      if (route.startsWith('embedding/')) assert.equal(reads, before);
    }
    const { baseBytes, bankBytes } = model.transferInfo();
    assert.equal(baseBytes, 151936 * 1632 + 128764 + 25184656 + 7311360);
    assert.equal(bankBytes, 94371840);
    await model.get('fixed/00');
    assert.equal(model.transferInfo().baseBytes, baseBytes);
    for (const route of [
      'fixed/36',
      'head/2',
      'embedding/-1',
      'experts/36/0',
      'experts/0/',
      'experts8/6/0',
    ])
      await assert.rejects(model.get(route));
  },
);

test('concurrent prefill packets share reads without changing coverage, order or packet bytes', async () => {
  const model = new DirectModel();
  model.ready = Promise.resolve({});
  model.header = {};
  let start = 0;
  for (const matrix of ['experts', 'output_experts']) {
    for (const [part, stride] of [
      ['weight', 147456],
      ['scales', 18432],
      ['biases', 18432],
    ]) {
      const size = 256 * stride;
      model.header['model.layers.0.mlp.experts.' + matrix + '.' + part] = {
        data_offsets: [start, start + size],
        shape: [256],
      };
      start += size + 16 * 1024 ** 2;
    }
  }
  let reads = [];
  model.file.read = async (start, size) => {
    reads.push([start, start + size]);
    const bytes = new Uint8Array(size);
    for (let i = 0; i < size; ) {
      const block = Math.floor((start + i) / 8192);
      const end = Math.min(size, (block + 1) * 8192 - start);
      bytes.fill(block % 251, i, end);
      i = end;
    }
    return bytes.buffer;
  };
  const routes = [
    'experts/0/18,67,108,55,21,9,2,51,42,193,115,98,123,167,27,75,31,157,169,204,77,185,69,45',
    'experts/0/240,43,17,106,38,218,103,71,73,112,25,186,26,12,192,65,41,126,220,63,133,95,160,188',
    'experts/0/94,6,0,96,72,128,62,97,150,102,206,56,76,152,14,180,32,34,156,232,7,243,37,1',
  ];
  function union(spans) {
    const result = [];
    for (const [lo, hi] of spans.toSorted((a, b) => a[0] - b[0])) {
      const last = result.at(-1);
      if (last && lo <= last[1]) last[1] = Math.max(last[1], hi);
      else result.push([lo, hi]);
    }
    return result;
  }
  const stats = {};
  const expected = [];
  for (const route of routes)
    expected.push(digest(await model.get(route, false, undefined, stats)));
  const oldReads = reads;
  reads = [];
  const buffers = await Promise.all(
    routes.map((route) => model.get(route, false, undefined, stats)),
  );
  assert.deepEqual(buffers.map(digest), expected);
  assert.ok(reads.length <= oldReads.length * 0.85);
  assert.deepEqual(union(reads), union(oldReads));
  assert.ok(reads.every(([lo, hi]) => hi - lo <= 16 * 1024 ** 2));

  // Requests from other generations must retain their own failure boundary.
  const bad = new AbortController();
  const aborted = model.get(routes[0], false, bad.signal, stats);
  const independent = model.get(
    routes[1],
    false,
    new AbortController().signal,
    stats,
  );
  bad.abort();
  await assert.rejects(aborted, { name: 'AbortError' });
  assert.equal(digest(await independent), expected[1]);
});
