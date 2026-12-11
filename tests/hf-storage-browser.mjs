// Exercise the actual IndexedDB and Web Locks APIs in an isolated Chromium
// profile. Synthetic weight ranges keep the test independent of the GPU or WAN.
import test from 'node:test';
import { inBrowser } from './storage-browser-harness.mjs';

async function coverageScenario() {
  Object.defineProperty(globalThis, 'Worker', { value: undefined });
  const { HubFile, getHubStorage, clearHubStorage } = await import(
    '/hf-range.js'
  );
  // Supply a bounded, backpressured stream to the persistence scenarios. The
  // HTTP implementation is exercised separately with an actual response body.
  HubFile.prototype.streamRange = async function (start, size, signal, commit) {
    for (let offset = 0; offset < size; offset += 512 * 1024) {
      const at = start + offset;
      const n = Math.min(512 * 1024, size - offset);
      const bytes = await this.networkRead(at, n, signal);
      await commit(at, new Blob([bytes]));
    }
  };
  const base = `https://huggingface.co/synthetic/file/resolve/${'a'.repeat(40)}/`;
  const tile = 8 * 1024 ** 2,
    total = tile + 32;
  const url = base + 'model',
    old = base + 'old';
  const file = new HubFile(url, total),
    oldFile = new HubFile(old, 4);
  const delivered = [];
  let mode = 'online';
  const byte = (i) => (i * 17 + 29) % 251;
  function data(start, size) {
    const bytes = new Uint8Array(size);
    for (let i = 0; i < size; i++) bytes[i] = byte(start + i);
    return bytes;
  }
  function equal(actual, expected) {
    if (JSON.stringify(actual) !== JSON.stringify(expected))
      throw Error(
        `Got ${JSON.stringify(actual)}, expected ${JSON.stringify(expected)}`,
      );
  }
  async function read(start, size) {
    equal(
      [...new Uint8Array(await file.read(start, size))],
      [...data(start, size)],
    );
  }
  async function rejects(job, name) {
    let found;
    try {
      await job;
    } catch (error) {
      found = error.name;
    }
    equal(found, name);
  }
  async function checkStored(cached, pinned) {
    const status = await getHubStorage();
    equal(
      [status.cachedBytes, status.pinnedBytes, status.storedBytes],
      [cached, pinned, cached + pinned],
    );
  }
  // Device estimates can be approximate. A small estimate must never trigger
  // eviction of model bytes while real IndexedDB writes are still succeeding.
  navigator.storage.estimate = async () => ({ usage: 999, quota: 1000 });
  file.networkRead = async (start, size, signal) => {
    if (mode === 'offline') throw Error('Unexpected network access');
    if (mode === 'interrupt' && start >= tile)
      return new Promise((_, reject) => {
        signal.throwIfAborted();
        signal.addEventListener('abort', () => reject(signal.reason), {
          once: true,
        });
      });
    delivered.push([start, start + size]);
    return data(start, size).buffer;
  };
  function networkCoverage(expected) {
    const coverage = [];
    for (const [a, b] of delivered.splice(0).sort((u, v) => u[0] - v[0])) {
      const prev = coverage.at(-1);
      if (prev && a < prev[1])
        throw Error(`Downloaded the same bytes twice near ${a}`);
      if (prev && a === prev[1]) prev[1] = b;
      else coverage.push([a, b]);
    }
    equal(coverage, expected);
  }
  if (!new URL(location.href).searchParams.has('visit')) {
    // Seed actual v2 evidence, including overlapping old exact-key ranges and
    // a fully pinned second file. Its legacy byte ledger counted overlap twice.
    await new Promise((resolve, reject) => {
      const open = indexedDB.open('olala-hub-ranges-v1', 2);
      open.onerror = () => reject(open.error);
      open.onupgradeneeded = () => {
        const db = open.result,
          loose = db.createObjectStore('data'),
          ranges = db.createObjectStore('ranges'),
          state = db.createObjectStore('state'),
          pins = db.createObjectStore('pins');
        ranges.createIndex('byUse', 'used');
        for (const [start, n] of [
          [tile - 8, 6],
          [tile - 5, 7],
        ]) {
          const key = `${url}#${start}:${n}`;
          loose.put(data(start, n).buffer, key);
          ranges.put({ size: n, used: 1 }, key);
        }
        loose.put(data(1, 2).buffer, `${old}#1:2`);
        ranges.put({ size: 2, used: 1 }, `${old}#1:2`);
        pins.put(new Blob([data(0, 4)]), [old, 0]);
        state.put(15, 'bytes');
        state.put(4, 'pinned');
      };
      open.onsuccess = () => {
        open.result.close();
        resolve();
      };
    });
    await checkStored(10, 4);
    equal(await file.availableBytes(), 10);
    oldFile.networkRead = () => {
      throw Error('Lost legacy pinned copy');
    };
    equal([...new Uint8Array(await oldFile.read(0, 4))], [...data(0, 4)]);
    await read(tile - 12, 12);
    await read(tile + 4, 4);
    await read(96, 3);
    networkCoverage([
      [96, 99],
      [tile - 12, tile - 8],
      [tile + 4, tile + 8],
    ]);
    await checkStored(21, 4);
    return { next: 'second' };
  }
  // A fresh document, module instance and HubFile request a differently
  // shaped range crossing a tile boundary. Fetch just its two missing bytes.
  await read(tile - 10, 16);
  await read(99, 1);
  await read(96, 4);
  networkCoverage([
    [99, 100],
    [tile + 2, tile + 4],
  ]);
  equal(await file.availableBytes(), 24);
  await checkStored(24, 4);

  // Pin only the complement of the 24 bytes already streamed. Interrupt once
  // one tile is complete; concurrent resume calls must preserve unique bytes.
  const stop = new AbortController(),
    initial = [];
  mode = 'interrupt';
  await rejects(
    file.pin(stop.signal, (n, t) => {
      equal(t, total);
      initial.push(n);
      if (n >= tile + 8) stop.abort();
    }),
    'AbortError',
  );
  equal(initial[0], 24);
  equal(await file.pinnedBytes(), tile);
  mode = 'online';
  const progress = [];
  await Promise.all([file.pin(null, (n) => progress.push(n)), file.pin()]);
  equal(progress[0], tile + 8);
  equal(progress.at(-1), total);
  networkCoverage([
    [0, 96],
    [100, tile - 12],
    [tile + 8, total],
  ]);
  equal(await file.availableBytes(), total);
  await checkStored(0, total + 4);
  mode = 'offline';
  await read(tile - 5, 21);
  await read(96, 4);
  await file.pin();
  networkCoverage([]);

  // A failed opportunistic write cannot break inference or discard older
  // coverage. Explicit pin reports quota exhaustion and may immediately retry.
  const tiny = new HubFile(base + 'tiny', 8);
  tiny.networkRead = async (start, n) => data(start, n).buffer;
  const proto = IDBObjectStore.prototype,
    put = proto.put,
    add = proto.add;
  const quota = () =>
    new DOMException('Synthetic quota exhaustion', 'QuotaExceededError');
  proto.put = function (...args) {
    if (this.name === 'data') throw quota();
    return put.apply(this, args);
  };
  proto.add = function (...args) {
    if (this.name === 'pins') throw quota();
    return add.apply(this, args);
  };
  try {
    equal([...new Uint8Array(await tiny.read(1, 3))], [...data(1, 3)]);
    if (!(await getHubStorage()).storageWarning)
      throw Error('Missing storage warning');
    await rejects(tiny.pin(), 'QuotaExceededError');
    await checkStored(0, total + 4);
    await read(tile + 4, 12);
  } finally {
    proto.add = add;
    proto.put = put;
  }
  await tiny.pin();
  await checkStored(0, total + 12);
  // An open tab using the previous schema-compatible application release
  // may compact a completed tile. Its raw byte counters and the newer
  // completion record must continue to describe exactly one pinned copy.
  await new Promise((resolve, reject) => {
    const op = indexedDB.open('olala-hub-ranges-v1');
    op.onerror = () => reject(op.error);
    op.onsuccess = () => {
      const db = op.result;
      const tx = db.transaction(
        ['pins', 'tiles', 'data', 'state'],
        'readwrite',
      );
      tx.onabort = () => {
        db.close();
        reject(tx.error);
      };
      tx.oncomplete = () => {
        db.close();
        resolve();
      };
      const key = [tiny.url, 0];
      tx.objectStore('pins').add(new Blob([data(0, 8)]), key);
      tx.objectStore('tiles').delete(key);
      tx.objectStore('data').delete(IDBKeyRange.bound(key, [tiny.url, 1]));
      const state = tx.objectStore('state');
      for (const [name, delta] of [
        ['bytes', -8],
        [['partial', tiny.url], -8],
        ['pinned', 8],
      ]) {
        const old = state.get(name);
        old.onsuccess = () => state.put((old.result ?? 0) + delta, name);
      }
    };
  });
  await checkStored(0, total + 12);
  equal(await tiny.availableBytes(), 8);
  equal(await tiny.pinnedBytes(), 8);
  await clearHubStorage();
  await checkStored(0, 0);
  for (const pin of [false, true]) {
    const stale = new HubFile(base + 'stale', 2);
    const started = Promise.withResolvers(),
      finish = Promise.withResolvers();
    stale.networkRead = () => {
      started.resolve();
      return finish.promise;
    };
    const pending = pin ? stale.pin() : stale.read(0, 2);
    await started.promise;
    await clearHubStorage();
    finish.resolve(Uint8Array.of(1, 2).buffer);
    if (pin) await rejects(pending, 'AbortError');
    else await pending;
    await checkStored(0, 0);
  }
  // Concurrent overlapping reads share the in-flight bytes as well as the
  // persistent copy. The compacted full tile survives new HubFile instances.
  const simultaneous = new HubFile(base + 'concurrent', 19);
  const bytesOnWire = [];
  simultaneous.networkRead = async (start, n) => {
    await new Promise((resolve) => setTimeout(resolve, 5));
    bytesOnWire.push([start, start + n]);
    return data(start, n).buffer;
  };
  const requests = [
    [0, 12],
    [9, 10],
    [5, 4],
  ];
  const buffers = await Promise.all(
    requests.map(([a, n]) => simultaneous.read(a, n)),
  );
  buffers.forEach((buffer, i) =>
    equal([...new Uint8Array(buffer)], [...data(...requests[i])]),
  );
  equal(
    bytesOnWire.reduce((sum, [a, b]) => sum + b - a, 0),
    19,
  );
  await checkStored(0, 19);
  const again = new HubFile(base + 'concurrent', 19);
  again.networkRead = () => {
    throw Error('Lost automatic full-tile copy');
  };
  equal([...new Uint8Array(await again.read(5, 4))], [...data(5, 4)]);
  await clearHubStorage();
  await checkStored(0, 0);
  return { success: true };
}

async function legacyV1Scenario() {
  Object.defineProperty(globalThis, 'Worker', { value: undefined });
  const url = `https://huggingface.co/synthetic/file/resolve/${'b'.repeat(40)}/weights`;
  await new Promise((resolve, reject) => {
    const op = indexedDB.open('olala-hub-ranges-v1', 1);
    op.onerror = () => reject(op.error);
    op.onupgradeneeded = () => {
      const key = url + '#4:4',
        db = op.result;
      db.createObjectStore('data').put(Uint8Array.of(4, 5, 6, 7).buffer, key);
      const ranges = db.createObjectStore('ranges');
      ranges.createIndex('byUse', 'used');
      ranges.put({ size: 4, used: 1 }, key);
      db.createObjectStore('state').put(4, 'bytes');
    };
    op.onsuccess = () => {
      op.result.close();
      resolve();
    };
  });
  const { HubFile, getHubStorage } = await import('/hf-range.js');
  const file = new HubFile(url, 100);
  file.networkRead = () => {
    throw Error('Lost v1 range on migration');
  };
  const bytes = new Uint8Array(await file.read(5, 2));
  if (String(bytes) !== '5,6' || (await getHubStorage()).storedBytes !== 4)
    throw Error('Incorrect v1 migration');
  return { success: true };
}

async function publicRangesScenario() {
  const { HubFile, getHubStorage, clearHubStorage } = await import(
    '/hf-range.js'
  );
  const url =
    'https://huggingface.co/OVHaiLLM/Olala-v1.0-mini-7A1B-MLX/resolve/9878ae6397873e31547cde7e6daef5e7e3eb381b/q4e8/model.safetensors';
  const publicBase = await (await fetch('/public-test-base')).json();
  const io = { network: 0, disk: 0 };
  const file = new HubFile(
    url,
    4868688892,
    (source, n) => (io[source] += n),
    publicBase,
  );
  const tokenizer = new HubFile(
    url.replace('model.safetensors', 'tokenizer.json'),
    11421883,
    undefined,
    publicBase,
  );
  if (publicBase) {
    const allowed = new Set([file.objectURL, tokenizer.objectURL]);
    const nativeFetch = globalThis.fetch;
    globalThis.fetch = async (input, init = {}) => {
      const target = new URL(input, location.href);
      if (target.origin === location.origin) return nativeFetch(input, init);
      const headers = new Headers(init.headers);
      if (
        !allowed.has(target.href) ||
        init.credentials !== 'omit' ||
        (init.method ?? 'GET') !== 'GET' ||
        !headers.has('Range') ||
        headers.has('Authorization')
      )
        throw Error(
          'Expected anonymous GET Range directly to the configured public object',
        );
      const response = await nativeFetch(input, init);
      if (response.status !== 206) {
        await response.body?.cancel();
        throw Error(
          `Public object returned HTTP ${response.status} for a Range request`,
        );
      }
      return response;
    };
  }
  const need = (condition, message) => {
    if (!condition) throw Error(message + ' ' + JSON.stringify(io));
  };
  if (!new URL(location.href).searchParams.has('visit')) {
    const head = await file.read(0, 8);
    need(
      new DataView(head).getBigUint64(0, true) === 128756n,
      'Incorrect published safetensors header length',
    );
    await file.read(16, 16);
    need(io.network === 24 && io.disk === 0, 'First visit transfers');
    if (publicBase) {
      const prefix = new TextDecoder().decode(await tokenizer.read(0, 16));
      need(
        prefix === '{\n  "version": "',
        'Incorrect published tokenizer prefix',
      );
    }
    return { next: 'again' };
  }
  const overlap = await file.read(4, 24);
  need(
    new TextDecoder().decode(overlap.slice(4, 16)).startsWith('{"__metadata'),
    'Incorrect reconstructed header',
  );
  need(
    io.network === 8 && io.disk === 16,
    'Only fetch the missing eight bytes on second visit',
  );
  file.networkRead = () => {
    throw Error('Offline read attempted network');
  };
  await file.read(0, 32);
  need(io.network === 8 && io.disk === 48, 'Full offline reuse');
  need(
    (await getHubStorage()).storedBytes === (publicBase ? 48 : 32),
    'Coverage must count unique bytes',
  );
  await clearHubStorage();
  need((await getHubStorage()).storedBytes === 0, 'Removal');
  return { success: true };
}

async function streamingPreloadScenario() {
  // Exercise the Blob fallback while retaining asynchronous OPFS staging.
  Object.defineProperty(globalThis, 'Worker', { value: undefined });
  const { HubFile, clearHubStorage, getHubStorage } = await import(
    '/hf-range.js'
  );
  const size = 6 * 1024 ** 2 + 37;
  const key = `https://huggingface.co/test/fixture/resolve/${'b'.repeat(40)}/weights`;
  const endpoint = new URL('/stream-test-weights', location.href).href;
  const open = () => {
    const file = new HubFile(key, size);
    file.objectURL = endpoint;
    file.sources = ['ovh'];
    return file;
  };
  const file = open(),
    seen = [];
  const fetchHTTP = globalThis.fetch;
  globalThis.fetch = (...args) => {
    if (String(args[0]) === endpoint)
      seen.push(new Headers(args[1]?.headers).get('Range'));
    return fetchHTTP(...args);
  };
  const visit = Number(new URL(location.href).searchParams.get('visit') ?? 1);
  if (visit === 4) {
    const root = await navigator.storage.getDirectory();
    const staging = await root.getDirectoryHandle('olala-http-staging');
    for await (const filename of staging.keys())
      throw Error('Staging file retained after completion ' + filename);
    file.networkRead = () => {
      throw Error('Unexpected network access after reopening the page');
    };
    await file.pin();
    for (const [at, n] of [
      [0, 9],
      [2 * 1024 ** 2 - 7, 18],
      [size - 33, 33],
    ]) {
      const bytes = new Uint8Array(await file.read(at, n));
      if (bytes.length !== n || bytes.some((v, i) => v !== (at + i) % 256))
        throw Error(
          'Could not read sealed tile after source OPFS file removal and reload',
        );
    }
    await clearHubStorage();
    if (seen.length || (await file.availableBytes()))
      throw Error('Invalid offline or deletion behavior');
    return { success: true };
  }
  const initial = await file.availableBytes();
  let last = initial,
    updates = 0;
  const stop = new AbortController();
  function progress(bytes, total) {
    if (total !== size || bytes < last || bytes - last > 512 * 1024)
      throw Error('Invalid incremental commit ' + [bytes, total, last]);
    last = bytes;
    updates++;
    if (visit === 1 && bytes >= 1024 ** 2) stop.abort();
  }
  const put = IDBObjectStore.prototype.put;
  const add = IDBObjectStore.prototype.add;
  IDBObjectStore.prototype.add = function (value, ...args) {
    if (this.name === 'pins' && value instanceof Blob)
      throw Error('The completed tile duplicated the original block data');
    return add.call(this, value, ...args);
  };
  const blobs = [];
  IDBObjectStore.prototype.put = function (value, ...args) {
    if (this.name === 'data') {
      if (!(value instanceof Blob) || value.size > 512 * 1024)
        throw Error('Oversized staging write ' + value?.size);
      blobs.push(value.size);
      if (visit === 2 && blobs.length === 2)
        throw new DOMException('test', 'QuotaExceededError');
    }
    return put.call(this, value, ...args);
  };
  let error;
  try {
    await file.pin(stop.signal, progress);
  } catch (e) {
    error = e;
  } finally {
    IDBObjectStore.prototype.put = put;
    IDBObjectStore.prototype.add = add;
  }
  const expectedError =
    visit === 1 ? 'AbortError' : visit === 2 ? 'QuotaExceededError' : undefined;
  if (error?.name !== expectedError)
    throw error ?? Error('Expected ' + expectedError);
  if (
    !updates ||
    !blobs.length ||
    last <= initial ||
    (await file.availableBytes()) !== last
  )
    throw Error('Missing durable progress after interrupt or commit');
  if (!seen[0]?.startsWith('bytes=' + initial + '-'))
    throw Error('Download failed to resume at its first missing byte ' + seen);
  if (visit === 2 && !(await getHubStorage()).storageWarning)
    throw Error('Missing quota warning');
  const requests = seen.length;
  // Other HubFile instances immediately see committed blocks. The test crosses
  // the first block boundary and reads the final committed byte each visit.
  const other = open();
  for (const [at, n] of [
    [512 * 1024 - 5, 15],
    [last - 1, 1],
  ]) {
    const actual = new Uint8Array(await other.read(at, n));
    if (actual.some((v, i) => v !== (at + i) % 256))
      throw Error('Incorrect stored bytes');
  }
  if (seen.length !== requests)
    throw Error('Issued a request for committed bytes');
  if (visit < 3) return { next: visit + 1 };
  if (last !== size || (await file.pinnedBytes()) !== size)
    throw Error('Incomplete pin');
  const storage = await getHubStorage();
  if (
    storage.storedBytes !== size ||
    storage.cachedBytes ||
    storage.storageWarning
  )
    throw Error('Incorrect usage after retry');
  return { next: 4 };
}

test('streamed HTTP preload commits bounded blobs, survives pause and quota, resumes missing ranges and supports targeted reads', () =>
  inBrowser(streamingPreloadScenario));

async function mobileEmbeddingScenario() {
  const { DirectModel } = await import('/hf-model.js');
  const { clearHubStorage } = await import('/hf-range.js');
  const model = new DirectModel();
  model.setPagedWeights(true);
  model.ready = Promise.resolve({});
  const rows = 17;
  const tile = 8 * 1024 ** 2;
  const parts = [
    { start: tile - 13, stride: 9 },
    { start: tile + 1024, stride: 2 },
    { start: tile + 2048, stride: 2 },
  ];
  model.embeddingParts = parts;
  const spans = parts.map(({ start, stride }) => [start, rows * stride]);
  const total = spans.reduce((sum, [, size]) => sum + size, 0);
  const value = (at) => (at * 7 + 11) % 251;
  const firstVisit = !location.search;
  const network = [];
  model.file.networkRead = async (start, size) => {
    network.push([start, size]);
    if (!firstVisit) throw Error('Unexpected network lookup for a token');
    return Uint8Array.from({ length: size }, (_, i) => value(start + i)).buffer;
  };
  await model.storeEmbeddings(spans, total);
  const expectedReads = firstVisit ? spans : [];
  if (
    JSON.stringify(network.toSorted((a, b) => a[0] - b[0])) !==
    JSON.stringify(expectedReads)
  )
    throw Error('Unexpected initialization ranges ' + JSON.stringify(network));
  for (const id of [0, 1, rows - 1]) {
    const row = new Uint8Array(await model.get('embedding/' + id));
    const expected = parts.flatMap(({ start, stride }) =>
      Array.from({ length: stride }, (_, i) => value(start + id * stride + i)),
    );
    if (row.length !== expected.length || row.some((b, i) => b !== expected[i]))
      throw Error('Incorrect locally reconstructed token ' + id);
  }
  if (
    model.embeddingBytes ||
    model.embeddings ||
    network.length !== expectedReads.length
  )
    throw Error('Reading a token retained the table or made a network request');
  if (firstVisit) return { next: 2 };
  await clearHubStorage();
  try {
    await model.get('embedding/1');
    throw Error('The deleted embedding was served');
  } catch (error) {
    if (!error.message.includes('copie locale') || network.length) throw error;
  }
  return { success: true };
}

test('mobile token embeddings survive a browser reload and cache eviction never exposes the token ID to the network', () =>
  inBrowser(mobileEmbeddingScenario));

test('Chromium migrates, persists overlapping ranges across visits, pins just the holes, reports quota and clears atomically', () =>
  inBrowser(coverageScenario));
test(
  'two Chromium visits share differently shaped ranges of the real HF checkpoint',
  { skip: process.env.OLALA_TEST_REAL_HF !== '1' },
  () => inBrowser(publicRangesScenario),
);

test('Chromium retains legacy v1 cache when updating directly to the current schema', () =>
  inBrowser(legacyV1Scenario));

// Pass only the public HTTPS bucket/CDN base, without credentials or query.
// This fetches 48 unique bytes from two objects using anonymous GET requests.
test(
  'anonymous Chromium Range reads of the public OVHcloud checkpoint and tokenizer',
  {
    skip: !process.env.OLALA_TEST_PUBLIC_S3_BASE,
  },
  () => inBrowser(publicRangesScenario, process.env.OLALA_TEST_PUBLIC_S3_BASE),
);
