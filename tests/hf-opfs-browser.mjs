// Real dedicated workers, IndexedDB and OPFS in an isolated Chromium profile.
import test from 'node:test';
import { inBrowser } from './storage-browser-harness.mjs';

async function cachedWeights() {
  const { HubFile, getHubStorage, clearHubStorage } = await import(
    '/hf-range.js'
  );
  const { readOPFSPackets, readOPFSRange, storeCoverage } = await import(
    '/hf-storage.js'
  );
  const { WEIGHT_DIRECTORY, fileLock } = await import('/hf-opfs.js');
  const total = 6 * 1024 ** 2 + 37;
  const prefix = 512 * 1024 + 31;
  const url =
    'https://huggingface.co/test/fixture/resolve/' + 'a'.repeat(40) + '/q4';
  const endpoint = new URL('/stream-test-weights', location.href).href;
  const file = new HubFile(url, total);
  file.objectURL = endpoint;
  file.sources = ['ovh'];

  function check(ok, reason) {
    if (!ok) throw Error(reason);
  }
  function checkBytes(range, start, size) {
    check(range instanceof ArrayBuffer, 'Expected a durable OPFS hit');
    const bytes = new Uint8Array(range);
    check(
      bytes.length === size && bytes.every((v, i) => v === (start + i) % 256),
      'Incorrect bytes at ' + start,
    );
  }
  const visit = Number(new URL(location.href).searchParams.get('visit') ?? 1);
  const fetchHTTP = globalThis.fetch;
  const requests = [];
  globalThis.fetch = (target, options) => {
    if (String(target) === endpoint) {
      const range = new Headers(options?.headers).get('Range');
      if (visit > 2) throw Error('Unexpected weight request after reload');
      requests.push(range);
    }
    return fetchHTTP(target, options);
  };

  if (visit === 1) {
    checkBytes(await file.read(0, prefix), 0, prefix);
    checkBytes(await readOPFSRange(url, prefix - 11, 11), prefix - 11, 11);
    check(
      (await file.availableBytes()) === prefix && requests.length === 1,
      'Streaming did not persist its bytes',
    );
    return { next: 2 };
  }
  if (visit === 2) {
    check(
      (await file.availableBytes()) === prefix,
      'Streaming coverage lost across reload',
    );
    const progress = [];
    await file.pin(undefined, (done) => progress.push(done));
    check(
      requests[0] === 'bytes=' + prefix + '-' + (total - 1),
      'Preload redownloaded the cached prefix',
    );
    check(
      progress[0] === prefix &&
        progress.at(-1) === total &&
        progress.every((n, i) => !i || n >= progress[i - 1]),
      'Incorrect preload progress',
    );
    await file.pin();
    const stored = await getHubStorage();
    check(
      stored.storedBytes === total &&
        stored.pinnedBytes === total &&
        !stored.cachedBytes &&
        !stored.storageWarning &&
        (await file.pinnedBytes()) === total &&
        requests.length === 1,
      'Preloaded coverage or second pin incorrect',
    );
    return { next: 3 };
  }

  await file.pin();
  checkBytes(await file.read(prefix - 3, 14), prefix - 3, 14);
  const packets = [
    [
      [total - 7, 7],
      [5, 4],
    ],
    [
      [prefix - 1, 4],
      [prefix - 1, 1],
    ],
  ];
  const rows = await readOPFSPackets(url, packets);
  check(
    Array.isArray(rows) && rows.length === packets.length,
    'Wrong number of OPFS packets',
  );
  for (const [i, spans] of packets.entries()) {
    const expected = spans.flatMap(([at, n]) =>
      Array.from({ length: n }, (_, j) => (at + j) % 256),
    );
    check(
      String(new Uint8Array(rows[i])) === String(expected),
      'Out-of-order tensor bytes',
    );
  }
  // The manifest is warm; a subsequent inference read should not open a
  // transaction to fetch either a Blob or its metadata.
  const openTx = IDBDatabase.prototype.transaction;
  IDBDatabase.prototype.transaction = () => {
    throw Error('Repeated lookup opened IndexedDB');
  };
  try {
    checkBytes(await file.read(total - 9, 9), total - 9, 9);
  } finally {
    IDBDatabase.prototype.transaction = openTx;
  }

  const peer = document.createElement('iframe');
  const loaded = new Promise((resolve) => (peer.onload = resolve));
  peer.src = '/empty.html';
  document.body.append(peer);
  await loaded;
  const peerStorage = await peer.contentWindow.eval("import('/hf-storage.js')");
  const peerBytes = await peerStorage.readOPFSRange(url, 42, 3);
  check(
    String(new Uint8Array(peerBytes)) === '42,43,44',
    'Second document cannot access committed data',
  );

  const overlap = url + '-overlap';
  const fragment = (start) =>
    Uint8Array.from({ length: 8 }, (_, i) => start + i).buffer;
  await Promise.all([
    storeCoverage(overlap, 12, 0, fragment(0), 0),
    peerStorage.storeCoverage(overlap, 12, 4, fragment(4), 0),
  ]);
  checkBytes(await readOPFSRange(overlap, 0, 12), 0, 12);
  check(
    (await getHubStorage()).storedBytes === total + 12,
    'Overlapping cross-document writes were counted twice',
  );

  // The UI must be able to stop a request even while another tab owns
  // the model's worker lock. Wait for the second request to actually queue.
  const { opfsKey } = await import('/hf-opfs-coverage.js');
  const lock = fileLock(opfsKey(overlap, 0));
  const acquired = Promise.withResolvers();
  const release = Promise.withResolvers();
  const held = peer.contentWindow.navigator.locks.request(lock, () => {
    acquired.resolve();
    return release.promise;
  });
  await acquired.promise;
  try {
    const abort = new AbortController();
    const pending = readOPFSRange(overlap, 1, 5, abort.signal).then(
      () => 'success',
      (error) => error.name,
    );
    const deadline = performance.now() + 3000;
    while (
      !(await navigator.locks.query()).pending.some((v) => v.name === lock)
    ) {
      if (performance.now() >= deadline)
        throw Error('The read never queued behind the peer lock');
      await new Promise((resolve) => setTimeout(resolve, 5));
    }
    abort.abort();
    const result = await Promise.race([
      pending,
      new Promise((resolve) => setTimeout(() => resolve('timeout'), 1500)),
    ]);
    check(
      result === 'AbortError',
      'An interrupted read waited for a different tab',
    );
  } finally {
    release.resolve();
    await held;
  }

  // The real Q4 checkpoint is larger than 4 GiB. Exercise both a physical
  // shard boundary and high offsets without fetching a multi-gigabyte fixture.
  const large = url + '-sparse';
  const shardEnd = 32 * 1024 ** 2;
  const high = 2 ** 32 + 13;
  await storeCoverage(large, high + 8, shardEnd - 3, fragment(10), 0);
  await storeCoverage(large, high + 8, high, fragment(100), 0);
  const [scatter] = await readOPFSPackets(large, [
    [
      [high + 6, 2],
      [shardEnd - 1, 5],
      [high, 2],
    ],
  ]);
  check(
    String(new Uint8Array(scatter)) === '106,107,12,13,14,15,16,100,101',
    'Cross-shard or high-offset weights were corrupted',
  );

  // Clear from another document while the first one has a network read
  // pending. The old request may deliver bytes to its caller but must not
  // publish coverage, or re-create the old file, after deletion.
  const stale = new HubFile(url + '-pending', 11);
  const waiting = Promise.withResolvers();
  const respond = Promise.withResolvers();
  stale.networkRead = () => {
    waiting.resolve();
    return respond.promise;
  };
  const pending = stale.read(0, 11);
  await waiting.promise;
  await peerStorage.clearHubStorage();
  respond.resolve(new ArrayBuffer(11));
  await pending.catch((error) => {
    if (error.name !== 'AbortError') throw error;
  });
  check(
    !(await stale.availableBytes()) &&
      !(await file.availableBytes()) &&
      !(await getHubStorage()).storedBytes,
    'Old read repopulated deleted coverage',
  );
  check(
    (await readOPFSRange(url, 42, 3)) === null,
    'Cleared data still available',
  );
  const root = await navigator.storage.getDirectory();
  try {
    const dir = await root.getDirectoryHandle(WEIGHT_DIRECTORY);
    for await (const name of dir.keys())
      throw Error('Deleted weight file is still present: ' + name);
  } catch (error) {
    if (error.name !== 'NotFoundError') throw error;
  }
  await clearHubStorage();
  return { success: true };
}

async function migrateLegacy() {
  const url =
    'https://huggingface.co/test/fixture/resolve/' +
    'b'.repeat(40) +
    '/legacy-q4';
  const total = 1024;
  const visit = Number(new URL(location.href).searchParams.get('visit') ?? 1);
  if (visit === 1) {
    // Persist in the v1 layout used before the coverage ledger existed.
    await new Promise((resolve, reject) => {
      const request = indexedDB.open('olala-hub-ranges-v1', 1);
      request.onupgradeneeded = () => {
        const db = request.result;
        const key = url + '#42:6';
        db.createObjectStore('data').put(
          Uint8Array.of(2, 3, 5, 7, 11, 13).buffer,
          key,
        );
        const ranges = db.createObjectStore('ranges');
        ranges.createIndex('byUse', 'used');
        ranges.put({ size: 6, used: 1 }, key);
        db.createObjectStore('state').put(6, 'bytes');
      };
      request.onerror = () => reject(request.error);
      request.onsuccess = () => {
        request.result.close();
        resolve();
      };
    });
    return { next: 2 };
  }
  if (visit === 3) window.Worker = undefined;
  const { prepareOPFS, readOPFSRange, storeCoverage, getHubStorage } =
    await import('/hf-storage.js');
  const { HubFile } = await import('/hf-range.js');
  const file = new HubFile(url, total);
  file.networkRead = () => {
    throw Error('A migration reread remote bytes');
  };
  const values = (bytes) => String(new Uint8Array(bytes));
  if (visit === 2) {
    if (
      values(await file.read(42, 6)) !== '2,3,5,7,11,13' ||
      (await readOPFSRange(url, 42, 6)) !== null
    )
      throw Error('Legacy bytes not present in the expected format');
    await storeCoverage(url, total, 48, Uint8Array.of(17, 19).buffer, 0);
    await prepareOPFS(url, total);
    await prepareOPFS(url, total);
  }
  if (
    values(await readOPFSRange(url, 42, 8)) !== '2,3,5,7,11,13,17,19' ||
    values(await file.read(44, 3)) !== '5,7,11' ||
    (await getHubStorage()).storedBytes !== 8 ||
    (await file.availableBytes()) !== 8 ||
    (await readOPFSRange(url, 41, 2)) !== null
  )
    throw Error('Migration lost, duplicated or over-reported stored ranges');
  if (visit === 3 && (await getHubStorage()).backend !== 'indexeddb')
    throw Error(
      'Missing IndexedDB fallback when the sync worker is unavailable',
    );
  const blobCount = await new Promise((resolve, reject) => {
    const request = indexedDB.open('olala-hub-ranges-v1');
    request.onerror = () => reject(request.error);
    request.onsuccess = () => {
      const db = request.result;
      const count = db.transaction('data').objectStore('data').count();
      count.onsuccess = () => {
        resolve(count.result);
        db.close();
      };
      count.onerror = () => {
        reject(count.error);
        db.close();
      };
    };
  });
  if (blobCount)
    throw Error('Migrated legacy payload still consumes IndexedDB space');
  return visit === 2 ? { next: 3 } : { success: true };
}

test('OPFS resumes a streaming cache, reads ordered offline tensors, and handles cross-document deletion', () =>
  inBrowser(cachedWeights));
test('OPFS migrates previously cached weights, releases the legacy copy and survives reload', () =>
  inBrowser(migrateLegacy));
