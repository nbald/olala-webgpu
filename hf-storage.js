import { WRITE_BYTES } from './hf-stage.js';
import {
  opfsWrite,
  opfsRead,
  opfsReadFallback,
  canReadOPFSFiles,
  opfsFlush,
  opfsClear,
  opfsAvailable,
} from './hf-opfs.js';
import {
  commitIndex,
  indexBounds,
  opfsKey,
  opfsMarker,
  readOPFS,
  resetIndex,
} from './hf-opfs-coverage.js';
import { mobileMemoryMode } from './memory-budget.js';
import {
  TILE_BYTES,
  missingSegments,
  segmentBytes,
  tileSize,
  tilesFor,
} from './hf-coverage.js';

const DB_NAME = 'olala-hub-ranges-v1';
const STORES = ['data', 'ranges', 'pins', 'tiles', 'state'];
let opening,
  pauseUntil = 0,
  warning = '';
const unavailable = () =>
  Error('Stockage IndexedDB du navigateur indisponible.');
const cleared = () =>
  new DOMException(
    'Stockage du modèle effacé pendant le téléchargement.',
    'AbortError',
  );

function recordWarning(error) {
  warning =
    error.name === 'QuotaExceededError'
      ? 'Stockage du navigateur plein. Les nouveaux octets peuvent devoir être téléchargés à nouveau.'
      : 'Stockage du navigateur indisponible. Les nouveaux octets peuvent devoir être téléchargés à nouveau.';
  pauseUntil = Date.now() + 60000;
}

function result(req) {
  return new Promise((resolve, reject) => {
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error);
  });
}

async function transaction(db, stores, mode, run) {
  const tx = db.transaction(stores, mode);
  const done = new Promise((resolve, reject) => {
    tx.oncomplete = resolve;
    tx.onabort = () =>
      reject(
        tx.error ?? new DOMException('Transaction annulée.', 'AbortError'),
      );
  });
  const job = Promise.resolve()
    .then(() => run(tx))
    .catch((error) => {
      try {
        tx.abort();
      } catch {
        /* The transaction may already have failed. */
      }
      throw error;
    });
  const [value] = await Promise.all([job, done]);
  return value;
}

// Index legacy ArrayBuffers in place. Even a multi-GiB cache upgrades without a
// second copy of its weights. Only metadata is read in the version transaction.
// Retain the reference counts used by older clients that compact complete tiles.
function migrateRanges(tx) {
  const state = tx.objectStore('state'),
    data = tx.objectStore('data');
  const tiles = tx.objectStore('tiles'),
    pins = tx.objectStore('pins');
  const perFile = new Map();
  const request = tx.objectStore('ranges').openCursor();
  request.onsuccess = async () => {
    const cursor = request.result;
    try {
      if (!cursor) {
        let total = 0;
        for (const [url, bytes] of perFile) {
          state.put(bytes, ['partial', url]);
          total += bytes;
        }
        state.put(total, 'bytes');
        return;
      }
      const key = cursor.primaryKey;
      const match = typeof key === 'string' && /^(.*)#(\d+):(\d+)$/.exec(key);
      let refs = 0;
      if (
        match &&
        Number.isSafeInteger(Number(match[2]) + Number(match[3])) &&
        Number(match[3]) === cursor.value.size &&
        (await result(data.getKey(key))) !== undefined
      ) {
        const [, url, start, size] = match;
        for (const { id, lo, hi } of tilesFor(Number(start), Number(size))) {
          const tileKey = [url, id];
          if ((await result(pins.getKey(tileKey))) !== undefined) continue;
          const list = (await result(tiles.get(tileKey))) ?? [];
          const gaps = missingSegments(lo, hi, list);
          if (!gaps.length) continue;
          list.push(...gaps.map(([a, b]) => [a, b, key]));
          tiles.put(
            list.sort((a, b) => a[0] - b[0]),
            tileKey,
          );
          refs += gaps.length;
          perFile.set(url, (perFile.get(url) ?? 0) + segmentBytes(gaps));
        }
      }
      if (refs) state.put(refs, ['legacy', key]);
      else data.delete(key);
      cursor.delete();
      cursor.continue();
    } catch {
      tx.abort();
    }
  };
}

function database() {
  if (!globalThis.indexedDB) return null;
  return (opening ??= new Promise((resolve, reject) => {
    const request = indexedDB.open(DB_NAME, 4);
    request.onupgradeneeded = (event) => {
      const db = request.result;
      if (event.oldVersion < 1) {
        db.createObjectStore('data');
        db.createObjectStore('ranges').createIndex('byUse', 'used');
        db.createObjectStore('state');
      }
      if (event.oldVersion < 2) db.createObjectStore('pins');
      if (event.oldVersion < 3) {
        db.createObjectStore('tiles');
        if (event.oldVersion) migrateRanges(request.transaction);
      }
      // Version 4 fences off older writers that do not recognize OPFS
      // intervals in a tile. Existing bytes and metadata stay in place.
    };
    let blocked = false;
    request.onblocked = () => {
      blocked = true;
      // Continue inference while an older tab holds the previous DB version.
      // Keep this one pending open: queueing a second request behind it would
      // make later reads wait indefinitely for the other tab to close.
      resolve(null);
    };
    request.onerror = () => {
      if (blocked) opening = undefined;
      reject(request.error);
    };
    request.onsuccess = () => {
      const db = request.result;
      db.onversionchange = () => {
        resetIndex();
        db.close();
        opening = undefined;
      };
      if (blocked) {
        opening = Promise.resolve(db);
        pauseUntil = 0;
        warning = '';
      }
      resolve(db);
    };
  }).catch((error) => {
    opening = undefined;
    throw error;
  }));
}

// Keep the original disk objects and carry offsets separately. A legacy
// ArrayBuffer may back multiple pieces, so fetch it only once per transaction.
function segmentReader(tx, canReadOPFS) {
  const legacy = new Map();
  const data = tx.objectStore('data');
  return async (url, id, [lo, hi, oldKey], from, epoch) => {
    if (oldKey === opfsMarker)
      return canReadOPFS
        ? { opfs: opfsKey(url, epoch), url, epoch }
        : undefined;
    if (oldKey) {
      if (!legacy.has(oldKey)) legacy.set(oldKey, result(data.get(oldKey)));
      const body = await legacy.get(oldKey);
      const start = Number(
        oldKey.slice(oldKey.lastIndexOf('#') + 1).split(':')[0],
      );
      const offset = id * TILE_BYTES + from - start;
      return { blob: body, offset };
    }
    const body = await result(data.get([url, id, lo]));
    if (!(body instanceof Blob) || body.size !== hi - lo)
      throw Error('Fragment IndexedDB incomplet.');
    return { blob: body, offset: from - lo };
  };
}

// Read a local byte range without registering a derived Blob in Chromium.
// Older caches may store one 8 MiB Blob for a whole tile. A range on its
// temporary blob: URL reads just the requested bytes and never contacts a host.
export const isStoredPart = (part) => Boolean(part.blob || part.opfs);

export async function readStoredPart(
  { blob, opfs, url, epoch, start, offset = 0, size },
  signal,
) {
  signal?.throwIfAborted();
  if (opfs) {
    try {
      const read = (await opfsAvailable()) ? opfsRead : opfsReadFallback;
      const data = await read(opfs, start, size);
      signal?.throwIfAborted();
      return new Uint8Array(data);
    } catch (error) {
      if (['NotFoundError', 'DataError'].includes(error.name))
        await repairMissingRanges(url, epoch, [[[start, size]]]);
      throw error;
    }
  }
  if (blob instanceof ArrayBuffer) return new Uint8Array(blob, offset, size);
  if (offset === 0 && size === blob.size)
    return new Uint8Array(await blob.arrayBuffer());
  if (
    typeof XMLHttpRequest === 'function' &&
    typeof URL.createObjectURL === 'function'
  ) {
    const url = URL.createObjectURL(blob);
    const xhr = new XMLHttpRequest();
    const abort = () => xhr.abort();
    try {
      xhr.open('GET', url);
      xhr.responseType = 'arraybuffer';
      xhr.setRequestHeader('Range', `bytes=${offset}-${offset + size - 1}`);
      const response = await new Promise((resolve, reject) => {
        xhr.onload = () => resolve(xhr.response);
        xhr.onerror = () => resolve(null);
        xhr.onabort = () =>
          reject(
            signal?.reason ??
              new DOMException('Lecture interrompue.', 'AbortError'),
          );
        signal?.addEventListener('abort', abort, { once: true });
        xhr.send();
      });
      if (xhr.status === 206 && response?.byteLength === size)
        return new Uint8Array(response);
      if (xhr.status === 200 && response?.byteLength === blob.size)
        return new Uint8Array(response, offset, size);
    } finally {
      signal?.removeEventListener('abort', abort);
      URL.revokeObjectURL(url);
    }
  }
  // Some browsers do not implement ranged reads for local Blob URLs.
  signal?.throwIfAborted();
  return new Uint8Array(await blob.arrayBuffer(), offset, size);
}

export async function storageParts(url, start, size) {
  try {
    const canReadOPFS = (await opfsAvailable()) || (await canReadOPFSFiles());
    const db = await database();
    if (!db) throw unavailable();
    return await transaction(
      db,
      ['pins', 'tiles', 'data', 'state'],
      'readonly',
      async (tx) => {
        const epoch = (await result(tx.objectStore('state').get('epoch'))) ?? 0;
        const read = segmentReader(tx, canReadOPFS),
          parts = [];
        function append(at, n, stored) {
          const previous = parts.at(-1);
          if (!stored && previous && !isStoredPart(previous))
            previous.size += n;
          else if (stored?.opfs && previous?.opfs === stored.opfs)
            previous.size += n;
          else parts.push({ start: at, size: n, ...stored });
        }
        for (const { id, base, lo, hi } of tilesFor(start, size)) {
          const key = [url, id];
          const [pin, list] = await Promise.all([
            result(tx.objectStore('pins').get(key)),
            result(tx.objectStore('tiles').get(key)),
          ]);
          if (pin instanceof Blob) {
            append(base + lo, hi - lo, { blob: pin, offset: lo });
            continue;
          }
          let at = lo;
          for (const piece of list ?? []) {
            if (piece[1] <= at) continue;
            if (piece[0] >= hi) break;
            const a = Math.max(at, piece[0]),
              b = Math.min(hi, piece[1]);
            if (a > at) append(base + at, a - at);
            append(base + a, b - a, await read(url, id, piece, a, epoch));
            at = b;
          }
          if (at < hi) append(base + at, hi - at);
        }
        return { parts, epoch };
      },
    );
  } catch (err) {
    recordWarning(err);
    return { parts: [{ start, size }], epoch: null };
  }
}

// Changes to fragments, pins, per-file counters, and the clear epoch are
// serialized in the same transaction across tabs. One verified read can cross
// several tiles; each uncovered byte is recorded at most once.
async function writeCoverage(db, url, total, start, bytes, epoch, sealId) {
  // A preload commit contains at most 512 KiB. Persist a byte-backed Blob
  // independent of its temporary OPFS file before that file is removed.
  if (bytes instanceof Blob) bytes = await bytes.arrayBuffer();
  const replacedTiles = [];
  const added = await transaction(
    db,
    ['data', 'tiles', 'pins', 'state'],
    'readwrite',
    async (tx) => {
      const state = tx.objectStore('state'),
        pins = tx.objectStore('pins'),
        tiles = tx.objectStore('tiles');
      const current = (await result(state.get('epoch'))) ?? 0;
      if (current !== epoch) throw cleared();
      let addedBytes = 0;
      // A last short tile that was fully covered in an old release can be sealed
      // without any network input, even though its total file size was unknown.
      const work =
        sealId === undefined
          ? tilesFor(start, bytes.byteLength)
          : [{ id: sealId, base: sealId * TILE_BYTES, lo: 0, hi: 0 }];
      for (const { id, base, lo, hi } of work) {
        const key = [url, id],
          capacity = tileSize(total, id);
        if ((await result(pins.getKey(key))) !== undefined) continue;
        const previous = (await result(tiles.get(key))) ?? [];
        // When this browser cannot access OPFS, replace only the ranges whose
        // replacement bytes are committed in this same transaction. Other
        // browsers retain access to every untouched OPFS byte.
        let replaced = 0;
        const list = [];
        for (const row of previous) {
          const [a, b, kind] = row;
          if (kind !== opfsMarker || b <= lo || a >= hi || lo === hi)
            list.push(row);
          else {
            if (a < lo) list.push([a, lo, kind]);
            if (b > hi) list.push([hi, b, kind]);
            replaced += Math.min(b, hi) - Math.max(a, lo);
          }
        }
        const fresh = missingSegments(lo, hi, list);
        const oldSize = segmentBytes(previous),
          added = segmentBytes(fresh) - replaced;
        if (!fresh.length && oldSize !== capacity) continue;
        for (const [a, b] of fresh) {
          const blob = new Blob([
            new Uint8Array(bytes, base + a - start, b - a),
          ]);
          tx.objectStore('data').put(blob, [url, id, a]);
        }
        if (replaced) {
          const durable = list
            .filter((row) => row[2] === opfsMarker)
            .map(([a, b]) => [a, b]);
          if (durable.length) state.put(durable, ['opfs', url, id]);
          else state.delete(['opfs', url, id]);
          replacedTiles.push([id, durable]);
          await addCount(state, 'opfsBytes', -replaced);
          await addCount(state, ['opfsBytes', url], -replaced);
        }
        if (fresh.length) {
          tiles.put(
            [...list, ...fresh].sort((a, b) => a[0] - b[0]),
            key,
          );
          addedBytes += added;
        }
        // Sealing the old way copied every fragment into another 8 MiB blob,
        // temporarily consuming the quota twice. Keep the original fragments
        // and record completion as metadata. Older clients can still read them.
        if (oldSize + added === capacity)
          state.put(true, ['complete', url, id, capacity]);
      }
      if (addedBytes) {
        for (const key of ['bytes', ['partial', url]])
          state.put(((await result(state.get(key))) ?? 0) + addedBytes, key);
      }
      return addedBytes;
    },
  );
  for (const [id, ranges] of replacedTiles) commitIndex(url, epoch, id, ranges);
  return added;
}

const directoryLock = 'olala-cache-metadata';
const lockDirectory = (mode, run) =>
  globalThis.navigator?.locks
    ? navigator.locks.request(directoryLock, { mode }, run)
    : run();
const lockTile = (url, id, run) =>
  navigator.locks.request('olala-cache-tile:' + JSON.stringify([url, id]), run);

async function currentEpoch(db) {
  return transaction(
    db,
    ['state'],
    'readonly',
    async (tx) => (await result(tx.objectStore('state').get('epoch'))) ?? 0,
  );
}

async function loadIndex(db, url) {
  if (!db) return null;
  return transaction(db, ['state'], 'readonly', async (tx) => {
    const state = tx.objectStore('state'),
      bounds = indexBounds(url);
    const [keys, values, epoch] = await Promise.all([
      result(state.getAllKeys(bounds)),
      result(state.getAll(bounds)),
      result(state.get('epoch')),
    ]);
    return {
      epoch: epoch ?? 0,
      tiles: new Map(keys.map((key, i) => [key[2], values[i]])),
    };
  });
}

function indexedRead(url, packets, signal, single = false) {
  if (!signal) return lookup(url, packets, signal, single);
  if (signal.aborted) return Promise.reject(signal.reason);
  // Once dispatched, the dedicated worker owns a bounded read. Allow the
  // caller to stop immediately while still observing the reply or failure.
  return new Promise((resolve, reject) => {
    const aborted = () => reject(signal.reason);
    signal.addEventListener('abort', aborted, { once: true });
    lookup(url, packets, signal, single)
      .then(resolve, reject)
      .finally(() => signal.removeEventListener('abort', aborted));
  });
}

async function lookup(url, packets, signal, single) {
  try {
    return await readOPFS(url, packets, signal, database, loadIndex, single);
  } catch (error) {
    signal?.throwIfAborted();
    if (
      ['NotFoundError', 'DataError'].includes(error.name) &&
      error.opfsEpoch !== undefined
    ) {
      // A batched gather may touch dozens of healthy shards before hitting
      // one missing file. Drop only tiles whose own backing proves incomplete.
      await repairMissingRanges(url, error.opfsEpoch, packets);
    } else if (error.name === 'AbortError' || error instanceof RangeError) {
      throw error;
    } else if (error.name !== 'NotSupportedError') {
      // Inference can still use the normal IndexedDB/HTTP path when the
      // manifest database or its worker cannot be opened.
      recordWarning(error);
    }
    return null;
  }
}

export const readOPFSRange = (url, start, size, signal) =>
  indexedRead(url, [[[start, size]]], signal, true);
export const readOPFSPackets = (url, packets, signal) =>
  indexedRead(url, packets, signal);

async function addCount(state, key, amount) {
  if (amount) state.put(((await result(state.get(key))) ?? 0) + amount, key);
}

async function repairMissingRanges(url, epoch, packets) {
  if (!url || epoch === undefined) return;
  const ends = new Map();
  for (const spans of packets)
    for (const [at, size] of spans) {
      for (const { id, base, hi } of tilesFor(at, size))
        ends.set(id, Math.max(ends.get(id) ?? 0, base + hi));
    }
  const db = await database();
  const read = (await opfsAvailable()) ? opfsRead : opfsReadFallback;
  // Check the last demanded byte of each tile again while serializing with
  // writers, so a concurrent successful repair does not lose its coverage.
  for (const [id, end] of ends) {
    const check = async () => {
      try {
        await read(opfsKey(url, epoch), end - 1, 1);
      } catch (error) {
        if (['NotFoundError', 'DataError'].includes(error.name))
          await discardDamagedTile(db, url, id, epoch);
      }
    };
    if (globalThis.navigator?.locks) await lockTile(url, id, check);
    else await check();
  }
}

async function discardDamagedTile(db, url, id, epoch) {
  await transaction(db, ['tiles', 'state'], 'readwrite', async (tx) => {
    const tiles = tx.objectStore('tiles'),
      state = tx.objectStore('state'),
      key = [url, id];
    if (((await result(state.get('epoch'))) ?? 0) !== epoch) return;
    const old = (await result(tiles.get(key))) ?? [];
    const kept = old.filter((row) => row[2] !== opfsMarker);
    const lost = segmentBytes(old) - segmentBytes(kept);
    if (!lost) return;
    if (kept.length) tiles.put(kept, key);
    else tiles.delete(key);
    state.delete(['opfs', url, id]);
    state.delete(
      IDBKeyRange.bound(['complete', url, id], ['complete', url, id, []]),
    );
    await addCount(state, 'opfsBytes', -lost);
    await addCount(state, ['opfsBytes', url], -lost);
    await addCount(state, 'bytes', -lost);
    await addCount(state, ['partial', url], -lost);
  });
  commitIndex(url, epoch, id, []);
}

// Physically write bytes before publishing their intervals. One tile record
// bounds each transaction, even when the model has thousands of tensor ranges.
function mergeMarked(records) {
  const merged = [];
  for (const row of records.sort((a, b) => a[0] - b[0])) {
    const last = merged.at(-1);
    if (row[2] === opfsMarker && last?.[2] === opfsMarker && last[1] === row[0])
      last[1] = row[1];
    else merged.push(row);
  }
  return merged;
}

async function removeLegacyPiece(tx, url, id, [lo, , legacy]) {
  const data = tx.objectStore('data');
  if (!legacy) {
    data.delete([url, id, lo]);
    return;
  }
  const state = tx.objectStore('state'),
    key = ['legacy', legacy];
  const refs = (await result(state.get(key))) ?? 1;
  if (refs > 1) state.put(refs - 1, key);
  else {
    state.delete(key);
    data.delete(legacy);
  }
}

async function commitOPFSTile(
  db,
  url,
  total,
  id,
  ranges,
  epoch,
  migrate = false,
) {
  const changed = await transaction(
    db,
    ['data', 'tiles', 'pins', 'state'],
    'readwrite',
    async (tx) => {
      const state = tx.objectStore('state'),
        tiles = tx.objectStore('tiles'),
        pins = tx.objectStore('pins'),
        key = [url, id];
      if (((await result(state.get('epoch'))) ?? 0) !== epoch) throw cleared();
      const [pin, old] = await Promise.all([
        result(pins.get(key)),
        result(tiles.get(key)),
      ]);
      const prior = old ?? [],
        size = tileSize(total, id);
      if (pin && (!migrate || missingSegments(0, size, ranges).length))
        return null;
      const before = pin ? pin.size : segmentBytes(prior);
      const list = [];
      for (const row of prior) {
        if (
          migrate &&
          row[2] !== opfsMarker &&
          !missingSegments(row[0], row[1], ranges).length
        ) {
          await removeLegacyPiece(tx, url, id, row);
        } else list.push(row);
      }
      // The caller supplies sorted disjoint ranges from a single tile. Existing
      // spans never overlap, so all the gaps can be calculated against one list.
      const fresh = ranges.flatMap(([lo, hi]) =>
        missingSegments(lo, hi, list).map(([a, b]) => [a, b, opfsMarker]),
      );
      const merged = mergeMarked([...list, ...fresh]);
      const durable = merged
        .filter((row) => row[2] === opfsMarker)
        .map(([a, b]) => [a, b]);
      const after = segmentBytes(merged),
        added = after - before;
      tiles.put(merged, key);
      state.put(durable, ['opfs', url, id]);
      if (pin) {
        pins.delete(key);
        await addCount(state, 'pinned', -pin.size);
      }
      const opfsAdded =
        segmentBytes(durable) -
        segmentBytes(prior.filter((row) => row[2] === opfsMarker));
      await addCount(state, 'opfsBytes', opfsAdded);
      await addCount(state, ['opfsBytes', url], opfsAdded);
      await addCount(state, 'bytes', added + (pin?.size ?? 0));
      await addCount(state, ['partial', url], added + (pin?.size ?? 0));
      if (after === size) state.put(true, ['complete', url, id, size]);
      return { added, durable };
    },
  );
  if (!changed) return 0;
  commitIndex(url, epoch, id, changed.durable);
  return changed.added;
}

async function saveOPFS(db, url, total, start, bytes, epoch) {
  const src = bytes instanceof Blob ? await bytes.arrayBuffer() : bytes;
  const body = new Uint8Array(src);
  for (const { id, base, lo, hi } of tilesFor(start, body.byteLength)) {
    await lockTile(url, id, () =>
      lockDirectory('shared', async () => {
        const { parts, epoch: now } = await storageParts(
          url,
          base + lo,
          hi - lo,
        );
        if (now !== epoch) throw cleared();
        const gaps = parts.filter((part) => !isStoredPart(part));
        if (!gaps.length) return;
        const key = opfsKey(url, epoch);
        for (const part of gaps) {
          const offset = part.start - start;
          await opfsWrite(
            key,
            part.start,
            body.subarray(offset, offset + part.size),
            { flush: false },
          );
        }
        await opfsFlush(key);
        await commitOPFSTile(
          db,
          url,
          total,
          id,
          gaps.map((p) => [p.start - base, p.start + p.size - base]),
          epoch,
        );
      }),
    );
  }
}

async function migrateTile(db, url, total, id, epoch, signal) {
  return lockTile(url, id, () =>
    lockDirectory('shared', async () => {
      signal?.throwIfAborted();
      const base = id * TILE_BYTES;
      const { parts, epoch: now } = await storageParts(
        url,
        base,
        tileSize(total, id),
      );
      if (now !== epoch) throw cleared();
      const legacy = parts.filter((p) => p.blob);
      if (!legacy.length) return;
      const key = opfsKey(url, epoch);
      for (const part of legacy) {
        for (let offset = 0; offset < part.size; offset += WRITE_BYTES) {
          signal?.throwIfAborted();
          const size = Math.min(WRITE_BYTES, part.size - offset);
          const bytes = await readStoredPart(
            { ...part, offset: (part.offset ?? 0) + offset, size },
            signal,
          );
          await opfsWrite(key, part.start + offset, bytes, { flush: false });
        }
      }
      await opfsFlush(key);
      const spans = legacy.map((p) => [
        p.start - base,
        p.start + p.size - base,
      ]);
      await commitOPFSTile(db, url, total, id, spans, epoch, true);
    }),
  );
}

// A completed tile replaces its legacy blobs atomically. An interrupted or
// quota-limited migration therefore retains every byte already downloaded.
export async function prepareOPFS(url, total, signal, onProgress) {
  signal?.throwIfAborted();
  if (!(await opfsAvailable())) return false;
  const db = await database();
  if (!db) return false;
  const { available, epoch } = await fileInfo(db, url, total);
  if (!available) return true;
  const index = await loadIndex(db, url);
  if (index.epoch !== epoch) throw cleared();
  let ready = [...index.tiles.values()].reduce(
    (n, rows) => n + segmentBytes(rows),
    0,
  );
  onProgress?.(ready, available);
  if (ready >= available) return true;
  const ids = await transaction(
    db,
    ['pins', 'tiles'],
    'readonly',
    async (tx) => {
      const keys = await Promise.all(
        ['pins', 'tiles'].map((name) =>
          result(tx.objectStore(name).getAllKeys(bounds(url))),
        ),
      );
      return [...new Set(keys.flat().map((key) => key[1]))].sort(
        (a, b) => a - b,
      );
    },
  );
  for (const id of ids) {
    signal?.throwIfAborted();
    const migrated = index.tiles.get(id) ?? [];
    if (!missingSegments(0, tileSize(total, id), migrated).length) continue;
    try {
      await migrateTile(db, url, total, id, epoch, signal);
    } catch (error) {
      if (error.name === 'AbortError') throw error;
      if (error.name !== 'NotSupportedError') recordWarning(error);
      return false;
    }
    const current = await transaction(db, ['state'], 'readonly', (tx) =>
      result(tx.objectStore('state').get(['opfs', url, id])),
    );
    ready += segmentBytes(current ?? []) - segmentBytes(migrated);
    onProgress?.(Math.min(ready, available), available);
  }
  return true;
}

export async function storeCoverage(url, total, start, bytes, epoch) {
  if (epoch === null || Date.now() < pauseUntil) return;
  try {
    const db = await database();
    if (!db) throw unavailable();
    if (await opfsAvailable()) {
      try {
        await saveOPFS(db, url, total, start, bytes, epoch);
      } catch (error) {
        if (error.name !== 'NotSupportedError') throw error;
        await writeCoverage(db, url, total, start, bytes, epoch);
      }
    } else await writeCoverage(db, url, total, start, bytes, epoch);
    warning = '';
  } catch (err) {
    if (err.name !== 'AbortError') recordWarning(err);
  }
}

export async function getHubStorage() {
  try {
    const backend = (await opfsAvailable()) ? 'opfs' : 'indexeddb';
    const db = await database();
    if (!db) throw unavailable();
    return await transaction(db, ['state', 'pins'], 'readonly', async (tx) => {
      const state = tx.objectStore('state');
      const [p, c, complete, oldPins, opfsBytes] = await Promise.all([
        result(state.get('pinned')),
        result(state.get('bytes')),
        result(state.getAllKeys(completeBounds())),
        result(tx.objectStore('pins').getAllKeys()),
        result(state.get('opfsBytes')),
      ]);
      // An older tab can compact a complete fragmented tile into a traditional
      // pin. The ledgers change together in that transaction; count it once.
      const compact = new Set(oldPins.map((key) => JSON.stringify(key)));
      const fragmented = complete.reduce(
        (sum, [, url, id, size]) =>
          sum + (compact.has(JSON.stringify([url, id])) ? 0 : size),
        0,
      );
      return {
        backend,
        legacyBytes: (c ?? 0) + (p ?? 0) - (opfsBytes ?? 0),
        cachedBytes: (c ?? 0) - fragmented,
        pinnedBytes: (p ?? 0) + fragmented,
        storedBytes: (c ?? 0) + (p ?? 0),
        storageWarning: warning,
      };
    });
  } catch (err) {
    recordWarning(err);
    return {
      legacyBytes: 0,
      backend: 'indexeddb',
      cachedBytes: 0,
      pinnedBytes: 0,
      storedBytes: 0,
      storageWarning: warning,
    };
  }
}

export async function clearHubStorage() {
  const db = await database();
  if (!db) throw unavailable();
  await lockDirectory('exclusive', async () => {
    // Keep the manifest when removal is denied, so the user can retry and
    // the UI does not declare existing physical weights deleted.
    const physicalBytes = await transaction(db, ['state'], 'readonly', (tx) =>
      result(tx.objectStore('state').get('opfsBytes')),
    );
    try {
      if (physicalBytes && !globalThis.navigator?.storage?.getDirectory)
        throw new DOMException(
          'Accès aux poids OPFS indisponible.',
          'NotAllowedError',
        );
      await opfsClear();
    } catch (error) {
      if (
        physicalBytes ||
        !['NotAllowedError', 'SecurityError', 'NotSupportedError'].includes(
          error.name,
        )
      )
        throw error;
    }
    await transaction(db, STORES, 'readwrite', async (tx) => {
      const state = tx.objectStore('state');
      const epoch = (await result(state.get('epoch'))) ?? 0;
      for (const name of STORES) tx.objectStore(name).clear();
      state.put(epoch + 1, 'epoch');
    });
    resetIndex();
  });
  pauseUntil = 0;
  warning = '';
}

function bounds(url) {
  return IDBKeyRange.bound([url, 0], [url, Number.MAX_SAFE_INTEGER]);
}
function completeBounds(url) {
  const prefix = url === undefined ? ['complete'] : ['complete', url];
  return IDBKeyRange.bound(prefix, [...prefix, []]);
}
async function fileInfo(db, url, total) {
  return transaction(db, ['pins', 'state'], 'readonly', async (tx) => {
    const state = tx.objectStore('state');
    const [keys, complete, partial, epoch, opfsBytes] = await Promise.all([
      result(tx.objectStore('pins').getAllKeys(bounds(url))),
      result(state.getAllKeys(completeBounds(url))),
      result(state.get(['partial', url])),
      result(state.get('epoch')),
      result(state.get(['opfsBytes', url])),
    ]);
    const ids = new Set(keys.map(([, id]) => id));
    const compactBytes = keys.reduce(
      (sum, [, id]) => sum + tileSize(total, id),
      0,
    );
    let pinned = compactBytes;
    for (const [, , id, size] of complete) {
      if (!ids.has(id)) pinned += size;
      ids.add(id);
    }
    return {
      ids,
      pinned,
      available: compactBytes + (partial ?? 0),
      legacy: compactBytes + (partial ?? 0) - (opfsBytes ?? 0),
      epoch: epoch ?? 0,
    };
  });
}
async function amount(url, total, field) {
  try {
    const db = await database();
    return db ? (await fileInfo(db, url, total))[field] : 0;
  } catch {
    return 0;
  }
}
export function pinnedAmount(url, total) {
  return amount(url, total, 'pinned');
}
export function legacyAmount(url, total) {
  return amount(url, total, 'legacy');
}
export function availableAmount(url, total) {
  return amount(url, total, 'available');
}

// Write the checked HTTP stream at its final offsets; only the metadata commit
// makes it readable. A failed or cancelled response can leave unindexed bytes
// in this epoch, which a retry safely overwrites.
async function pinOPFSGap(file, db, id, lo, hi, epoch, signal) {
  const base = id * TILE_BYTES,
    start = base + lo,
    end = base + hi,
    key = opfsKey(file.url, epoch);
  const writes = [];
  const write = async (offset, data) => {
    signal.throwIfAborted();
    const n = data.byteLength;
    if (
      !Number.isSafeInteger(offset) ||
      !Number.isSafeInteger(n) ||
      !n ||
      offset < start ||
      offset + n > end ||
      n > WRITE_BYTES
    )
      throw Error('Bloc de préchargement OPFS invalide.');
    await lockDirectory('shared', async () => {
      if ((await currentEpoch(db)) !== epoch) throw cleared();
      await opfsWrite(key, offset, data, { flush: false });
    });
    writes.push([offset - base, offset - base + n]);
  };
  await file.networkRead(start, hi - lo, signal, write);
  writes.sort((a, b) => a[0] - b[0]);
  let cursor = lo;
  for (const [a, b] of writes) {
    if (a > cursor)
      throw Error('Couverture du téléchargement OPFS incorrecte.');
    cursor = Math.max(cursor, b);
  }
  if (cursor !== hi) throw Error('Tranche de préchargement OPFS incomplète.');
  return lockDirectory('shared', async () => {
    signal.throwIfAborted();
    if ((await currentEpoch(db)) !== epoch) throw cleared();
    await opfsFlush(key);
    return commitOPFSTile(db, file.url, file.total, id, [[lo, hi]], epoch);
  });
}

export async function pinFile(file, signal, onProgress) {
  signal?.throwIfAborted();
  const db = await database();
  if (!db) throw unavailable();
  const epoch = (await fileInfo(db, file.url, file.total)).epoch;
  async function download() {
    const snapshot = await fileInfo(db, file.url, file.total);
    if (epoch !== snapshot.epoch) throw cleared();
    let done = snapshot.available;
    onProgress?.(done, file.total);
    const jobs = [];
    for (let id = 0; id < Math.ceil(file.total / TILE_BYTES); id++)
      if (!snapshot.ids.has(id)) jobs.push(id);
    const ctl = new AbortController();
    const abort = signal ? AbortSignal.any([signal, ctl.signal]) : ctl.signal;
    let next = 0;
    async function downloadTile(id) {
      const base = id * TILE_BYTES,
        size = tileSize(file.total, id);
      const gaps = await transaction(
        db,
        ['pins', 'tiles', 'state'],
        'readonly',
        async (tx) => {
          if (
            ((await result(tx.objectStore('state').get('epoch'))) ?? 0) !==
            epoch
          )
            throw cleared();
          if (
            (await result(tx.objectStore('pins').getKey([file.url, id]))) !==
            undefined
          )
            return [];
          return missingSegments(
            0,
            size,
            (await result(tx.objectStore('tiles').get([file.url, id]))) ?? [],
          );
        },
      );
      for (const [lo, hi] of gaps) {
        abort.throwIfAborted();
        if (await opfsAvailable()) {
          try {
            const added = await pinOPFSGap(file, db, id, lo, hi, epoch, abort);
            done += added;
            onProgress?.(done, file.total);
            continue;
          } catch (error) {
            if (error.name !== 'NotSupportedError') throw error;
          }
        }
        let cursor = base + lo;
        const end = base + hi;
        await file.streamRange(cursor, hi - lo, abort, async (offset, blob) => {
          abort.throwIfAborted();
          if (
            offset !== cursor ||
            !(blob instanceof Blob) ||
            !blob.size ||
            blob.size > WRITE_BYTES ||
            blob.size > end - cursor
          )
            throw Error('Bloc de préchargement invalide.');
          const added = await writeCoverage(
            db,
            file.url,
            file.total,
            offset,
            blob,
            epoch,
          );
          cursor += blob.size;
          done += added;
          onProgress?.(done, file.total);
        });
        if (cursor !== end) throw Error('Tranche de préchargement incomplète.');
      }
      if (!gaps.length)
        await writeCoverage(db, file.url, file.total, 0, null, epoch, id);
    }
    async function worker() {
      while (next < jobs.length) {
        abort.throwIfAborted();
        const id = jobs[next++];
        if (await opfsAvailable())
          await lockTile(file.url, id, () => downloadTile(id));
        else await downloadTile(id);
      }
    }
    const workers = Array.from(
      { length: Math.min(mobileMemoryMode() ? 2 : 3, jobs.length) },
      () =>
        worker().catch((err) => {
          ctl.abort(err);
          throw err;
        }),
    );
    try {
      await Promise.all(workers);
      abort.throwIfAborted();
      const final = await fileInfo(db, file.url, file.total);
      if (final.epoch !== epoch) throw cleared();
      if (final.pinned !== file.total)
        throw Error('Stockage du fichier incomplet.');
      if (done !== file.total) onProgress?.(file.total, file.total);
      pauseUntil = 0;
      warning = '';
      return file.total;
    } catch (err) {
      await Promise.allSettled(workers);
      if (err.name === 'QuotaExceededError') {
        recordWarning(err);
        throw new DOMException(
          'Espace de stockage du navigateur insuffisant. Les morceaux déjà enregistrés sont conservés.',
          'QuotaExceededError',
        );
      }
      throw err;
    }
  }
  if (globalThis.navigator?.locks)
    return navigator.locks.request(
      'olala-pin:' + file.url,
      signal ? { signal } : {},
      download,
    );
  return download();
}
