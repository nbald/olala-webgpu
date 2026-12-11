// The small IndexedDB records index only durable OPFS bytes. An in-memory
// index lets inference serve repeated weight reads without opening transactions.
import { missingSegments, tilesFor } from './hf-coverage.js';
import {
  opfsRead,
  opfsReadPackets,
  opfsAvailable,
  canReadOPFSFiles,
  opfsReadFallback,
} from './hf-opfs.js';

const manifests = new Map();
let notices;
const name = 'olala-weight-coverage-v1';
export const opfsMarker = 0;
export const opfsKey = (url, epoch) => url + '#olala-epoch=' + epoch;

export function indexBounds(url) {
  const prefix = ['opfs', url];
  return IDBKeyRange.bound(prefix, [...prefix, []]);
}

function apply(change) {
  if (!change.url) {
    manifests.clear();
    return;
  }
  // Broadcast delivery can lag behind a newer local commit. Invalidating
  // another tab's cached manifest avoids applying out-of-order snapshots.
  manifests.delete(change.url);
}

function channel() {
  if (!notices && typeof BroadcastChannel === 'function') {
    notices = new BroadcastChannel(name);
    notices.onmessage = ({ data }) => apply(data);
  }
  return notices;
}

export function resetIndex() {
  manifests.clear();
  channel()?.postMessage({});
}

export function commitIndex(url, epoch, id, ranges) {
  const item = manifests.get(url);
  if (item?.value?.epoch === epoch) {
    if (ranges.length) item.value.tiles.set(id, ranges);
    else item.value.tiles.delete(id);
  } else manifests.delete(url);
  channel()?.postMessage({ url });
}

async function manifest(url, db, snapshot) {
  channel();
  let item = manifests.get(url);
  if (!item) {
    item = {};
    manifests.set(url, item);
    item.promise = Promise.resolve(db())
      .then((database) => snapshot(database, url))
      .then((value) => {
        if (!value && manifests.get(url) === item) manifests.delete(url);
        item.value = value;
        return value;
      });
    item.promise.catch(() => {
      if (manifests.get(url) === item) manifests.delete(url);
    });
  }
  return item.value || item.promise;
}

function covered(tiles, start, size) {
  for (const { id, lo, hi } of tilesFor(start, size)) {
    const list = tiles.get(id);
    if (!list || missingSegments(lo, hi, list).length) return false;
  }
  return true;
}

export async function readOPFS(
  url,
  packets,
  signal,
  db,
  snapshot,
  single = false,
) {
  signal?.throwIfAborted();
  const sync = await opfsAvailable();
  if (!sync && (!single || !(await canReadOPFSFiles()))) return null;
  const m = await manifest(url, db, snapshot);
  if (!m) return null;
  for (const spans of packets) {
    for (const [start, size] of spans) {
      if (!covered(m.tiles, start, size)) return null;
    }
  }
  signal?.throwIfAborted();
  const key = opfsKey(url, m.epoch);
  let bytes;
  try {
    const read = sync ? opfsRead : opfsReadFallback;
    bytes = single
      ? await read(key, ...packets[0][0])
      : await opfsReadPackets(key, packets);
  } catch (error) {
    error.opfsEpoch = m.epoch;
    throw error;
  }
  signal?.throwIfAborted();
  return bytes;
}
