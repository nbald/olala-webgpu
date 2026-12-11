// The URL is the immutable Hub identity, including its pinned revision. Ranges
// become visible through the coverage ledger only after their bytes are flushed.
const MAX_READ_BYTES = 64 * 1024 ** 2;
const WRITE_CHUNK = 512 * 1024;
export const OPFS_SHARD_BYTES = 32 * 1024 ** 2;
export const WEIGHT_DIRECTORY = 'olala-model-weights-v1';
export const DIRECTORY_LOCK = 'olala-weight-io:directory';
const WRITE_LOCK = 'olala-weight-io:write-sequence';
let worker,
  probe,
  unavailable = false,
  sequence = 0;
const pending = new Map();

export function supportsOPFS() {
  return (
    !unavailable &&
    typeof Worker === 'function' &&
    typeof globalThis.navigator?.storage?.getDirectory === 'function' &&
    typeof globalThis.navigator?.locks?.request === 'function'
  );
}

function stop(active, error) {
  if (active !== worker) return;
  worker = undefined;
  active.terminate();
  for (const { reject } of pending.values()) reject(error);
  pending.clear();
}

function connect() {
  if (!supportsOPFS())
    throw new DOMException('Stockage OPFS indisponible.', 'NotSupportedError');
  if (worker) return worker;
  const active = new Worker(new URL('./hf-opfs-worker.js', import.meta.url), {
    type: 'module',
    name: 'olala-weight-io',
  });
  worker = active;
  active.onmessage = ({ data }) => {
    const task = pending.get(data.id);
    if (!task) return;
    pending.delete(data.id);
    if (data.error) {
      const { name, message } = data.error;
      if (name === 'NotSupportedError') unavailable = true;
      task.reject(new DOMException(message, name));
    } else task.resolve(data.value);
  };
  active.onerror = () =>
    stop(active, new Error('Worker de stockage OPFS indisponible.'));
  active.onmessageerror = () =>
    stop(active, new Error('Réponse OPFS illisible.'));
  return active;
}

function request(operation, transfer = []) {
  const active = connect(),
    id = ++sequence;
  return new Promise((resolve, reject) => {
    pending.set(id, { resolve, reject });
    try {
      active.postMessage({ ...operation, id }, transfer);
    } catch (error) {
      pending.delete(id);
      reject(error);
    }
  });
}

export const fileLock = (url) => 'olala-weight-io:file:' + url;
const names = new Map();
export async function filePrefix(url) {
  let name = names.get(url);
  if (!name) {
    const digest = new Uint8Array(
      await crypto.subtle.digest('SHA-256', new TextEncoder().encode(url)),
    );
    name = Array.from(digest, (byte) =>
      byte.toString(16).padStart(2, '0'),
    ).join('');
    if (names.size >= 512) names.delete(names.keys().next().value);
    names.set(url, name);
  }
  return name;
}

export async function opfsAvailable() {
  if (!supportsOPFS()) return false;
  probe ??= Promise.resolve()
    .then(() => request({ type: 'probe' }))
    .then(
      () => true,
      () => false,
    );
  return probe;
}

function validateRange(offset, size) {
  if (
    !Number.isSafeInteger(offset) ||
    offset < 0 ||
    !Number.isSafeInteger(size) ||
    size < 1 ||
    !Number.isSafeInteger(offset + size)
  )
    throw RangeError('Plage OPFS invalide.');
}

export async function opfsRead(url, offset, size) {
  validateRange(offset, size);
  if (size > MAX_READ_BYTES) throw RangeError('Lecture OPFS trop grande.');
  return request({ type: 'read', url, offset, size });
}

// Each result follows the original span order. A packet is assembled directly
// into its final transferable buffer by positional reads in the worker.
export async function opfsReadPackets(url, packets) {
  if (!Array.isArray(packets) || !packets.length)
    throw RangeError('Lots OPFS invalides.');
  let bytes = 0;
  for (const spans of packets) {
    if (!Array.isArray(spans) || !spans.length)
      throw RangeError('Lot OPFS vide.');
    for (const span of spans) {
      if (!Array.isArray(span) || span.length !== 2)
        throw RangeError('Plage OPFS invalide.');
      validateRange(span[0], span[1]);
      bytes += span[1];
      if (bytes > MAX_READ_BYTES) throw RangeError('Lecture OPFS trop grande.');
    }
  }
  return request({ type: 'packets', url, packets });
}

let fileCapability;
export async function canReadOPFSFiles() {
  if (
    !globalThis.navigator?.storage?.getDirectory ||
    typeof FileSystemFileHandle === 'undefined' ||
    typeof FileSystemFileHandle.prototype.getFile !== 'function'
  )
    return false;
  fileCapability ??= navigator.storage.getDirectory().then(
    () => true,
    () => false,
  );
  return fileCapability;
}

// A browser can retain the same origin's OPFS files while sync handles or
// dedicated workers are unavailable. Read just the requested span from each
// persistent shard, preserving data written by an earlier session.
export async function opfsReadFallback(url, offset, size) {
  validateRange(offset, size);
  if (size > MAX_READ_BYTES) throw RangeError('Lecture OPFS trop grande.');
  if (!(await canReadOPFSFiles()))
    throw new DOMException('Fichiers OPFS indisponibles.', 'NotSupportedError');
  const read = async () => {
    const dir = await (
      await navigator.storage.getDirectory()
    ).getDirectoryHandle(WEIGHT_DIRECTORY);
    const prefix = await filePrefix(url);
    let result,
      done = 0;
    while (done < size) {
      const at = offset + done,
        inside = at % OPFS_SHARD_BYTES;
      const count = Math.min(size - done, OPFS_SHARD_BYTES - inside);
      const shard = await dir.getFileHandle(
        prefix + '-' + Math.floor(at / OPFS_SHARD_BYTES),
      );
      const file = await shard.getFile();
      if (inside + count > file.size)
        throw new DOMException('Lecture OPFS incomplète.', 'DataError');
      const bytes = await file.slice(inside, inside + count).arrayBuffer();
      if (bytes.byteLength !== count)
        throw new DOMException('Lecture OPFS incomplète.', 'DataError');
      if (count === size) return bytes;
      result ??= new Uint8Array(size);
      result.set(new Uint8Array(bytes), done);
      done += count;
    }
    return result.buffer;
  };
  if (!navigator.locks?.request) return read();
  return navigator.locks.request(DIRECTORY_LOCK, { mode: 'shared' }, () =>
    navigator.locks.request(fileLock(url), { mode: 'shared' }, read),
  );
}

export async function opfsWrite(url, offset, bytes, { flush = true } = {}) {
  let view;
  if (bytes instanceof ArrayBuffer) view = new Uint8Array(bytes);
  else if (ArrayBuffer.isView(bytes))
    view = new Uint8Array(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  else throw TypeError('Tampon OPFS invalide.');
  validateRange(offset, view.byteLength);
  const write = async () => {
    for (let i = 0; i < view.byteLength; i += WRITE_CHUNK) {
      const part = view.slice(i, i + WRITE_CHUNK);
      await request(
        {
          type: 'write',
          url,
          offset: offset + i,
          bytes: part,
          flush: flush && i + part.byteLength === view.byteLength,
        },
        [part.buffer],
      );
    }
  };
  // The worker locks individual RPCs. Order deletion with an entire large
  // logical write, including the gaps between sending two transfer buffers.
  if (view.byteLength <= WRITE_CHUNK || !supportsOPFS()) return write();
  await navigator.locks.request(WRITE_LOCK, { mode: 'shared' }, write);
}

export async function opfsFlush(url) {
  await request({ type: 'flush', url });
}

export async function opfsClear() {
  const storage = globalThis.navigator?.storage;
  const locks = globalThis.navigator?.locks;
  if (!storage?.getDirectory) return;
  const remove = async () => {
    const root = await storage.getDirectory();
    try {
      await root.removeEntry(WEIGHT_DIRECTORY, { recursive: true });
    } catch (error) {
      if (error.name !== 'NotFoundError') throw error;
    }
  };
  if (!locks?.request) return remove();
  await locks.request(WRITE_LOCK, () => locks.request(DIRECTORY_LOCK, remove));
}
