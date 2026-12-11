import {
  DIRECTORY_LOCK,
  OPFS_SHARD_BYTES as SHARD,
  WEIGHT_DIRECTORY,
  fileLock,
  filePrefix,
} from './hf-opfs.js';

// OPFS implementations can charge quota for a file's logical length. A distant
// range in a multi-GiB safetensors file grows only its own shard.
const MAX_OPEN_SHARDS = 64;
const IDLE_MS = 400;
const LEASE_MS = 2500;
const OPEN_MS = 1500;
const FILE_READ_MS = 15000;
const SNAPSHOT_CHUNK = 512 * 1024;
const slowShards = new Map();
const leases = new Map();
const writeFailures = new Map();

function closeShard(lease, entry) {
  if (!entry.handle) return;
  try {
    if (entry.dirty) entry.handle.flush();
  } catch (error) {
    writeFailures.set(lease.url, error);
    throw error;
  } finally {
    entry.handle.close();
  }
}

function retire(lease) {
  if (leases.get(lease.url) === lease) leases.delete(lease.url);
  clearTimeout(lease.timer);
  lease.retired = true;
  if (!lease.users) lease.release();
}

function newLease(url) {
  let ready, failed, release;
  const opened = new Promise((resolve, reject) => {
    ready = resolve;
    failed = reject;
  });
  const ended = new Promise((resolve) => {
    release = resolve;
  });
  const lease = {
    url,
    opened,
    release,
    handles: new Map(),
    users: 0,
    tail: Promise.resolve(),
  };
  leases.set(url, lease);
  // Default-mode access handles are exclusive. Hold the per-URL lock across
  // nearby operations, avoiding lock IPC for every token or expert. The outer
  // shared lock keeps directory removal ordered with every open shard.
  navigator.locks
    .request(DIRECTORY_LOCK, { mode: 'shared' }, () =>
      navigator.locks.request(fileLock(url), async () => {
        const root = await navigator.storage.getDirectory();
        lease.dir = await root.getDirectoryHandle(WEIGHT_DIRECTORY, {
          create: true,
        });
        lease.name = await filePrefix(url);
        lease.deadline = performance.now() + LEASE_MS;
        ready();
        await ended;
        for (const entry of lease.handles.values()) {
          try {
            closeShard(lease, entry);
          } catch {
            /* The next flush reports failures from idle writeback. */
          }
        }
        lease.handles.clear();
      }),
    )
    .catch((error) => {
      failed(error);
      retire(lease);
    });
  return lease;
}

function checkSupport() {
  if (
    !navigator.locks?.request ||
    !navigator.storage?.getDirectory ||
    typeof FileSystemFileHandle === 'undefined' ||
    typeof FileSystemFileHandle.prototype.createSyncAccessHandle !== 'function'
  )
    throw new DOMException(
      'Accès synchrone OPFS indisponible.',
      'NotSupportedError',
    );
}

async function probe() {
  checkSupport();
  await navigator.locks.request(
    DIRECTORY_LOCK,
    { mode: 'shared' },
    async () => {
      const root = await navigator.storage.getDirectory();
      const dir = await root.getDirectoryHandle(WEIGHT_DIRECTORY, {
        create: true,
      });
      const name = 'probe-' + crypto.randomUUID();
      const file = await dir.getFileHandle(name, { create: true });
      try {
        (await file.createSyncAccessHandle()).close();
      } finally {
        await dir.removeEntry(name);
      }
    },
  );
}

async function withLease(url, run) {
  if (typeof url !== 'string' || !url)
    throw TypeError('Identité de fichier OPFS invalide.');
  checkSupport();
  let lease = leases.get(url);
  if (lease && performance.now() >= lease.deadline) {
    retire(lease);
    lease = undefined;
  }
  lease ??= newLease(url);
  clearTimeout(lease.timer);
  lease.users++;
  // Serialize local tasks as one can wait for a new shard to open. Keep a shard
  // alive while another packet is waiting for an earlier positional read.
  const task = lease.tail.then(async () => {
    await lease.opened;
    return run(lease);
  });
  lease.tail = task.catch(() => {});
  try {
    return await task;
  } finally {
    lease.users--;
    if (!lease.users) {
      if (lease.retired || performance.now() >= lease.deadline) retire(lease);
      else
        lease.timer = setTimeout(
          () => retire(lease),
          Math.min(IDLE_MS, lease.deadline - performance.now()),
        );
    }
  }
}

function withDeadline(promise, ms, onLate) {
  return new Promise((resolve, reject) => {
    let expired = false;
    const timer = setTimeout(() => {
      expired = true;
      reject(
        new DOMException('Le stockage OPFS ne répond pas.', 'TimeoutError'),
      );
    }, ms);
    promise.then(
      (value) => {
        clearTimeout(timer);
        if (expired) onLate?.(value);
        else resolve(value);
      },
      (error) => {
        clearTimeout(timer);
        reject(error);
      },
    );
  });
}

async function openReadHandle(file) {
  try {
    return await file.createSyncAccessHandle({ mode: 'read-only' });
  } catch (error) {
    if (!(error instanceof TypeError)) throw error;
    return file.createSyncAccessHandle();
  }
}

async function openShard(lease, id, create) {
  const name = lease.name + '-' + id;
  if (create) {
    const file = await lease.dir.getFileHandle(name, { create: true });
    return { handle: await file.createSyncAccessHandle(), writable: true };
  }
  let file;
  if (performance.now() >= (slowShards.get(name) ?? 0)) {
    slowShards.delete(name);
    try {
      file = await withDeadline(lease.dir.getFileHandle(name), OPEN_MS);
      const handle = await withDeadline(openReadHandle(file), OPEN_MS, (late) =>
        late.close(),
      );
      return { handle };
    } catch (error) {
      if (
        ![
          'TimeoutError',
          'NoModificationAllowedError',
          'NotSupportedError',
        ].includes(error.name)
      )
        throw error;
      // An unresolved native open must not keep an inference request and its
      // Web Lock pending. A late grant is closed by the callback above.
      if (slowShards.size >= 256)
        slowShards.delete(slowShards.keys().next().value);
      slowShards.set(name, performance.now() + 30000);
    }
  }
  file ??= await withDeadline(lease.dir.getFileHandle(name), FILE_READ_MS);
  return { snapshot: await withDeadline(file.getFile(), FILE_READ_MS) };
}

async function shard(lease, id, create) {
  let entry = lease.handles.get(id);
  if (entry) {
    lease.handles.delete(id);
    if (create && !entry.writable) {
      closeShard(lease, entry);
      entry = undefined;
    }
  }
  if (!entry) {
    if (lease.handles.size === MAX_OPEN_SHARDS) {
      const [key, oldest] = lease.handles.entries().next().value;
      lease.handles.delete(key);
      closeShard(lease, oldest);
    }
    entry = await openShard(lease, id, create);
  }
  lease.handles.set(id, entry);
  return entry;
}

async function readSnapshot(file, at, target) {
  if (at + target.length > file.size)
    throw new DOMException('Lecture OPFS incomplète.', 'DataError');
  for (let i = 0; i < target.length; i += SNAPSHOT_CHUNK) {
    const size = Math.min(SNAPSHOT_CHUNK, target.length - i);
    const data = await withDeadline(
      file.slice(at + i, at + i + size).arrayBuffer(),
      FILE_READ_MS,
    );
    if (data.byteLength !== size)
      throw new DOMException('Lecture OPFS incomplète.', 'DataError');
    target.set(new Uint8Array(data), i);
  }
}

function checkWriteback(lease) {
  const failure = writeFailures.get(lease.url);
  if (failure) {
    writeFailures.delete(lease.url);
    throw failure;
  }
}

function flush(lease) {
  checkWriteback(lease);
  for (const entry of lease.handles.values()) {
    if (entry.dirty) {
      entry.handle.flush();
      entry.dirty = false;
    }
  }
}

function validate(offset, size) {
  if (
    !Number.isSafeInteger(offset) ||
    offset < 0 ||
    !Number.isSafeInteger(size) ||
    size < 1 ||
    !Number.isSafeInteger(offset + size)
  )
    throw RangeError('Plage OPFS invalide.');
}

function visitShards(offset, size, fn) {
  let dest = 0;
  while (dest < size) {
    const at = offset + dest;
    const inside = at % SHARD;
    const count = Math.min(SHARD - inside, size - dest);
    fn(Math.floor(at / SHARD), inside, dest, count);
    dest += count;
  }
}

async function readPackets(lease, packets) {
  const groups = new Map(),
    results = [];
  let total = 0;
  for (const spans of packets) {
    let size = 0;
    for (const [offset, count] of spans) {
      validate(offset, count);
      size += count;
    }
    total += size;
    if (!size || total > 64 * 1024 ** 2)
      throw RangeError('Taille du lot OPFS invalide.');
    const bytes = new Uint8Array(size);
    results.push(bytes.buffer);
    let pos = 0;
    for (const [offset, count] of spans) {
      visitShards(offset, count, (id, at, dest, length) => {
        let reads = groups.get(id);
        if (!reads) groups.set(id, (reads = []));
        reads.push({
          at,
          bytes: bytes.subarray(pos + dest, pos + dest + length),
        });
      });
      pos += count;
    }
  }
  for (const [id, reads] of groups) {
    const { handle, snapshot } = await shard(lease, id, false);
    for (const { at, bytes } of reads) {
      if (snapshot) {
        await readSnapshot(snapshot, at, bytes);
        continue;
      }
      let done = 0;
      while (done < bytes.length) {
        const count = handle.read(done ? bytes.subarray(done) : bytes, {
          at: at + done,
        });
        if (
          !Number.isInteger(count) ||
          count < 1 ||
          count > bytes.length - done
        )
          throw new DOMException('Lecture OPFS incomplète.', 'DataError');
        done += count;
      }
    }
  }
  return results;
}

async function write(lease, { offset, bytes, flush: commit }) {
  if (!(bytes instanceof Uint8Array) || bytes.length > 512 * 1024)
    throw RangeError('Bloc d’écriture OPFS invalide.');
  validate(offset, bytes.length);
  checkWriteback(lease);
  const pieces = [];
  visitShards(offset, bytes.length, (id, at, dest, count) =>
    pieces.push({ id, at, dest, count }),
  );
  for (const { id, at, dest, count } of pieces) {
    const entry = await shard(lease, id, true);
    entry.dirty = true;
    let done = 0;
    while (done < count) {
      const n = entry.handle.write(bytes.subarray(dest + done, dest + count), {
        at: at + done,
      });
      if (!Number.isInteger(n) || n < 1 || n > count - done)
        throw new DOMException(
          'Écriture OPFS incomplète.',
          'QuotaExceededError',
        );
      done += n;
    }
  }
  if (commit) flush(lease);
}

self.onmessage = async ({ data }) => {
  try {
    if (data.type === 'probe') {
      await probe();
      self.postMessage({ id: data.id });
      return;
    }
    const value = await withLease(data.url, async (lease) => {
      switch (data.type) {
        case 'read':
          return (await readPackets(lease, [[[data.offset, data.size]]]))[0];
        case 'packets':
          return readPackets(lease, data.packets);
        case 'write':
          return write(lease, data);
        case 'flush':
          return flush(lease);
        default:
          throw TypeError('Opération OPFS inconnue.');
      }
    });
    self.postMessage(
      { id: data.id, value },
      Array.isArray(value) ? value : value ? [value] : [],
    );
  } catch (err) {
    self.postMessage({
      id: data.id,
      error: { name: err.name || 'Error', message: err.message || String(err) },
    });
  }
};
