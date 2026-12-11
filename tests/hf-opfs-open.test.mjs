// Exercise the real browser filesystem, delaying just the returned read handle.
import test from 'node:test';
import { inBrowser } from './storage-browser-harness.mjs';

async function stalledNativeOpen() {
  const url = 'synthetic-immutable-checkpoint#test';
  const raw = await import('/hf-opfs.js');
  const chunk = 512 * 1024;
  const source = Uint8Array.from({ length: 3 * chunk + 91 }, (_, i) => i % 251);
  const expected = (bytes, start) =>
    new Uint8Array(bytes).every((v, i) => v === (start + i) % 251);
  const check = (ok, detail) => {
    if (!ok) throw Error(detail);
  };
  const visit = Number(new URL(location.href).searchParams.get('visit') || '1');
  if (visit === 1) {
    await raw.opfsWrite(url, 0, source);
    return { next: 2 };
  }

  const NativeWorker = Worker;
  const events = [];
  let active, done;
  const closed = new Promise((resolve) => {
    done = resolve;
  });
  function installTestHooks() {
    const create = FileSystemFileHandle.prototype.createSyncAccessHandle;
    const close = FileSystemSyncAccessHandle.prototype.close;
    const slice = Blob.prototype.slice;
    let release, delayed;
    FileSystemFileHandle.prototype.createSyncAccessHandle = async function (
      options,
    ) {
      const handle = await create.call(this, options);
      if (options?.mode !== 'read-only' || delayed) return handle;
      delayed = handle;
      return new Promise((resolve) => {
        release = () => resolve(handle);
      });
    };
    FileSystemSyncAccessHandle.prototype.close = function () {
      const value = close.call(this);
      if (this === delayed) self.postMessage({ test: 'closed' });
      return value;
    };
    Blob.prototype.slice = function (start, end, type) {
      self.postMessage({ test: 'slice', size: end - start });
      return slice.call(this, start, end, type);
    };
    self.addEventListener(
      'message',
      (event) => {
        if (event.data.test !== 'release') return;
        event.stopImmediatePropagation();
        release();
      },
      { capture: true },
    );
  }
  globalThis.Worker = class extends NativeWorker {
    constructor(script, options) {
      const body =
        'import ' +
        JSON.stringify(String(script)) +
        ';(' +
        installTestHooks.toString() +
        ')();';
      const object = URL.createObjectURL(
        new Blob([body], { type: 'text/javascript' }),
      );
      super(object, options);
      URL.revokeObjectURL(object);
      active = this;
      this.addEventListener('message', ({ data }) => {
        if (!data.test) return;
        events.push(data);
        if (data.test === 'closed') done();
      });
    }
  };

  const offset = 17,
    size = 2 * chunk + 5;
  const read = await raw.opfsRead(url, offset, size);
  check(
    read.byteLength === size && expected(read, offset),
    'Could not read while native handle was pending',
  );
  check(
    events.every((e) => e.test === 'slice') &&
      events.reduce((sum, e) => sum + e.size, 0) === size,
    'Fallback did not read exactly the requested bytes',
  );
  check(
    events.length >= 3 && events.every((e) => e.size <= chunk),
    'Fallback allocated an oversized slice',
  );
  // While the underlying open is still pending, many layer-sized groups of
  // ordered reads can use the same snapshot without queueing behind the grant.
  for (let layer = 0; layer < 36; layer++) {
    const packets = Array.from({ length: 6 }, (_, i) => [
      [1000 * layer + i, 256],
    ]);
    const values = await raw.opfsReadPackets(url, packets);
    check(
      values.every(
        (bytes, i) =>
          bytes.byteLength === 256 && expected(bytes, packets[i][0][0]),
      ),
      'Stalled shard blocked or corrupted a later packet',
    );
  }
  active.postMessage({ test: 'release' });
  await closed;

  // The outstanding native request cannot claim the file indefinitely after it
  // resolves. A subsequent writer must be able to acquire and flush the shard.
  await raw.opfsWrite(url, 109, Uint8Array.of(9, 8, 7), { flush: false });
  await raw.opfsFlush(url);
  const rows = await raw.opfsReadPackets(url, [
    [
      [109, 3],
      [8000, 128],
    ],
  ]);
  const value = new Uint8Array(rows[0]);
  check(
    value.length === 131 &&
      String(value.slice(0, 3)) === '9,8,7' &&
      expected(value.subarray(3), 8000),
    'A subsequent write or scatter read failed',
  );
  await raw.opfsClear();
  return { success: true };
}

test('a stalled OPFS read handle uses bounded file slices and closes its late grant before a subsequent write', () =>
  inBrowser(stalledNativeOpen));
