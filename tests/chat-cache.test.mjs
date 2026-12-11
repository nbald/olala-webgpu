import { test } from 'node:test';
import assert from 'node:assert/strict';
import { ChatEngine, emptyStats } from '../chat-engine.js';
import { defaultMemoryBudgets, mobileMemoryMode } from '../memory-budget.js';
import { monitorMemory } from '../memory-gauges.js';

test('cache presets select numeric ceilings from approximate RAM', () => {
  for (const deviceGiB of [null, 0.5, 2])
    assert.deepEqual(defaultMemoryBudgets(deviceGiB), {
      gpuMiB: 128,
      ramMiB: 256,
    });
  assert.deepEqual(defaultMemoryBudgets(4), { gpuMiB: 384, ramMiB: 768 });
  assert.deepEqual(defaultMemoryBudgets(8), { gpuMiB: 768, ramMiB: 1536 });
  assert.deepEqual(defaultMemoryBudgets(8, true), { gpuMiB: 64, ramMiB: 128 });
  assert.ok(mobileMemoryMode({ userAgent: 'Mozilla/5.0 (Linux; Android 14)' }));
  assert.ok(mobileMemoryMode({ platform: 'MacIntel', maxTouchPoints: 5 }));
  assert.equal(mobileMemoryMode({ platform: 'Linux x86_64', maxTouchPoints: 2 }), false);
});

test('gauges use browser cache allocations and refresh without fetching', (t) => {
  const nodes = new Map();
  const mockDocument = {
    addEventListener() {},
    getElementById(id) {
      if (!nodes.has(id)) nodes.set(id, { setAttribute() {} });
      return nodes.get(id);
    },
  };
  const previousDocument = globalThis.document,
    previousWindow = globalThis.window;
  globalThis.document = mockDocument;
  globalThis.window = { addEventListener() {} };
  t.after(() => {
    if (previousDocument) globalThis.document = previousDocument;
    else delete globalThis.document;
    if (previousWindow) globalThis.window = previousWindow;
    else delete globalThis.window;
  });
  t.mock.method(globalThis, 'setInterval', () => 1);
  const network = t.mock.method(globalThis, 'fetch', () => {
    throw Error('Unexpected request');
  });
  let engine;
  const render = monitorMemory(
    () => engine,
    () => 128,
    () => 256,
    () => (engine ? 4 * 2 ** 20 : 0),
  );
  assert.equal(nodes.get('ram-meter').max, 256 * 2 ** 20);
  assert.equal(nodes.get('embedding-allocation').hidden, true);
  engine = {
    gpuExpertCapacityBytes: 128 * 2 ** 20,
    residentBytes: 0,
    gpuAllocatedBytes: 48 * 2 ** 20,
    cache: {
      gpu: { bytes: 3 * 2 ** 20 },
      ram: { bytes: 2 * 2 ** 20, limit: 256 * 2 ** 20 },
    },
  };
  render();
  assert.equal(nodes.get('ram-meter').value, 2 * 2 ** 20);
  assert.match(nodes.get('ram-values').textContent, /254 Mio libres/);
  assert.match(nodes.get('gpu-values').textContent, /125 Mio libres/);
  assert.match(nodes.get('gpu-allocation').textContent, /48 Mio/);
  assert.match(nodes.get('embedding-allocation').textContent, /4 Mio/);
  assert.equal(network.mock.callCount(), 0);
});

test('layer partition preserves hot experts across a sweep and reuses RAM on a GPU miss', async () => {
  const d = { lost: new Promise(() => {}), addEventListener() {} };
  const engine = new ChatEngine(d, {}, 64, 128, async (route) => {
    const count = route.split('/').at(-1).split(',').length;
    return new ArrayBuffer(368640 * count);
  });
  engine.upload = (data) => ({
    size: data.byteLength,
    destroy() {
      this.destroyed = true;
    },
  });
  engine.cache.gpu.limit = 36 * 368640;
  engine.cache.ram.limit = 36 * 368640 * 2;
  async function get(layer, ids, sequence) {
    const stats = emptyStats();
    const { buffers, retired } = await engine.cache.get(
      layer,
      ids,
      sequence.map((ids) => ({ ids })),
      stats,
    );
    assert.equal(buffers.length, ids.length);
    for (const b of retired) b.destroy();
    return stats;
  }
  await get(0, [1, 2], [[1, 2], [1]]);
  await get(1, [8, 9], [[8, 9]]);
  const hot = await get(0, [1], [[1]]);
  assert.equal(hot.gpu, 1);
  const warm = await get(0, [2], [[2]]);
  assert.equal(warm.ram, 1);
  assert.equal(warm.net, 0);
});

test('memory readings track buffer lifetimes and the active expert budget', async (t) => {
  const previousUsage = globalThis.GPUBufferUsage;
  globalThis.GPUBufferUsage = { STORAGE: 128, COPY_SRC: 4, COPY_DST: 8 };
  t.after(() => {
    if (previousUsage === undefined) delete globalThis.GPUBufferUsage;
    else globalThis.GPUBufferUsage = previousUsage;
  });
  const lost = Promise.withResolvers();
  const device = {
    lost: lost.promise,
    addEventListener() {},
    createBuffer: ({ size }) => ({ size, destroy() {} }),
  };
  const engine = new ChatEngine(
    device,
    {},
    64,
    128,
    async () => new ArrayBuffer(1),
  );
  const fixed = engine.buffer(128);
  const hot = engine.buffer(64, false);
  engine.cache.gpu.layers[0].set(0, hot);
  engine.cache.gpu.bytes = hot.size;
  engine.reader = { size: 16 };
  engine.prefixCache.bytes = 32;
  engine.mixed = false;
  assert.equal(engine.gpuAllocatedBytes, 240);
  engine.configure(80, 128, false);
  assert.equal(engine.gpuAllocatedBytes, 240);
  assert.equal(engine.gpuExpertCapacityBytes, 80 * 2 ** 20);

  // Failed promotion must restore the smaller tier budget immediately.
  engine.residentBanks = true;
  engine.layers = [{}];
  assert.equal(await engine.prepareExperts('auto'), 'tiered');
  let loadingCapacity;
  const mode = await engine.prepareExperts('resident', undefined, () => {
    loadingCapacity = engine.gpuExpertCapacityBytes;
  });
  assert.equal(loadingCapacity, 36 * 256 * 368640);
  assert.equal(mode, 'tiered');
  assert.equal(engine.gpuExpertCapacityBytes, 80 * 2 ** 20);
  engine.releaseBuffer(fixed);
  assert.equal(engine.gpuAllocatedBytes, 48);
  lost.resolve({ message: 'test' });
  await lost.promise;
  assert.equal(engine.gpuAllocatedBytes, 0);
});

test('resizing each tier preserves hot entries and releases only evicted GPU buffers', (t) => {
  const d = { lost: new Promise(() => {}), addEventListener() {} };
  const engine = new ChatEngine(d, {}, 64, 128, async () => {});
  engine.mixed = false;
  t.mock.method(engine, 'reset', () => {});
  const { gpu, ram, frequency } = engine.cache;
  const a = { size: 400000, destroy: t.mock.fn() };
  const b = { size: 600000, destroy: t.mock.fn() };
  const c = { size: 600000, destroy: t.mock.fn() };
  frequency[0][2] = 10;
  gpu.retain(
    0,
    [
      [1, a],
      [2, b],
    ],
    frequency[0],
  );
  gpu.retain(1, [[1, c]], frequency[1]);
  const warm = new ArrayBuffer(b.size);
  ram.retain(
    0,
    [
      [1, new ArrayBuffer(a.size)],
      [2, warm],
    ],
    frequency[0],
  );

  engine.configure(128, 256, false);
  assert.equal(gpu.layers[0].get(1), a);
  assert.equal(ram.layers[0].get(2), warm);
  assert.equal(gpu.bytes, 1600000);
  assert.equal(ram.bytes, 1000000);

  // At 24 MiB each layer can retain 699,050 bytes, which fits either expert.
  engine.configure(24, 256, false);
  assert.deepEqual([...gpu.layers[0].values()], [b]);
  assert.equal(gpu.layers[1].get(1), c);
  assert.equal(gpu.bytes, b.size + c.size);
  assert.equal(a.destroy.mock.callCount(), 1);
  assert.equal(ram.bytes, 1000000);
  engine.configure(24, 24, false);
  assert.deepEqual([...ram.layers[0].values()], [warm]);
  assert.equal(ram.bytes, warm.byteLength);
  assert.equal(b.destroy.mock.callCount(), 0);
  assert.equal(c.destroy.mock.callCount(), 0);

  engine.configure(24, 24, true);
  assert.equal(engine.cache.gpu.bytes, 0);
  assert.equal(engine.cache.ram.bytes, 0);
  assert.equal(a.destroy.mock.callCount(), 1);
  assert.equal(b.destroy.mock.callCount(), 1);
  assert.equal(c.destroy.mock.callCount(), 1);
  assert.equal(engine.reset.mock.callCount(), 1);
});
