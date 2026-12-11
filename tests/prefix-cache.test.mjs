import assert from 'node:assert/strict';
import { test } from 'node:test';
import { PrefixCache } from '../prefix-cache.js';

// CPU copies here exercise checkpoint boundaries and parity independently of
// the kernels. The numeric browser test also checks a restore on a real GPU.
function fixture() {
  function buffer(size) {
    return {
      size,
      data: new Uint8Array(size),
      destroy() {
        this.destroyed = true;
      },
    };
  }
  const mamba = {
    phase: buffer(8),
    state: buffer(16),
    oldProj: buffer(12),
    kq: [buffer(8), buffer(8)],
  };
  const attention = { prev: buffer(12), kv: buffer(12288 * 6) };
  const engine = {
    d: {
      pushErrorScope() {},
      async popErrorScope() {
        return null;
      },
      createBuffer: ({ size }) => buffer(size),
      queue: { submit() {} },
      createCommandEncoder() {
        return {
          copyBufferToBuffer(src, offset, dst, at, size) {
            dst.data.set(src.data.subarray(offset, offset + size), at);
          },
          finish() {},
        };
      },
    },
    layers: [
      { attn: true, state: attention },
      { attn: false, state: mamba },
    ],
    position: 0,
    processed: [],
    lastPrediction: null,
    reset() {
      this.position = 0;
      this.processed = [];
      this.lastPrediction = null;
    },
    async growKV() {},
  };
  const cache = new PrefixCache(engine);
  return { engine, cache, mamba, attention };
}
const signal = new AbortController().signal;

test('restore the longest exact token prefix, including previous Mamba parity and the next token', async (t) => {
  globalThis.GPUBufferUsage = { COPY_SRC: 4, COPY_DST: 8 };
  t.after(() => {
    delete globalThis.GPUBufferUsage;
  });
  const { engine: e, cache, mamba, attention } = fixture();
  e.position = 2;
  e.processed = [4, 5];
  mamba.kq[1].data.fill(42);
  attention.kv.data.fill(7);
  await cache.remember(null, 2);
  e.position = 3;
  e.processed = [4, 5, 6];
  mamba.kq[0].data.fill(99);
  await cache.remember(0, 2);
  const longest = cache.bytes;
  e.reset();
  mamba.kq.forEach((k) => k.data.fill(0));
  attention.kv.data.fill(0);
  assert.deepEqual(await cache.restore([4, 5, 6], signal), {
    source: 'snapshot',
    tokens: 3,
    next: 0,
  });
  assert.equal(mamba.kq[0].data[0], 99);
  assert.equal(attention.kv.data[3 * 12288 - 1], 7);
  assert.deepEqual(await cache.restore([4, 5, 6, 7], signal), {
    source: 'live',
    tokens: 3,
    next: null,
  });
  assert.deepEqual(await cache.restore([4, 5, 7], signal), {
    source: 'snapshot',
    tokens: 2,
    next: null,
  });
  assert.equal(mamba.kq[1].data[0], 42);
  assert.deepEqual(await cache.restore([9, 5, 6], signal), {
    source: 'none',
    tokens: 0,
    next: null,
  });
  cache.setBudgetMiB((longest - 1) / 1048576);
  assert.equal(cache.entries.length, 1);
  assert.equal(cache.entries[0].system, true);
  cache.clear();
  assert.equal(cache.bytes, 0);
});

test('prefill splits at system and shared block boundaries only when storing snapshots', () => {
  const { cache } = fixture();
  assert.equal(cache.batchEnd(0, 100, 24, 23), 23);
  assert.equal(cache.batchEnd(40, 100, 24, 23), 47);
  assert.equal(cache.batchEnd(250, 400, 24, 23), 256);
  cache.setBudgetMiB(0);
  assert.equal(cache.batchEnd(250, 400, 24, 23), 274);
});
