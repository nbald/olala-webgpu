import assert from 'node:assert/strict';
import { test } from 'node:test';
import { modelMemoryTarget } from '../model-memory.js';
import { ChatEngine, CONTEXT } from '../chat-engine.js';
import { readFile } from 'node:fs/promises';

const MIB = 1024 ** 2;

test('the pinned Q4 safetensors payload is split once between RAM and GPU', () => {
  const target = modelMemoryTarget({ mobile: false });
  const d = target.breakdown;
  assert.equal(target.weightBytes, 4868688892 - 128756 - 8);
  assert.equal(d.embeddingBytes, 247959552);
  assert.equal(d.headBytes, 247959552);
  assert.equal(d.fixedLayerBytes, 975254784);
  assert.equal(d.gpuWeightBytes + d.embeddingBytes, target.weightBytes);
  assert.equal(target.expertWeightBytes, 36 * 256 * 368640);
  assert.equal(target.expertCacheMiB, 3240);
  assert.equal(target.ramOnlyMiB, target.ramMiB + 3240);
  assert.equal(
    target.ramBytes,
    d.embeddingBytes +
      d.embeddingRowCacheBytes +
      d.routerBytes +
      d.stagingBytes +
      d.tokenizerReserveBytes +
      d.runtimeReserveBytes,
  );
  assert.equal(
    target.gpuBytes,
    d.gpuResidentBytes +
      d.kvGrowthBytes +
      d.prefixBytes +
      d.shaderParametersReserveBytes,
  );
  assert.ok(target.ramBytes > modelMemoryTarget({ mobile: true }).ramBytes);
});

test('each mixed cache tier needs room for the heaviest layer', async () => {
  const mixed = modelMemoryTarget({ mixed: true });
  const q4 = modelMemoryTarget();
  const profile = JSON.parse(
    await readFile(new URL('../precision-profile.json', import.meta.url)),
  );
  assert.deepEqual(profile.q8_layers, []);
  const counts = Object.values(profile.q8_experts).map(
    (ids) => new Set(ids).size,
  );
  const extra = 626688 - 368640;
  assert.equal(
    mixed.expertWeightBytes - q4.expertWeightBytes,
    counts.reduce((a, b) => a + b, 0) * extra,
  );
  assert.equal(
    mixed.expertCacheBytes - q4.expertCacheBytes,
    36 * Math.max(...counts) * extra,
  );
  assert.equal(mixed.expertCacheMiB, 3276);
  assert.equal(
    mixed.ramOnlyMiB,
    Math.ceil((mixed.ramBytes + mixed.expertCacheBytes) / MIB),
  );
});

test('adapter limits, snapshot buffer sizes and KV capacity follow engine semantics', () => {
  const small = modelMemoryTarget({ context: 800 });
  assert.equal(small.kvCapacity, 1024);
  assert.equal(small.requiredBindingBytes, 90 * MIB);
  assert.equal(modelMemoryTarget({ context: 64 }).kvCapacity, 128);
  assert.equal(modelMemoryTarget({ context: 90000 }).context, CONTEXT);
  const limited = modelMemoryTarget({ maxStorageBufferBindingSize: 128 * MIB });
  assert.equal(limited.engineContextLimit, 10922);
  assert.equal(limited.engineMaxKVBytes, 10922 * 7 * 3072 * 4);
  assert.equal(limited.context, CONTEXT);
  assert.equal(limited.requiredMaxStorageBufferBindingSize, 384 * MIB);
  assert.equal(limited.kvBytes, 2688 * MIB);
  const prefix = modelMemoryTarget({ prefixMiB: 4096 });
  assert.equal(prefix.gpuBytes, limited.gpuBytes + 4096 * MIB);
  assert.equal(prefix.requiredBindingBytes, 384 * MIB);
  assert.equal(prefix.requiredMaxBufferSize, 384 * MIB + 3072 * 4);
  for (const o of [
    { context: 0 },
    { kvFormat: 'q4' },
    { prefixMiB: -1 },
    { maxBufferSize: NaN },
  ])
    assert.throws(() => modelMemoryTarget(o), RangeError);
});

test('full 32k GPU states, prefill workspace, logits, and KV growth match live buffer requests', async (t) => {
  const bufferFlags = globalThis.GPUBufferUsage,
    stage = globalThis.GPUShaderStage;
  globalThis.GPUBufferUsage = {
    STORAGE: 1,
    COPY_SRC: 2,
    COPY_DST: 4,
    MAP_READ: 8,
  };
  globalThis.GPUShaderStage = { COMPUTE: 4 };
  t.after(() => {
    if (bufferFlags === undefined) delete globalThis.GPUBufferUsage;
    else globalThis.GPUBufferUsage = bufferFlags;
    if (stage === undefined) delete globalThis.GPUShaderStage;
    else globalThis.GPUShaderStage = stage;
  });
  for (const [kvFormat, expectedMiB, growthMiB] of [
    ['fp32', 2688, 192],
    ['fp8', 682.5, 48.75],
  ]) {
    let live = 0,
      high = 0;
    const device = {
      features: new Set(),
      limits: { maxStorageBufferBindingSize: 512 * MIB },
      addEventListener() {},
      lost: new Promise(() => {}),
      pushErrorScope() {},
      async popErrorScope() {},
      createBindGroupLayout() {},
      createShaderModule() {
        return {
          async getCompilationInfo() {
            return { messages: [] };
          },
        };
      },
      createPipelineLayout() {},
      async createComputePipelineAsync() {},
      queue: { async onSubmittedWorkDone() {} },
      createBuffer({ size }) {
        live += size;
        high = Math.max(high, live);
        return {
          size,
          destroy() {
            live -= size;
          },
        };
      },
    };
    const layers = Array.from({ length: 36 }, (_, i) =>
      i % 5 === 4 ? { 'mixer.in_proj_small.weight': 0 } : {},
    );
    const engine = new ChatEngine(
      device,
      {},
      0,
      0,
      async () => ({ layers }),
      true,
      kvFormat,
    );
    await engine.init(() => {});
    for (let p = 128; p < CONTEXT; p *= 2) await engine.growKV(p + 1);
    const target = modelMemoryTarget({ kvFormat }),
      d = target.breakdown;
    assert.equal(target.kvBytes, expectedMiB * MIB);
    assert.equal(d.kvGrowthBytes, growthMiB * MIB);
    assert.equal(
      d.prefillBytes,
      [...Object.values(engine.s), ...engine.positions].reduce(
        (sum, b) => sum + b.size,
        0,
      ),
    );
    assert.equal(
      target.kvBytes,
      engine.layers
        .filter((l) => l.attn)
        .reduce((sum, l) => sum + l.state.kv.size, 0),
    );
    assert.equal(live, d.gpuResidentBytes - d.gpuWeightBytes);
    assert.equal(high - live, d.kvGrowthBytes);
    assert.equal(engine.gpuAllocatedBytes, live);
  }
});
