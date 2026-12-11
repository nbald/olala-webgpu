import assert from 'node:assert/strict';
import test from 'node:test';
import { openHardwareGPU } from '../adapter.js';

function installGPU(t, requestAdapter) {
  for (const [object, key, value] of [
    [globalThis, 'isSecureContext', true],
    [navigator, 'gpu', { requestAdapter }],
  ]) {
    const original = Object.getOwnPropertyDescriptor(object, key);
    Object.defineProperty(object, key, { configurable: true, value });
    t.after(() =>
      original
        ? Object.defineProperty(object, key, original)
        : delete object[key],
    );
  }
}

test('uses hardware compatibility compute when core is unavailable or software-only', async (t) => {
  const options = [],
    device = {},
    info = { isFallbackAdapter: false };
  installGPU(t, async (choice) => {
    options.push(choice);
    if (!choice) return null;
    if (choice.featureLevel !== 'compatibility')
      return { info: { isFallbackAdapter: true } };
    return {
      info,
      requestDevice: async (descriptor) => {
        assert.deepEqual(descriptor, {
          requiredLimits: { maxStorageBuffersPerShaderStage: 8 },
        });
        return device;
      },
    };
  });
  assert.deepEqual(
    await openHardwareGPU(() => ({
      requiredLimits: { maxStorageBuffersPerShaderStage: 8 },
    })),
    { device, info },
  );
  assert.equal(options.length, 3);
});

test('reports software-only adapters without allocating a device', async (t) => {
  installGPU(t, async () => ({ isFallbackAdapter: true }));
  await assert.rejects(
    openHardwareGPU(() => assert.fail()),
    /logiciel/,
  );
});
