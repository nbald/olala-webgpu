import assert from 'node:assert/strict';
import test from 'node:test';
import { createMemoryProbe } from '../memory-probe.js';
import { inBrowser } from './storage-browser-harness.mjs';

async function measureGpuWithoutRam() {
  const { createMemoryProbe } = await import('/memory-probe.js');
  window.Worker = class {
    constructor() {
      throw Error('La phase GPU a démarré le worker RAM.');
    }
  };
  const binding = 72 * 1024 ** 2;
  const probe = createMemoryProbe({
    modelTarget: {
      requiredBindingBytes: binding,
      requiredBufferBytes: binding,
    },
  });
  try {
    for (const gpuMiB of [1, 2, 72, 80, 80]) {
      const result = await probe.measure({ ramMiB: 0, gpuMiB });
      if (
        result.ramMiB ||
        result.ramMiBPerSecond ||
        result.ramMs ||
        result.gpuMiB !== gpuMiB ||
        !(result.gpuMiBPerSecond > 0) ||
        result.maxStorageBufferBindingSize < binding ||
        result.maxBufferSize < binding ||
        (gpuMiB >= 72 && result.testedBindingBytes !== binding)
      )
        throw Error('Invalid GPU-only measurement');
    }
    return { success: true };
  } finally {
    probe.close();
  }
}

test(
  'GPU-only stages grow and repeat without constructing a RAM worker',
  {
    skip: process.env.OLALA_TEST_PROBE_GPU !== '1',
  },
  () =>
    inBrowser(
      measureGpuWithoutRam,
      '',
      process.platform === 'linux'
        ? [
            '--ozone-platform=x11',
            '--enable-features=Vulkan',
            '--use-angle=vulkan',
          ]
        : [],
    ),
);

function replace(t, object, key, value) {
  const original = Object.getOwnPropertyDescriptor(object, key);
  Object.defineProperty(object, key, { configurable: true, value });
  t.after(() =>
    original
      ? Object.defineProperty(object, key, original)
      : delete object[key],
  );
}

test('cancelling an unresponsive RAM worker releases it and rejects the current step', async (t) => {
  let worker;
  replace(
    t,
    globalThis,
    'Worker',
    class {
      constructor() {
        worker = this;
      }
      postMessage() {}
      terminate() {
        this.terminated = true;
      }
    },
  );
  const ctl = new AbortController();
  const session = createMemoryProbe({ signal: ctl.signal });
  const pending = session.measure({ ramMiB: 1, gpuMiB: 0 });
  await assert.rejects(
    session.measure({ ramMiB: 2, gpuMiB: 0 }),
    /déjà en cours/,
  );
  ctl.abort();
  await assert.rejects(pending, { name: 'AbortError' });
  assert.equal(worker.terminated, true);
  await assert.rejects(session.measure({ ramMiB: 1, gpuMiB: 0 }), {
    name: 'AbortError',
  });
});

test('closing while the hardware device opens destroys the late device', async (t) => {
  let allow, began, disposed;
  const requested = new Promise((resolve) => {
    began = resolve;
  });
  const released = new Promise((resolve) => {
    disposed = resolve;
  });
  const wait = new Promise((resolve) => {
    allow = resolve;
  });
  replace(t, globalThis, 'isSecureContext', true);
  replace(t, navigator, 'gpu', {
    requestAdapter: async () => ({
      info: { isFallbackAdapter: false },
      requestDevice() {
        began();
        return wait;
      },
    }),
  });
  const session = createMemoryProbe();
  const pending = session.measure({ ramMiB: 0, gpuMiB: 1 });
  await requested;
  session.close();
  await assert.rejects(pending, { name: 'AbortError' });
  allow({ destroy: disposed });
  await released;
});

test('a stalled allocation terminates the worker after the deadline', async (t) => {
  let expire,
    terminated = false;
  t.mock.method(globalThis, 'setTimeout', (callback) => {
    expire = callback;
    return 0;
  });
  replace(
    t,
    globalThis,
    'Worker',
    class {
      postMessage() {}
      terminate() {
        terminated = true;
      }
    },
  );
  const session = createMemoryProbe();
  const pending = session.measure({ ramMiB: 1, gpuMiB: 0 });
  expire();
  await assert.rejects(pending, { name: 'TimeoutError' });
  assert.ok(terminated);
});
