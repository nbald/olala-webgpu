import { openHardwareGPU } from './adapter.js';

const MIB = 1024 ** 2;
const CHUNK = 16 * MIB;
const TIMEOUT_MS = 12000;
const shader = `
@group(0) @binding(0) var<storage, read_write> words: array<u32>;
@group(0) @binding(1) var<storage, read_write> mismatch: atomic<u32>;
@group(0) @binding(2) var<uniform> seed: u32;

fn pattern(i: u32) -> u32 {
  let x = i + seed;
  let mixed = (x ^ (x >> 16u)) * 0x85ebca6bu;
  return mixed ^ (mixed >> 13u);
}

@compute @workgroup_size(64)
fn writeWords(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
  for (var n = 0u; n < 4u; n++) {
    let i = (gid.x + gid.y * groups.x * 64u) * 4u + n;
    if (i < arrayLength(&words)) { words[i] = pattern(i); }
  }
}

@compute @workgroup_size(64)
fn checkWords(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
  for (var n = 0u; n < 4u; n++) {
    let i = (gid.x + gid.y * groups.x * 64u) * 4u + n;
    if (i < arrayLength(&words) && words[i] != pattern(i)) {
      atomicStore(&mismatch, 1u);
    }
  }
}`;

function expected(i, seed) {
  const x = (i + seed) >>> 0;
  const mixed = Math.imul(x ^ (x >>> 16), 0x85ebca6b);
  return (mixed ^ (mixed >>> 13)) >>> 0;
}

async function withErrorScopes(device, run) {
  device.pushErrorScope('out-of-memory');
  device.pushErrorScope('validation');
  try {
    return await run();
  } finally {
    const errors = await Promise.all([
      device.popErrorScope(),
      device.popErrorScope(),
    ]);
    const error = errors.find(Boolean);
    if (error) throw Error(error.message || 'Échec de l’allocation WebGPU.');
  }
}

// Only a few control words come back to JS. The GPU checks every word in a
// second compute pass, then the CPU verifies the result and both end words.
async function createGpuTest(device, desiredBindingBytes) {
  const U = GPUBufferUsage;
  const make = (size, usage) => device.createBuffer({ size, usage });
  const params = make(16, U.UNIFORM | U.COPY_DST);
  const mismatch = make(4, U.STORAGE | U.COPY_DST | U.COPY_SRC);
  const readback = make(12, U.COPY_DST | U.MAP_READ);
  const layout = device.createBindGroupLayout({
    entries: ['storage', 'storage', 'uniform'].map((type, binding) => ({
      binding,
      visibility: GPUShaderStage.COMPUTE,
      buffer: { type },
    })),
  });
  const pipelineLayout = device.createPipelineLayout({
    bindGroupLayouts: [layout],
  });
  const module = device.createShaderModule({ code: shader });
  const pipelines = await Promise.all(
    ['writeWords', 'checkWords'].map((entryPoint) =>
      device.createComputePipelineAsync({
        layout: pipelineLayout,
        compute: { module, entryPoint },
      }),
    ),
  );
  const blocks = [];
  const {
    maxBufferSize,
    maxStorageBufferBindingSize,
    maxComputeWorkgroupsPerDimension,
  } = device.limits;
  const chunkBytes =
    Math.floor(
      Math.min(
        CHUNK,
        maxBufferSize,
        maxStorageBufferBindingSize,
        maxComputeWorkgroupsPerDimension * 64 * 4 * 4,
      ) / 4,
    ) * 4;
  if (!chunkBytes)
    throw Error('Limites WebGPU insuffisantes pour la calibration.');
  const largeBlockSize = Math.min(
    desiredBindingBytes,
    maxStorageBufferBindingSize,
    maxBufferSize,
  );
  let retained = 0,
    largestTested = 0,
    sequence = 0,
    round = 0;

  async function exercise(block) {
    const seed = Math.imul(++sequence, 0x9e3779b1) >>> 0;
    device.queue.writeBuffer(params, 0, Uint32Array.of(seed));
    const encoder = device.createCommandEncoder();
    encoder.clearBuffer(mismatch);
    for (const pipeline of pipelines) {
      const pass = encoder.beginComputePass();
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, block.group);
      const groups = Math.ceil(block.size / (4 * 4 * 64));
      const width = Math.min(groups, maxComputeWorkgroupsPerDimension, 8192);
      pass.dispatchWorkgroups(width, Math.ceil(groups / width));
      pass.end();
    }
    encoder.copyBufferToBuffer(block.buffer, 0, readback, 0, 4);
    encoder.copyBufferToBuffer(block.buffer, block.size - 4, readback, 4, 4);
    encoder.copyBufferToBuffer(mismatch, 0, readback, 8, 4);
    device.queue.submit([encoder.finish()]);
    await readback.mapAsync(GPUMapMode.READ);
    try {
      const [first, last, bad] = new Uint32Array(readback.getMappedRange());
      if (
        bad ||
        first !== expected(0, seed) ||
        last !== expected(block.size / 4 - 1, seed)
      )
        throw Error('La vérification de la mémoire GPU a échoué.');
      block.seed = seed;
    } finally {
      readback.unmap();
    }
  }

  async function revisit() {
    // Touch older allocations while both pools are live. Only four words per
    // block leave the GPU, even when the total retained set reaches several GiB.
    const samples = blocks.length * 4;
    const buffer = make(samples * 4, U.COPY_DST | U.MAP_READ);
    const wanted = new Uint32Array(samples);
    try {
      const encoder = device.createCommandEncoder();
      let at = 0;
      for (const block of blocks) {
        const words = block.size / 4;
        const width = Math.max(1, Math.floor(words / 4));
        for (let n = 0; n < 4; n++) {
          const index = (n * width + ((round * 4099) % width)) % words;
          wanted[at] = expected(index, block.seed);
          encoder.copyBufferToBuffer(
            block.buffer,
            index * 4,
            buffer,
            at++ * 4,
            4,
          );
        }
      }
      device.queue.submit([encoder.finish()]);
      await buffer.mapAsync(GPUMapMode.READ);
      const returned = new Uint32Array(buffer.getMappedRange());
      if (returned.some((value, i) => value !== wanted[i]))
        throw Error('Le contenu de la mémoire GPU a changé.');
      buffer.unmap();
    } finally {
      buffer.destroy();
    }
  }

  return {
    get testedBindingBytes() {
      return largestTested;
    },
    async grow(target, progress) {
      // As soon as the rung can fit the engine's largest binding, exercise one
      // contiguous allocation of that size. Retire small blocks before replacing
      // them, keeping the simultaneous allocation within the requested rung.
      const needLarge =
        largeBlockSize > chunkBytes &&
        largestTested < largeBlockSize &&
        target >= largeBlockSize;
      if (needLarge) {
        while (target - retained < largeBlockSize) {
          const block = blocks.pop();
          retained -= block.size;
          block.buffer.destroy();
        }
      }
      while (retained < target) {
        const size =
          needLarge && largestTested < largeBlockSize
            ? largeBlockSize
            : Math.min(chunkBytes, target - retained);
        const buffer = make(size, U.STORAGE | U.COPY_SRC);
        const group = device.createBindGroup({
          layout,
          entries: [buffer, mismatch, params].map((buffer, binding) => ({
            binding,
            resource: { buffer },
          })),
        });
        const block = { buffer, group, size };
        blocks.push(block);
        await exercise(block);
        retained += size;
        largestTested = Math.max(largestTested, size);
        progress();
      }
    },
    async sample() {
      await revisit();
      const block = blocks[round++ % blocks.length];
      const started = performance.now();
      await exercise(block);
      return {
        bytes: block.size,
        ms: Math.max(0.01, performance.now() - started),
      };
    },
  };
}

function targetBytes(mib) {
  if (!Number.isSafeInteger(mib) || mib < 0 || !Number.isSafeInteger(mib * MIB))
    throw RangeError('Budget de calibration invalide.');
  return mib * MIB;
}

export function createMemoryProbe({ signal, modelTarget } = {}) {
  let worker, ramRequest, device, gpu, stopMeasurement, timer, closed;
  let maxBufferSize = 0,
    maxStorageBufferBindingSize = 0;
  let ramBytes = 0,
    gpuBytes = 0;
  const stopOnAbort = () => close(signal.reason);
  function close(
    reason = new DOMException('Calibration arrêtée.', 'AbortError'),
  ) {
    if (closed) return;
    closed = reason ?? new DOMException('Calibration arrêtée.', 'AbortError');
    clearTimeout(timer);
    signal?.removeEventListener('abort', stopOnAbort);
    worker?.terminate();
    device?.destroy();
    ramRequest?.reject(closed);
    stopMeasurement?.(closed);
    ramRequest = worker = gpu = device = undefined;
  }
  function progress() {
    if (closed || !stopMeasurement) return;
    clearTimeout(timer);
    timer = setTimeout(
      () =>
        close(
          new DOMException(
            'La lecture ou l’écriture mémoire ne répond plus.',
            'TimeoutError',
          ),
        ),
      TIMEOUT_MS,
    );
  }
  function check() {
    if (closed) throw closed;
  }

  function requestRam(message) {
    check();
    if (!worker) {
      worker = new Worker(
        new URL('./memory-probe-worker.js', import.meta.url),
        {
          type: 'module',
          name: 'Calibration RAM Olala',
        },
      );
      worker.onerror = ({ message }) =>
        close(Error(message || 'Le worker RAM a été interrompu.'));
      worker.onmessageerror = () =>
        close(Error('Réponse du worker RAM illisible.'));
      worker.onmessage = ({ data }) => {
        if (data.progress) {
          progress();
          return;
        }
        const task = ramRequest;
        ramRequest = undefined;
        if (data.error) task?.reject(Error(data.error));
        else task?.resolve(data.result);
      };
    }
    return new Promise((resolve, reject) => {
      ramRequest = { resolve, reject };
      worker.postMessage(message);
    });
  }

  async function run(ram, vram) {
    const started = performance.now();
    if (vram && !device) {
      let opened;
      const binding = modelTarget?.requiredBindingBytes ?? 0;
      try {
        opened = await openHardwareGPU((adapter) => {
          maxBufferSize = adapter.limits?.maxBufferSize ?? 0;
          maxStorageBufferBindingSize =
            adapter.limits?.maxStorageBufferBindingSize ?? 0;
          if (!binding) return {};
          return {
            requiredLimits: {
              maxStorageBufferBindingSize: Math.min(
                maxBufferSize,
                maxStorageBufferBindingSize,
                binding,
              ),
              maxBufferSize: Math.min(
                maxBufferSize,
                modelTarget.requiredBufferBytes,
              ),
            },
          };
        });
      } catch (error) {
        throw Object.assign(new Error(error.message), {
          stopReason: 'gpu-unavailable',
        });
      }
      if (closed) {
        opened.device.destroy();
        check();
      }
      device = opened.device;
      device.lost.then((info) =>
        close(Error(info.message || 'Accès au GPU perdu.')),
      );
      device.addEventListener('uncapturederror', (event) =>
        close(Error(event.error.message)),
      );
      gpu = await withErrorScopes(device, () => createGpuTest(device, binding));
      progress();
    }
    check();
    // Zero selects an isolated GPU phase. Leave the RAM worker uncreated so
    // the competing pool is entirely absent from this measurement.
    if (ram > ramBytes) await requestRam({ type: 'grow', target: ram });
    check();
    if (vram > gpuBytes)
      await withErrorScopes(device, () => gpu.grow(vram, progress));
    check();
    // For a joint test both pools stay live while their samples are measured.
    const cpuSample = ram ? await requestRam({ type: 'sample' }) : null;
    progress();
    const gpuSample = vram
      ? await withErrorScopes(device, () => gpu.sample())
      : null;
    check();
    ramBytes = ram;
    gpuBytes = vram;
    const rate = (sample) =>
      sample ? (((2 * sample.bytes) / MIB) * 1000) / sample.ms : 0;
    return {
      ramMiB: ram / MIB,
      gpuMiB: vram / MIB,
      elapsedMs: performance.now() - started,
      ramMs: cpuSample?.ms ?? 0,
      gpuMs: gpuSample?.ms ?? 0,
      ramMiBPerSecond: rate(cpuSample),
      gpuMiBPerSecond: rate(gpuSample),
      maxBufferSize,
      maxStorageBufferBindingSize,
      testedBindingBytes: gpu?.testedBindingBytes ?? 0,
    };
  }

  async function measure({ ramMiB, gpuMiB }) {
    check();
    if (stopMeasurement)
      throw Error('Un palier de calibration est déjà en cours.');
    const ram = targetBytes(ramMiB),
      vram = targetBytes(gpuMiB);
    if (ram < ramBytes || vram < gpuBytes)
      throw RangeError('Les paliers doivent croître.');
    const stopped = new Promise((_, reject) => {
      stopMeasurement = reject;
    });
    progress();
    try {
      return await Promise.race([stopped, run(ram, vram)]);
    } catch (error) {
      close(error);
      throw error;
    } finally {
      clearTimeout(timer);
      stopMeasurement = undefined;
    }
  }

  if (signal?.aborted) close(signal.reason);
  else signal?.addEventListener('abort', stopOnAbort, { once: true });
  return { measure, close };
}
