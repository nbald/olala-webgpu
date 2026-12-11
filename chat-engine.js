import { kernels, kvShaderSource } from './shaders.js';
import { openHardwareGPU } from './adapter.js';
import { PrefixCache } from './prefix-cache.js';
import { matSubgroupSource } from './gpu-matvec.js';
import { DirectModel } from './hf-model.js';
import { defaultMemoryBudgets, mobileMemoryMode } from './memory-budget.js';

const HIDDEN = 1536,
  LAYERS = 36,
  VOCAB = 151936,
  HEAD_CHUNK = 8192;
export const CONTEXT = 32768,
  BATCH = 24;
const EXPERT_BYTES = { 4: 368640, 8: 626688 },
  MIB = 1024 * 1024;
const BANK_BYTES = 256 * EXPERT_BYTES[4];
function kvTokenBytes(format) {
  if (format === 'fp32') return 3072 * 4;
  // 3,072 E4M3FN components plus one FP32 value scale for each of 12 KV heads.
  if (format === 'fp8') return 3072 + 12 * 4;
  throw Error('Format de cache KV inconnu : ' + format);
}
const TILES = Math.ceil(VOCAB / 1024);

// Give each layer a share of the persistent budget. A prompt can touch hundreds
// of distinct experts in one layer; it must not evict the other 35 layers.
class Tier {
  constructor(bytes) {
    this.bytes = 0;
    this.limit = bytes;
    this.layers = Array.from({ length: LAYERS }, () => new Map());
  }
  resize(bytes, frequency) {
    const previous = this.limit;
    this.limit = bytes;
    const retired = [];
    if (bytes < previous) {
      for (const [layer, entries] of this.layers.entries()) {
        if (entries.size)
          retired.push(...this.retain(layer, [], frequency[layer]));
      }
    }
    return retired;
  }
  retain(layer, additions, scores) {
    const entries = this.layers[layer],
      candidates = new Map([...entries, ...additions]);
    for (const v of entries.values()) this.bytes -= v.size ?? v.byteLength;
    entries.clear();
    let remaining = this.limit / LAYERS;
    const retired = [];
    for (const [id, value] of [...candidates].sort(
      (a, b) => scores[b[0]] - scores[a[0]],
    )) {
      const n = value.size ?? value.byteLength;
      if (n <= remaining) {
        entries.set(id, value);
        remaining -= n;
        this.bytes += n;
      } else retired.push(value);
    }
    return retired;
  }
}
class ChatCache {
  constructor(engine, gpuMiB, ramMiB) {
    this.engine = engine;
    this.gpu = new Tier(gpuMiB * MIB);
    this.ram = new Tier(ramMiB * MIB);
    this.frequency = Array.from(
      { length: LAYERS },
      () => new Float32Array(256),
    );
  }
  async get(layer, ids, routes, stats, signal, onTransfer) {
    const score = this.frequency[layer];
    // Recent routes count more. Apply the same exponential decay in prefill and decode.
    const decay = 0.98;
    const keep = decay ** routes.length;
    for (let i = 0; i < score.length; i++) score[i] *= keep;
    routes.forEach((route, t) => {
      const w = decay ** (routes.length - 1 - t);
      for (const id of route.ids) score[id] += w;
    });
    const slots = new Map(),
      host = new Map(),
      missing = [];
    for (const id of ids) {
      const b = this.gpu.layers[layer].get(id);
      if (b) {
        slots.set(id, b);
        stats.gpu++;
        continue;
      }
      const data = this.ram.layers[layer].get(id);
      if (data) {
        host.set(id, data);
        stats.ram++;
      } else missing.push(id);
    }
    if (missing.length) {
      onTransfer?.(layer + 1, missing.length);
      const start = performance.now();
      const packets = [];
      for (const bits of [4, 8]) {
        const chosen = missing.filter(
          (id) => this.engine.bits(layer, id) === bits,
        );
        for (let i = 0; i < chosen.length; i += 24) {
          const ids = chosen.slice(i, i + 24);
          const route =
            (bits === 8 ? 'experts8/' : 'experts/') +
            layer +
            '/' +
            ids.join(',');
          packets.push(
            this.engine.readModel(route, false, signal, stats).then((blob) => ({
              ids,
              blob,
              bits,
            })),
          );
        }
      }
      for (const { ids, blob, bits } of await Promise.all(packets)) {
        const size = EXPERT_BYTES[bits];
        if (blob.byteLength !== ids.length * size)
          throw Error('Paquet d’experts incomplet');
        stats.net += ids.length;
        stats.bytes += blob.byteLength;
        for (const [i, id] of ids.entries()) {
          const data = blob.slice(i * size, (i + 1) * size);
          host.set(id, data);
        }
      }
      stats.httpMs += performance.now() - start;
      onTransfer?.(layer + 1, 0);
    }
    this.ram.retain(layer, host, score);
    for (const [id, data] of host) {
      const b = this.engine.upload(data, false);
      slots.set(id, b);
    }
    stats.q8 += ids.filter((id) => this.engine.bits(layer, id) === 8).length;
    const retired = this.gpu.retain(layer, slots, score);
    return { buffers: ids.map((id) => slots.get(id)), retired };
  }
}
export function emptyStats() {
  return {
    gpu: 0,
    ram: 0,
    net: 0,
    bytes: 0,
    httpMs: 0,
    q8: 0,
    originHits: 0,
    originMisses: 0,
  };
}

function selectExperts(logits, bias) {
  const scores = Array.from(logits, (n) => 1 / (1 + Math.exp(-n)));
  const ids = scores
    .map((_, i) => i)
    .sort((a, b) => scores[b] + bias[b] - (scores[a] + bias[a]) || a - b)
    .slice(0, 6);
  const sum = ids.reduce((s, i) => s + scores[i], 0);
  return {
    ids,
    probs: Float32Array.from(ids, (i) => (scores[i] * 2.45) / sum),
  };
}
const asFloat = new Float32Array(1),
  asBits = new Uint32Array(asFloat.buffer);
function bf16(n) {
  asBits[0] = n << 16;
  return asFloat[0];
}

function routerBias(bytes, layout) {
  return new Float32Array(bytes, 4 * layout['mlp.expert_bias'], 256).slice();
}

export class ChatEngine {
  static async open(
    onProgress = () => {},
    gpuMiB,
    ramMiB,
    signal,
    onCreate,
    readModel,
    pagedWeights = mobileMemoryMode(),
    kvFormat = 'fp32',
  ) {
    const tokenBytes = kvTokenBytes(kvFormat);
    const { device, info } = await openHardwareGPU((adapter) => {
      const binding = Math.min(
        CONTEXT * tokenBytes,
        adapter.limits.maxStorageBufferBindingSize,
        adapter.limits.maxBufferSize,
      );
      return {
        requiredFeatures: adapter.features.has('subgroups') ? ['subgroups'] : [],
        requiredLimits: {
          maxStorageBuffersPerShaderStage: 8,
          maxStorageBufferBindingSize: binding,
          maxBufferSize: Math.min(
            adapter.limits.maxBufferSize,
            Math.max(256 * MIB, binding + tokenBytes),
          ),
        },
      };
    });
    const engine = new ChatEngine(
      device,
      info,
      gpuMiB,
      ramMiB,
      readModel,
      pagedWeights,
      kvFormat,
    );
    try {
      onCreate?.(engine);
      signal?.throwIfAborted();
      await engine.init(onProgress, signal);
      return engine;
    } catch (e) {
      device.destroy();
      throw e;
    }
  }
  constructor(
    device, info, gpuMiB, ramMiB, readModel,
    pagedWeights = mobileMemoryMode(), kvFormat = 'fp32',
  ) {
    if (!readModel) {
      const source = new DirectModel();
      source.setPagedWeights(pagedWeights);
      readModel = source.get.bind(source);
    }
    this.readModel = readModel;
    this.d = device;
    this.info = info;
    this.pagedWeights = pagedWeights;
    this.kvFormat = kvFormat;
    this.kvTokenBytes = kvTokenBytes(kvFormat);
    this.weightPage = null;
    this.pipelines = {};
    this.params = new Map();
    this.groups = new Map();
    this.prefixCache = new PrefixCache(this);
    this.bufferIds = new WeakMap();
    this.storageBufferBytes = 0;
    this.deviceLost = false;
    this.nextBufferId = 1;
    this.embeddingCache = new Map();
    this.contextLimit = Math.min(
      CONTEXT,
      Math.floor(
        (device.limits?.maxStorageBufferBindingSize ?? 128 * MIB) /
          this.kvTokenBytes,
      ),
    );
    this.kvCapacity = 128;
    this.resident = false;
    this.loadingResidentExperts = false;
    this.residentBytes = 0;
    this.residentFallback = '';
    this.layers = [];
    this.head = [];
    const defaults = defaultMemoryBudgets();
    this.cache = new ChatCache(
      this,
      gpuMiB ?? defaults.gpuMiB,
      ramMiB ?? defaults.ramMiB,
    );
    this.position = 0;
    this.lastPrediction = null;
    this.processed = [];
    this.failure = null;
    device.lost.then((r) => {
      this.deviceLost = true;
      this.failure = 'Le périphérique WebGPU a été fermé. ' + r.message;
    });
    device.addEventListener('uncapturederror', (e) => {
      this.failure = e.error.message;
    });
  }
  // Logical sizes of the chat's live buffers. Prefix snapshots and readback
  // use their own WebGPU usages and are counted separately from storage buffers.
  get gpuAllocatedBytes() {
    if (this.deviceLost) return 0;
    return (
      this.storageBufferBytes +
      this.prefixCache.bytes +
      (this.reader?.size ?? 0)
    );
  }
  get gpuExpertCapacityBytes() {
    return this.resident || this.loadingResidentExperts
      ? LAYERS * BANK_BYTES
      : this.cache.gpu.limit;
  }
  buffer(size, cacheBindings = true) {
    const buffer = this.d.createBuffer({
      size,
      usage:
        GPUBufferUsage.STORAGE |
        GPUBufferUsage.COPY_SRC |
        GPUBufferUsage.COPY_DST,
    });
    this.bufferIds.set(buffer, cacheBindings ? this.nextBufferId++ : undefined);
    this.storageBufferBytes += buffer.size;
    return buffer;
  }
  releaseBuffer(buffer) {
    if (this.bufferIds.delete(buffer)) this.storageBufferBytes -= buffer.size;
    buffer.destroy();
  }
  upload(data, cacheBindings = true) {
    const b = this.buffer(data.byteLength, cacheBindings);
    try {
      this.d.queue.writeBuffer(b, 0, data);
      return b;
    } catch (error) {
      this.releaseBuffer(b);
      throw error;
    }
  }
  constants(...values) {
    const key = values.join(',');
    if (!this.params.has(key))
      this.params.set(key, this.upload(new Uint32Array(values)));
    return this.params.get(key);
  }
  async init(progress, signal) {
    const d = this.d;
    this.fastMat =
      d.features.has('subgroups') &&
      navigator.gpu.wgslLanguageFeatures?.has('subgroup_id');
    d.pushErrorScope('validation');
    this.tiledPrefill = this.fastMat;
    for (const [label, k] of Object.entries(kernels)) {
      if (k.requiresSubgroups && !this.fastMat) continue;
      const layout = d.createBindGroupLayout({
        entries: k.types.map((type, binding) => ({
          binding,
          visibility: GPUShaderStage.COMPUTE,
          buffer: { type },
        })),
      });
      const source = kvShaderSource(label, k.source, this.kvFormat);
      const module = d.createShaderModule({
        label,
        code: label === 'mat' && this.fastMat ? matSubgroupSource : source,
      });
      const err = (await module.getCompilationInfo()).messages.find(
        (m) => m.type === 'error',
      );
      if (err)
        throw Error(
          label + ' WGSL, ligne ' + err.lineNum + ' · ' + err.message,
        );
      this.pipelines[label] = await d.createComputePipelineAsync({
        label,
        layout: d.createPipelineLayout({ bindGroupLayouts: [layout] }),
        compute: {
          module, entryPoint: 'main',
          ...(label === 'aSoftmaxLong' && Math.min(
            d.limits.maxComputeWorkgroupSizeX, d.limits.maxComputeInvocationsPerWorkgroup,
          ) < 256 ? { constants: { lanes: 128 } } : {}),
        },
      });
    }
    const manifest = await this.readModel('manifest', true, signal);
    this.revision = manifest.revision;
    this.source = manifest.source;
    this.residentBanks = manifest.residentBanks === true;
    this.q8 = new Set(manifest.q8 || []);
    this.mixed = false;
    const lengths = {
      x: 1536,
      mixed: 1536,
      delta: 1536,
      big: 11776,
      small: 132,
      mixerY: 4608,
      bc: 1024,
      scores: 48 * this.contextLimit,
      query: 48 * 128,
      attentionParts: Math.ceil(this.contextLimit / 128) * 4608,
      latentShared: 1920,
      expertH: 6 * 768,
      ids: 6,
      tiles: 2 * TILES,
      token: 1,
      expertY: 6 * 384,
      logits: 256,
      probs: 6,
      merged: 1920,
      lm: VOCAB,
      hiddenBatch: BATCH * 1536,
      mixedBatch: BATCH * 1536,
      latentBatch: BATCH * 1920,
      routerBatch: BATCH * 256,
      probsBatch: BATCH * 6,
      bigBatch: BATCH * 11776,
      smallBatch: BATCH * 132,
      mixerBatch: BATCH * 4608,
      deltaBatch: BATCH * HIDDEN,
      mergedBatch: BATCH * 1920,
    };
    this.s = Object.fromEntries(
      Object.entries(lengths).map(([n, len]) => [n, this.buffer(len * 4)]),
    );
    this.positions = Array.from({ length: BATCH }, () => this.buffer(4));
    this.states = [];
    for (let i = 0; i < LAYERS; i++) {
      const layout = manifest.layers[i];
      let bank, bias;
      if (!this.pagedWeights) {
        progress('Chargement de la couche ' + (i + 1) + ' / 36');
        const bytes = await this.readModel('fixed/' + i, false, signal);
        bank = this.upload(bytes);
        bias = routerBias(bytes, layout);
      }
      const attn = 'mixer.in_proj_small.weight' in layout;
      const state = attn
        ? {
            prev: this.buffer(3072 * 4),
            kv: this.buffer(this.kvCapacity * this.kvTokenBytes),
          }
        : {
            phase: this.buffer(48 * 32 * 4),
            state: this.buffer(48 * 64 * 128 * 4),
            oldProj: this.buffer(6288 * 4),
            kq: [this.buffer(49152 * 4), this.buffer(49152 * 4)],
          };
      // KV entries are overwritten before use after a reset. Keep them out of
      // the clear list so resetting a long conversation costs constant time.
      this.states.push(...(attn ? [state.prev] : Object.values(state).flat()));
      this.layers.push({ layout, bank, bias, attn, state });
    }
    if (!this.pagedWeights) {
      for (let first = 0; first < VOCAB; first += HEAD_CHUNK) {
        progress(
          'Projection du vocabulaire · ' +
            Math.floor((100 * first) / VOCAB) + ' %',
        );
        this.head.push(
          this.upload(await this.readModel('head/' + first, false, signal)),
        );
      }
    }
    await d.queue.onSubmittedWorkDone();
    const err = await d.popErrorScope();
    if (err) throw Error(err.message);
    this.reader = d.createBuffer({
      size: VOCAB * 4,
      usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    });
  }
  async loadWeightPage(route, stats, signal, layer) {
    signal.throwIfAborted();
    const bytes = await this.readModel(route, false, signal, stats);
    // The preceding page's commands have already been submitted. Drain their
    // staging memory so a slow GPU cannot accumulate many layers of uploads.
    await this.d.queue.onSubmittedWorkDone();
    signal.throwIfAborted();
    if (this.failure) throw Error(this.failure);
    if (!this.weightPage || this.weightPage.size < bytes.byteLength) {
      if (this.weightPage) {
        this.groups.clear();
        this.releaseBuffer(this.weightPage);
        this.weightPage = null;
      }
      this.d.pushErrorScope('out-of-memory');
      let page, error;
      try {
        page = this.buffer(bytes.byteLength);
      } finally {
        error = await this.d.popErrorScope();
      }
      if (error) {
        if (page) this.releaseBuffer(page);
        throw Error('Mémoire GPU insuffisante pour charger une couche du modèle.');
      }
      this.weightPage = page;
      signal.throwIfAborted();
    }
    if (layer && !layer.bias) layer.bias = routerBias(bytes, layer.layout);
    this.d.queue.writeBuffer(this.weightPage, 0, bytes);
    return this.weightPage;
  }
  bits(layer, id) {
    return this.mixed && this.q8.has(layer * 256 + id) ? 8 : 4;
  }
  configure(hot, warm, mixed) {
    if (this.mixed === mixed) {
      const retired = this.cache.gpu.resize(hot * MIB, this.cache.frequency);
      for (const buffer of retired) this.releaseBuffer(buffer);
      this.cache.ram.resize(warm * MIB, this.cache.frequency);
      return;
    }
    if (this.resident) this.dropResident();
    this.prefixCache.clear();
    this.reset();
    this.mixed = mixed;
    for (const layer of this.cache.gpu.layers)
      for (const b of layer.values()) this.releaseBuffer(b);
    this.cache = new ChatCache(this, hot, warm);
  }
  dropResident() {
    this.groups.clear();
    for (const layer of this.layers) {
      if (layer.experts) this.releaseBuffer(layer.experts);
      layer.experts = null;
    }
    this.resident = false;
    this.residentBytes = 0;
  }
  async prepareExperts(mode, signal, onProgress) {
    const usable = this.residentBanks && !this.mixed;
    const reportedGiB = globalThis.navigator?.deviceMemory;
    const fitsAuto =
      this.cache.gpu.limit >= LAYERS * BANK_BYTES &&
      Number.isFinite(reportedGiB) &&
      reportedGiB >= 8;
    const requested =
      usable && (mode === 'resident' || (mode === 'auto' && fitsAuto));
    if (!requested) {
      if (this.resident) this.dropResident();
      this.residentFallback =
        mode === 'tiered'
          ? ''
          : this.mixed
            ? 'Profil mixte à la demande'
            : !usable
              ? 'Experts distants à la demande'
              : 'Budgets des caches par niveaux';
      return 'tiered';
    }
    if (this.resident) return 'resident';
    if (mode === 'auto' && this.residencyFailed) return 'tiered';
    this.residentFallback = '';
    // Avoid retaining the old tiered GPU working set during promotion.
    for (const entries of this.cache.gpu.layers) {
      for (const buffer of entries.values()) this.releaseBuffer(buffer);
      entries.clear();
    }
    this.cache.gpu.bytes = 0;
    // The complete Q4 bank replaces both copies on unified-memory GPUs.
    for (const entries of this.cache.ram.layers) entries.clear();
    this.cache.ram.bytes = 0;
    this.loadingResidentExperts = true;
    try {
      for (const [i, layer] of this.layers.entries()) {
        signal?.throwIfAborted();
        onProgress?.(
          'Experts Q4 en mémoire GPU · couche ' + (i + 1) + ' / ' + LAYERS,
        );
        const bytes = await this.readModel('bank/' + i, false, signal);
        if (bytes.byteLength !== BANK_BYTES)
          throw Error('Banque Q4 incomplète');
        this.d.pushErrorScope('out-of-memory');
        let error;
        try {
          layer.experts = this.buffer(BANK_BYTES);
        } finally {
          error = await this.d.popErrorScope();
        }
        if (error)
          throw Error('Mémoire GPU insuffisante pour tous les experts');
        // Check allocation before the upload; submitting a write to an invalid
        // buffer would also emit a validation error and poison the tier fallback.
        this.d.queue.writeBuffer(layer.experts, 0, bytes);
        await this.d.queue.onSubmittedWorkDone();
        if (this.failure) throw Error(this.failure);
        this.residentBytes += BANK_BYTES;
      }
      this.resident = true;
      this.residencyFailed = false;
      return 'resident';
    } catch (error) {
      this.dropResident();
      if (signal?.aborted || this.failure) throw error;
      this.residencyFailed = true;
      this.residentFallback = error.message;
      return 'tiered';
    } finally {
      this.loadingResidentExperts = false;
    }
  }
  async growKV(needed) {
    if (needed <= this.kvCapacity) return;
    const capacity = Math.min(
      this.contextLimit,
      Math.max(needed, this.kvCapacity * 2),
    );
    // Grow one layer at a time. Even if a later allocation fails, the earlier
    // layers retain a valid copy of the live prefix and can be reused on retry.
    this.groups.clear();
    for (const layer of this.layers) {
      if (!layer.attn || layer.state.kv.size >= capacity * this.kvTokenBytes)
        continue;
      this.d.pushErrorScope('out-of-memory');
      let next, error;
      try {
        next = this.buffer(capacity * this.kvTokenBytes);
      } finally {
        error = await this.d.popErrorScope();
      }
      if (error) {
        if (next) this.releaseBuffer(next);
        throw Error(
          'Mémoire GPU insuffisante pour agrandir le contexte à ' +
            capacity +
            ' tokens.',
        );
      }
      if (this.position) {
        const encoder = this.d.createCommandEncoder();
        encoder.copyBufferToBuffer(
          layer.state.kv,
          0,
          next,
          0,
          this.position * this.kvTokenBytes,
        );
        this.d.queue.submit([encoder.finish()]);
        await this.d.queue.onSubmittedWorkDone();
      }
      this.releaseBuffer(layer.state.kv);
      layer.state.kv = next;
    }
    this.kvCapacity = capacity;
  }
  reset() {
    const encoder = this.d.createCommandEncoder();
    for (const b of this.states) encoder.clearBuffer(b);
    this.d.queue.submit([encoder.finish()]);
    this.position = 0;
    this.lastPrediction = null;
    this.processed = [];
  }
  dispatch(pass, name, buffers, nx, ny = 1) {
    const pipe = this.pipelines[name];
    pass.setPipeline(pipe);
    const ids = buffers.map((buffer) => this.bufferIds.get(buffer));
    // Short-lived expert buffers never enter this cache.
    const key = ids.includes(undefined) ? null : name + ':' + ids.join(',');
    let group = key === null ? null : this.groups.get(key);
    if (!group) {
      group = this.d.createBindGroup({
        layout: pipe.getBindGroupLayout(0),
        entries: buffers.map((buffer, binding) => ({
          binding,
          resource: { buffer },
        })),
      });
      if (key !== null) this.groups.set(key, group);
    }
    pass.setBindGroup(0, group);
    pass.dispatchWorkgroups(nx, ny);
  }
  mat(
    pass,
    bank,
    input,
    output,
    rows,
    cols,
    fmt,
    w,
    sc = 0,
    b = 0,
    dest = 0,
    act = 0,
  ) {
    this.dispatch(
      pass,
      'mat',
      [bank, input, output, this.constants(fmt, cols, w, sc, b, 0, dest, act)],
      this.fastMat ? Math.ceil(rows / 4) : rows,
    );
  }
  matrix(pass, L, name, input, output, rows, cols, fmt = 8) {
    const get = (key) => L.layout[name + '.' + key];
    this.mat(
      pass,
      L.bank,
      input,
      output,
      rows,
      cols,
      fmt,
      get('weight'),
      get('scales'),
      get('biases'),
    );
  }
  geo(pass, L, i, which, input, output, count = 1, delta = this.s.delta) {
    const name = 'geodesic_' + which + '.';
    this.dispatch(
      pass,
      'geo',
      [
        input,
        delta,
        output,
        L.bank,
        this.constants(L.layout[name + 'scale'], L.layout[name + 'bias'], i),
      ],
      count,
    );
  }
  mamba(pass, L, pos) {
    const s = this.s,
      st = L.state;
    const fields = [
      'B_norm.norm.weight',
      'C_norm.norm.weight',
      'dt_bias',
      'B_bias',
      'C_bias',
      'in_proj_mimo_x',
      'in_proj_mimo_z',
      'out_proj_mimo',
      'D',
    ];
    const p = this.constants(...fields.map((f) => L.layout['mixer.' + f]));
    const curr = st.kq[pos % 2],
      prev = st.kq[1 - (pos % 2)];
    this.dispatch(pass, 'mNorm', [s.big, L.bank, p, s.bc], 8);
    this.dispatch(pass, 'mAngles', [s.big, L.bank, p, st.phase], 48);
    this.dispatch(pass, 'mKeys', [s.bc, st.phase, L.bank, p, curr], 768);
    this.dispatch(
      pass,
      'mStep',
      [s.big, st.oldProj, curr, prev, st.state, L.bank, p, s.mixerY],
      3072,
    );
  }
  attention(pass, L, pos, posBuffer, smallReady = false) {
    const s = this.s,
      st = L.state;
    const p = this.constants(
      ...['q_norm.norm.weight', 'k_norm.norm.weight', 'softmax_scaler'].map(
        (k) => L.layout['mixer.' + k],
      ),
    );
    if (!smallReady)
      this.matrix(
        pass,
        L,
        'mixer.in_proj_small',
        s.x,
        s.small,
        132,
        HIDDEN,
        16,
      );
    this.dispatch(
      pass,
      'aKV',
      [s.big, s.small, L.bank, p, posBuffer, st.prev, st.kv],
      12,
    );
    if (pos >= 512) {
      if (this.fastMat) {
        this.dispatch(pass, 'aQuery', [s.big, L.bank, p, s.query], 48);
        this.dispatch(
          pass,
          'aScoreWide',
          [s.query, st.kv, L.bank, p, posBuffer, s.scores],
          48,
          Math.ceil((pos + 1) / 8),
        );
      } else {
        this.dispatch(
          pass,
          'aScore',
          [s.big, st.kv, L.bank, p, posBuffer, s.scores],
          48,
          pos + 1,
        );
      }
      this.dispatch(pass, 'aSoftmaxLong', [s.scores, posBuffer], 48);
      this.dispatch(
        pass,
        'aOutPart',
        [s.scores, st.kv, s.small, posBuffer, s.attentionParts],
        72,
        Math.ceil((pos + 1) / 128),
      );
      this.dispatch(
        pass,
        'aOutFinal',
        [s.attentionParts, s.big, posBuffer, s.mixerY],
        72,
      );
      return;
    }
    this.dispatch(
      pass,
      'aScore',
      [s.big, st.kv, L.bank, p, posBuffer, s.scores],
      48,
      pos + 1,
    );
    this.dispatch(pass, 'aSoftmax', [s.scores, posBuffer], 1);
    this.dispatch(
      pass,
      'aOut',
      [s.scores, st.kv, s.big, s.small, posBuffer, s.mixerY],
      72,
    );
  }
  async finishRead(encoder, buf, count) {
    encoder.copyBufferToBuffer(buf, 0, this.reader, 0, count * 4);
    this.d.queue.submit([encoder.finish()]);
    await this.reader.mapAsync(GPUMapMode.READ, 0, count * 4);
    try {
      return new Float32Array(
        this.reader.getMappedRange(0, count * 4).slice(0),
      );
    } finally {
      this.reader.unmap();
    }
  }
  async embed(token, signal) {
    const cached = this.embeddingCache.get(token);
    if (cached) return cached;
    const data = await this.readModel('embedding/' + token, false, signal),
      q = new Uint8Array(data, 0, 1536);
    const a = new Uint16Array(data, 1536, 24),
      b = new Uint16Array(data, 1584, 24);
    const x = new Float32Array(HIDDEN);
    let norm = 0;
    for (let i = 0; i < x.length; i++) {
      x[i] = q[i] * bf16(a[i >> 6]) + bf16(b[i >> 6]);
      norm += x[i] * x[i];
    }
    const inv = 1 / Math.max(1e-12, Math.sqrt(norm));
    for (let i = 0; i < x.length; i++) x[i] *= inv;
    if (this.embeddingCache.size >= 1024)
      this.embeddingCache.delete(this.embeddingCache.keys().next().value);
    this.embeddingCache.set(token, x);
    return x;
  }
  residentMoE(pass, L) {
    const s = this.s;
    this.dispatch(
      pass,
      'route',
      [
        s.logits,
        L.bank,
        this.constants(L.layout['mlp.expert_bias']),
        s.ids,
        s.probs,
      ],
      1,
    );
    this.dispatch(
      pass,
      'expertUp',
      [L.experts, s.ids, s.latentShared, s.expertH],
      768,
      6,
    );
    this.dispatch(
      pass,
      'expertDown',
      [L.experts, s.ids, s.expertH, s.expertY],
      384,
      6,
    );
    this.dispatch(
      pass,
      'moeMix',
      [s.expertY, s.probs, s.latentShared, s.merged],
      30,
    );
  }
  tileMatrix(pass, L, name, input, output, rows, cols, count, fmt = 8) {
    const key = (suffix) => L.layout[name + '.' + suffix] ?? 0;
    const params = this.constants(
      fmt,
      cols,
      key('weight'),
      key('scales'),
      key('biases'),
      rows,
    );
    this.dispatch(
      pass,
      'matTile',
      [L.bank, input, output, params],
      rows / 4,
      Math.ceil(count / 4),
    );
  }
  prefillLayer(encoder, L, layer, count) {
    const s = this.s,
      mixerRows = L.attn ? 11776 : 7344,
      mixerWidth = L.attn ? 4608 : 3072;
    let pass = encoder.beginComputePass();
    this.tileMatrix(
      pass,
      L,
      'mixer.in_proj',
      s.hiddenBatch,
      s.bigBatch,
      mixerRows,
      HIDDEN,
      count,
    );
    if (L.attn)
      this.tileMatrix(
        pass,
        L,
        'mixer.in_proj_small',
        s.hiddenBatch,
        s.smallBatch,
        132,
        HIDDEN,
        count,
        16,
      );
    pass.end();
    for (let t = 0; t < count; t++) {
      encoder.copyBufferToBuffer(
        s.bigBatch,
        t * mixerRows * 4,
        s.big,
        0,
        mixerRows * 4,
      );
      if (L.attn)
        encoder.copyBufferToBuffer(
          s.smallBatch,
          t * 132 * 4,
          s.small,
          0,
          132 * 4,
        );
      pass = encoder.beginComputePass();
      if (L.attn)
        this.attention(pass, L, this.position + t, this.positions[t], true);
      else this.mamba(pass, L, this.position + t);
      pass.end();
      if (!L.attn)
        encoder.copyBufferToBuffer(s.big, 0, L.state.oldProj, 0, 6288 * 4);
      encoder.copyBufferToBuffer(
        s.mixerY,
        0,
        s.mixerBatch,
        t * mixerWidth * 4,
        mixerWidth * 4,
      );
    }
    pass = encoder.beginComputePass();
    this.tileMatrix(
      pass,
      L,
      'mixer_proj',
      s.mixerBatch,
      s.deltaBatch,
      HIDDEN,
      mixerWidth,
      count,
    );
    this.geo(
      pass,
      L,
      layer,
      'mixer',
      s.hiddenBatch,
      s.mixedBatch,
      count,
      s.deltaBatch,
    );
    this.tileMatrix(
      pass,
      L,
      'mlp.moe_gate',
      s.mixedBatch,
      s.routerBatch,
      256,
      HIDDEN,
      count,
      32,
    );
    this.tileMatrix(
      pass,
      L,
      'mlp.in_cat',
      s.mixedBatch,
      s.latentBatch,
      1920,
      HIDDEN,
      count,
    );
    pass.end();
    for (let t = 0; t < count; t++) {
      encoder.copyBufferToBuffer(
        s.routerBatch,
        t * 256 * 4,
        s.logits,
        0,
        256 * 4,
      );
      encoder.copyBufferToBuffer(
        s.latentBatch,
        t * 1920 * 4,
        s.latentShared,
        0,
        1920 * 4,
      );
      pass = encoder.beginComputePass();
      this.residentMoE(pass, L);
      pass.end();
      encoder.copyBufferToBuffer(
        s.merged,
        0,
        s.mergedBatch,
        t * 1920 * 4,
        1920 * 4,
      );
    }
    pass = encoder.beginComputePass();
    this.tileMatrix(
      pass,
      L,
      'mlp.out_cat',
      s.mergedBatch,
      s.deltaBatch,
      HIDDEN,
      1920,
      count,
    );
    this.geo(
      pass,
      L,
      layer,
      'mlp',
      s.mixedBatch,
      s.hiddenBatch,
      count,
      s.deltaBatch,
    );
    pass.end();
  }
  async forward(tokens, needHead, stats, signal, onLayer, onTransfer) {
    if (this.failure) throw Error(this.failure);
    const count = tokens.length;
    if (count < 1 || count > BATCH || this.position + count > this.contextLimit)
      throw Error('Bloc de tokens hors contexte.');
    const s = this.s,
      d = this.d;
    await this.growKV(this.position + count);
    const unique = [...new Set(tokens)];
    const embeddings = await Promise.all(
      unique.map((id) => this.embed(id, signal)),
    );
    const byId = new Map(unique.map((id, i) => [id, embeddings[i]]));
    const inputs = tokens.map((id) => byId.get(id));
    for (let t = 0; t < count; t++)
      d.queue.writeBuffer(
        this.positions[t],
        0,
        new Uint32Array([this.position + t]),
      );
    inputs.forEach((v, t) =>
      d.queue.writeBuffer(s.hiddenBatch, t * HIDDEN * 4, v),
    );
    const tiled = this.tiledPrefill && this.resident && count >= 4;
    let encoder = d.createCommandEncoder();
    for (const [i, layer] of this.layers.entries()) {
      signal.throwIfAborted();
      onLayer?.(i + 1);
      let L = layer;
      if (this.pagedWeights) {
        const bank = await this.loadWeightPage('fixed/' + i, stats, signal, layer);
        L = { ...layer, bank };
      }
      if (tiled) this.prefillLayer(encoder, L, i, count);
      else
        for (let t = 0; t < count; t++) {
          const pos = this.position + t;
          encoder.copyBufferToBuffer(
            s.hiddenBatch,
            t * HIDDEN * 4,
            s.x,
            0,
            HIDDEN * 4,
          );
          const pass = encoder.beginComputePass();
          this.matrix(
            pass,
            L,
            'mixer.in_proj',
            s.x,
            s.big,
            L.attn ? 11776 : 7344,
            HIDDEN,
          );
          if (L.attn) this.attention(pass, L, pos, this.positions[t]);
          else this.mamba(pass, L, pos);
          this.matrix(
            pass,
            L,
            'mixer_proj',
            s.mixerY,
            s.delta,
            HIDDEN,
            L.attn ? 4608 : 3072,
          );
          this.geo(pass, L, i, 'mixer', s.x, s.mixed);
          this.matrix(
            pass,
            L,
            'mlp.moe_gate',
            s.mixed,
            s.logits,
            256,
            HIDDEN,
            32,
          );
          this.matrix(
            pass,
            L,
            'mlp.in_cat',
            s.mixed,
            s.latentShared,
            1920,
            HIDDEN,
          );
          if (this.resident) {
            this.residentMoE(pass, L);
            this.matrix(
              pass,
              L,
              'mlp.out_cat',
              s.merged,
              s.delta,
              HIDDEN,
              1920,
            );
            this.geo(pass, L, i, 'mlp', s.mixed, s.x);
          }
          pass.end();
          if (!L.attn)
            encoder.copyBufferToBuffer(s.big, 0, L.state.oldProj, 0, 6288 * 4);
          if (this.resident) {
            encoder.copyBufferToBuffer(
              s.x,
              0,
              s.hiddenBatch,
              t * HIDDEN * 4,
              HIDDEN * 4,
            );
            continue;
          }
          encoder.copyBufferToBuffer(
            s.logits,
            0,
            s.routerBatch,
            t * 256 * 4,
            256 * 4,
          );
          encoder.copyBufferToBuffer(
            s.mixed,
            0,
            s.mixedBatch,
            t * HIDDEN * 4,
            HIDDEN * 4,
          );
          encoder.copyBufferToBuffer(
            s.latentShared,
            0,
            s.latentBatch,
            t * 1920 * 4,
            1920 * 4,
          );
        }
      if (this.resident) {
        stats.gpu += count * 6;
        // A paged bank must be submitted before replacing its contents.
        // Resident desktop decode can submit the entire model together.
        if (this.pagedWeights || (count > 1 && (i + 1) % 3 === 0)) {
          d.queue.submit([encoder.finish()]);
          if (!this.pagedWeights) await d.queue.onSubmittedWorkDone();
          encoder = d.createCommandEncoder();
        }
        continue;
      }
      const logits = await this.finishRead(encoder, s.routerBatch, count * 256);
      const routes = tokens.map((_, t) =>
        selectExperts(logits.subarray(t * 256, (t + 1) * 256), L.bias),
      );
      const ids = [...new Set(routes.flatMap((r) => r.ids))];
      const { buffers, retired } = await this.cache.get(
        i,
        ids,
        routes,
        stats,
        signal,
        onTransfer,
      );
      const experts = new Map(ids.map((id, j) => [id, buffers[j]]));
      const probs = new Float32Array(count * 6);
      routes.forEach((r, t) => probs.set(r.probs, t * 6));
      d.queue.writeBuffer(s.probsBatch, 0, probs);
      encoder = d.createCommandEncoder();
      for (const [t, r] of routes.entries()) {
        encoder.copyBufferToBuffer(s.probsBatch, t * 24, s.probs, 0, 24);
        encoder.copyBufferToBuffer(
          s.mixedBatch,
          t * HIDDEN * 4,
          s.mixed,
          0,
          HIDDEN * 4,
        );
        encoder.copyBufferToBuffer(
          s.latentBatch,
          t * 1920 * 4,
          s.latentShared,
          0,
          1920 * 4,
        );
        const pass = encoder.beginComputePass();
        for (const [j, id] of r.ids.entries()) {
          const bank = experts.get(id);
          const bits = this.bits(i, id);
          const w = (768 * 384 * bits) / 32,
            aff = (768 * 384) / (bits === 4 ? 32 : 64) / 2,
            second = w + 2 * aff;
          this.mat(
            pass,
            bank,
            s.latentShared,
            s.expertH,
            768,
            384,
            bits,
            0,
            w,
            w + aff,
            0,
            1,
          );
          this.mat(
            pass,
            bank,
            s.expertH,
            s.expertY,
            384,
            768,
            bits,
            second,
            second + w,
            second + w + aff,
            j * 384,
          );
        }
        this.dispatch(
          pass,
          'moeMix',
          [s.expertY, s.probs, s.latentShared, s.merged],
          30,
        );
        this.matrix(pass, L, 'mlp.out_cat', s.merged, s.delta, HIDDEN, 1920);
        this.geo(pass, L, i, 'mlp', s.mixed, s.x);
        pass.end();
        encoder.copyBufferToBuffer(
          s.x,
          0,
          s.hiddenBatch,
          t * HIDDEN * 4,
          HIDDEN * 4,
        );
      }
      // GPU buffers needed only for this batch live until the commands are submitted.
      d.queue.submit([encoder.finish()]);
      for (const buffer of retired) this.releaseBuffer(buffer);
      encoder = d.createCommandEncoder();
    }
    this.position += count;
    this.processed.push(...tokens);
    if (!needHead) {
      this.lastPrediction = null;
      d.queue.submit([encoder.finish()]);
      return null;
    }
    if (tiled)
      encoder.copyBufferToBuffer(
        s.hiddenBatch,
        (count - 1) * HIDDEN * 4,
        s.x,
        0,
        HIDDEN * 4,
      );
    let pass = encoder.beginComputePass();
    for (let first = 0; first < VOCAB; first += HEAD_CHUNK) {
      const bank = this.pagedWeights
        ? await this.loadWeightPage('head/' + first, stats, signal)
        : this.head[first / HEAD_CHUNK];
      const rows = Math.min(HEAD_CHUNK, VOCAB - first);
      this.mat(
        pass,
        bank,
        s.x,
        s.lm,
        rows,
        HIDDEN,
        8,
        0,
        rows * 384,
        rows * (384 + 12),
        first,
      );
      if (this.pagedWeights && first + rows < VOCAB) {
        pass.end();
        d.queue.submit([encoder.finish()]);
        encoder = d.createCommandEncoder();
        pass = encoder.beginComputePass();
      }
    }
    this.dispatch(pass, 'argmaxTile', [s.lm, s.tiles], TILES);
    this.dispatch(pass, 'argmaxFinal', [s.tiles, s.token], 1);
    pass.end();
    const [best] = await this.finishRead(encoder, s.token, 1);
    if (this.failure) throw Error(this.failure);
    if (best < 0) throw Error('Valeur non finie dans les logits du modèle.');
    this.lastPrediction = best;
    return best;
  }
}
