import * as Hub from './hf-range.js';
import {
  isStoredPart,
  legacyAmount,
  prepareOPFS,
  readOPFSPackets,
  readStoredPart,
  storageParts,
} from './hf-storage.js';
import { mobileMemoryMode } from './memory-budget.js';
import { DirectQuant } from './hf-quant.js';

import { MODEL_SOURCE_LABEL } from './model-origin.js';

export const DIRECT_SOURCE = MODEL_SOURCE_LABEL + ' direct';
const REVISION = '9878ae6397873e31547cde7e6daef5e7e3eb381b';
const ROOT =
  'https://huggingface.co/OVHaiLLM/Olala-v1.0-mini-7A1B-MLX/resolve/' +
  REVISION +
  '/q4e8/';
const MODEL_SIZE = 4868688892;
const HEADER_SIZE = 128756;
const HEADER_HASH =
  '29ae123da8bdd409c589f2e0abaea74738558dea94d6e4f564d9b338e3e460dd';
const TOKENIZER_SIZE = 11421883;
const TOKENIZER_HASH =
  '286ead4e29f85215a29ffc035c2529c635ed2dc390d101c8738ab7bcf8f984b5';
const LAYERS = 36,
  VOCAB = 151936,
  HEAD_ROWS = 8192;
const MAX_READ = 16 * 1024 ** 2,
  MAX_GAP = 256 * 1024;
const PARTS = ['weight', 'scales', 'biases'];
const BANK_SIZE = LAYERS * 256 * 368640;
const FULL_SIZE = MODEL_SIZE + TOKENIZER_SIZE;

async function verify(bytes, expected, name) {
  const digest = new Uint8Array(await crypto.subtle.digest('SHA-256', bytes));
  const hex = Array.from(digest, (byte) =>
    byte.toString(16).padStart(2, '0'),
  ).join('');
  if (hex !== expected) throw Error(name + ' · empreinte SHA-256 invalide');
}

function index(value, limit) {
  const n = Number(value);
  if (!/^\d+$/.test(String(value)) || !Number.isSafeInteger(n) || n >= limit)
    throw Error('Indice de tenseur invalide');
  return n;
}

function precision(profile) {
  const ids = new Set();
  for (const layer of profile.q8_layers || []) {
    const base = 256 * index(layer, LAYERS);
    for (let id = 0; id < 256; id++) ids.add(base + id);
  }
  for (const [layer, experts] of Object.entries(profile.q8_experts || {})) {
    const base = 256 * index(layer, LAYERS);
    for (const id of experts) ids.add(base + index(id, 256));
  }
  return ids;
}

async function runJobs(jobs, concurrency, signal, run) {
  const controller = new AbortController();
  const requestSignal = signal
    ? AbortSignal.any([signal, controller.signal])
    : controller.signal;
  let cursor = 0;
  const workers = Array.from(
    { length: Math.min(concurrency, jobs.length) },
    async () => {
      while (cursor < jobs.length) {
        requestSignal.throwIfAborted();
        const job = jobs[cursor++];
        try {
          await run(job, requestSignal);
        } catch (error) {
          cursor = jobs.length;
          controller.abort(error);
          throw error;
        }
      }
    },
  );
  await Promise.all(workers);
}

// Network reads are sorted by file offset, while destination offsets preserve
// the order of matrices, experts and fields expected by the compute shaders.
function readGroups(spans) {
  const pieces = [];
  let length = 0;
  for (const [offset, size] of spans) {
    for (let i = 0; i < size; i += MAX_READ) {
      const count = Math.min(MAX_READ, size - i);
      pieces.push({ start: offset + i, count, dest: length + i });
    }
    length += size;
  }
  const groups = [];
  for (const piece of pieces.sort((a, b) => a.start - b.start)) {
    const group = groups.at(-1);
    const end = piece.start + piece.count;
    if (
      group &&
      piece.start - group.end <= MAX_GAP &&
      Math.max(end, group.end) - group.start <=
        Math.min(MAX_READ, 2 * (group.useful + piece.count))
    ) {
      group.end = Math.max(end, group.end);
      group.useful += piece.count;
      group.pieces.push(piece);
    } else {
      groups.push({
        start: piece.start,
        end,
        useful: piece.count,
        pieces: [piece],
      });
    }
  }
  return { length, groups };
}

export class DirectModel {
  constructor(progress = () => {}, onTransfer = () => {}, onMigration) {
    this.counts = {
      baseBytes: 0,
      baseTotal: FULL_SIZE - BANK_SIZE,
      bankBytes: 0,
      bankTotal: BANK_SIZE,
      networkBytes: 0,
      diskBytes: 0,
    };
    this.loaded = new Set();
    this.onTransfer = onTransfer;
    const received = (source, bytes) => {
      if (source === 'network') this.counts.networkBytes += bytes;
      else if (source === 'disk') this.counts.diskBytes += bytes;
      this.onTransfer(this.transferInfo());
    };
    this.file = new Hub.HubFile(
      ROOT + 'model.safetensors',
      MODEL_SIZE,
      received,
    );
    this.tokenizerFile = new Hub.HubFile(
      ROOT + 'tokenizer.json',
      TOKENIZER_SIZE,
      received,
    );
    this.quant = new DirectQuant(undefined, received);
    this.progress = progress;
    this.onMigration = onMigration;
    this.embeddingBytes = 0;
    this.mobile = mobileMemoryMode();
    this.pagedWeights = this.mobile;
    this.packingBytes = 0;
    this.peakPackingBytes = 0;
  }

  transferInfo() {
    return { ...this.counts };
  }

  setPagedWeights(paged) {
    if (this.pagedWeights === paged) return false;
    this.pagedWeights = paged;
    this.releasePreparedWeights();
    return true;
  }

  releasePreparedWeights(keepTokenizer = true) {
    this.ready = undefined;
    this.embeddings = undefined;
    this.embeddingBytes = 0;
    this.storedEmbeddingBytes = 0;
    // The tokenizer worker and the file handles outlive an inference session.
    // Recount only weights prepared by the next engine, preserving all I/O.
    const hasTokenizer = keepTokenizer && this.loaded.has('tokenizer@0');
    this.loaded.clear();
    this.quant.recent.clear();
    if (hasTokenizer) this.loaded.add('tokenizer@0');
    this.counts.baseBytes = hasTokenizer ? TOKENIZER_SIZE : 0;
    this.counts.bankBytes = 0;
  }

  // A retry or repeated GPU initialization may read the same span twice.
  // Logical I/O counts both reads; prepared weights count each span once.
  prepared(route, start, size) {
    const key = route + '@' + start;
    if (this.loaded.has(key)) return;
    this.loaded.add(key);
    if (route.startsWith('bank/')) this.counts.bankBytes += size;
    else this.counts.baseBytes += size;
    this.onTransfer(this.transferInfo());
  }

  async storageInfo() {
    const [model, tokenizer, modelAvailable, tokenizerAvailable, storage] =
      await Promise.all([
        this.file.pinnedBytes(),
        this.tokenizerFile.pinnedBytes(),
        this.file.availableBytes(),
        this.tokenizerFile.availableBytes(),
        Hub.getHubStorage(),
      ]);
    const pinnedBytes = model + tokenizer;
    const availableBytes = modelAvailable + tokenizerAvailable;
    const legacy =
      storage.backend === 'opfs' && storage.legacyBytes
        ? await Promise.all(
            [this.file, this.tokenizerFile].map((file) =>
              legacyAmount(file.url, file.total),
            ),
          )
        : [];
    return {
      pinnedBytes,
      availableBytes,
      totalBytes: FULL_SIZE,
      complete: availableBytes === FULL_SIZE,
      cachedBytes: storage.cachedBytes,
      storedBytes: storage.storedBytes,
      backend: storage.backend,
      legacyBytes: legacy.reduce((sum, n) => sum + n, 0),
      storageWarning: storage.storageWarning,
    };
  }

  async pin(signal, onProgress = () => {}) {
    if (typeof signal === 'function') {
      onProgress = signal;
      signal = undefined;
    }
    signal?.throwIfAborted();
    const done = await Promise.all([
      this.tokenizerFile.availableBytes(),
      this.file.availableBytes(),
    ]);
    const report = () => onProgress(done[0] + done[1], FULL_SIZE);
    report();
    for (const [i, file] of [this.tokenizerFile, this.file].entries()) {
      await file.pin(signal, (bytes) => {
        done[i] = bytes;
        report();
      });
    }
    return this.storageInfo();
  }

  async prepareStorage(signal, progress) {
    for (const file of [this.tokenizerFile, this.file])
      await prepareOPFS(file.url, file.total, signal, progress);
  }

  matrix(name, first, count) {
    return PARTS.map((part) => {
      const spec = this.header[name + '.' + part];
      const [start, end] = spec.data_offsets;
      const stride = (end - start) / spec.shape[0];
      return [8 + HEADER_SIZE + start + first * stride, count * stride];
    });
  }

  expert(layer, first, count = 1) {
    const prefix = 'model.layers.' + layer + '.mlp.experts.';
    return [
      ...this.matrix(prefix + 'experts', first, count),
      ...this.matrix(prefix + 'output_experts', first, count),
    ];
  }

  async packed(spans, signal, stats, route, progress) {
    const [bytes] = await this.packedBatch(
      [spans],
      signal,
      stats,
      route,
      progress,
    );
    return bytes;
  }

  async packedBatch(packets, signal, stats, route, progress) {
    let total = 0;
    for (const spans of packets) for (const [, size] of spans) total += size;
    progress?.(0, total);
    this.packingBytes += total;
    this.peakPackingBytes = Math.max(this.peakPackingBytes, this.packingBytes);
    try {
      // The worker reads disjoint tensors straight into shader order. The size
      // cap keeps large resident-mode requests on the bounded range reader.
      if (total > 0 && total <= 64 * 1024 ** 2) {
        const buffers = await readOPFSPackets(this.file.url, packets, signal);
        if (buffers) {
          this.file.onTransfer?.('disk', total);
          if (stats)
            stats.originHits = (stats.originHits ?? 0) + packets.length;
          if (route)
            for (const spans of packets)
              for (const { start, useful } of readGroups(spans).groups)
                this.prepared(route, start, useful);
          progress?.(total, total);
          return buffers;
        }
      }
      return await this.packedRanges(
        packets,
        signal,
        stats,
        route,
        progress,
        total,
      );
    } finally {
      this.packingBytes -= total;
    }
  }

  async packedRanges(packets, signal, stats, route, progress, total) {
    const ranges = [],
      buffers = [];
    for (const spans of packets) {
      const { length, groups } = readGroups(spans);
      const target = new Uint8Array(length);
      for (const group of groups) {
        for (const piece of group.pieces) piece.target = target;
        ranges.push(group);
      }
      buffers.push(target.buffer);
    }
    // A prefill can request several packets from the same layer together.
    // Union only ranges already requested by those packets. This preserves the
    // exact on-disk coverage even when switching between old and new clients.
    let reads = ranges;
    if (packets.length > 1) {
      reads = [];
      for (const range of ranges.sort((a, b) => a.start - b.start)) {
        const last = reads.at(-1);
        if (
          last &&
          range.start <= last.end &&
          range.end - last.start <= MAX_READ
        ) {
          last.end = Math.max(last.end, range.end);
          last.useful += range.useful;
          last.pieces.push(...range.pieces);
        } else {
          reads.push(range);
        }
      }
    }
    let done = 0;
    await runJobs(
      reads,
      this.mobile ? 2 : Math.min(24, 6 * packets.length),
      signal,
      async ({ start, end, useful, pieces }, requestSignal) => {
        const bytes = new Uint8Array(
          await this.file.read(start, end - start, requestSignal, stats),
        );
        requestSignal.throwIfAborted();
        for (const p of pieces) {
          const offset = p.start - start;
          p.target.set(bytes.subarray(offset, offset + p.count), p.dest);
        }
        done += useful;
        if (route) this.prepared(route, start, useful);
        progress?.(done, total);
      },
    );
    return buffers;
  }

  readExperts(layer, ids, signal, stats) {
    const spans = ids.flatMap((id) => this.expert(layer, id));
    if (!signal && !stats) return this.packed(spans, signal, stats);
    let batch = this.expertBatch;
    if (
      !batch ||
      batch.layer !== layer ||
      batch.signal !== signal ||
      batch.stats !== stats ||
      batch.count + ids.length > 256
    ) {
      batch = { layer, signal, stats, count: 0, packets: [] };
      this.expertBatch = batch;
      batch.ready = Promise.resolve().then(() => {
        if (this.expertBatch === batch) this.expertBatch = null;
        signal?.throwIfAborted();
        return this.packedBatch(batch.packets, signal, stats);
      });
    }
    batch.count += ids.length;
    const i = batch.packets.push(spans) - 1;
    return batch.ready.then((buffers) => buffers[i]);
  }

  async prepare(signal, stats) {
    await this.prepareStorage(signal, this.onMigration);
    const bytes = new Uint8Array(
      await this.file.read(0, 8 + HEADER_SIZE, signal, stats),
    );
    if (
      bytes.byteLength !== 8 + HEADER_SIZE ||
      new DataView(bytes.buffer, bytes.byteOffset).getBigUint64(0, true) !==
        BigInt(HEADER_SIZE)
    )
      throw Error('En-tête safetensors Olala incomplet');
    const header = bytes.subarray(8);
    await verify(header, HEADER_HASH, 'En-tête safetensors Olala');
    this.prepared('header', 0, bytes.length);
    this.header = JSON.parse(new TextDecoder().decode(header));
    const response = await fetch(
      new URL('./precision-profile.json', import.meta.url),
      {
        signal,
        cache: 'no-cache',
      },
    );
    if (!response.ok) throw Error('Lecture du profil de précision impossible');
    this.q8 = precision(await response.json());
    const keys = Object.keys(this.header).sort();
    const layers = [];
    this.fixed = [];
    for (let i = 0; i < LAYERS; i++) {
      const prefix = 'model.layers.' + i + '.';
      const layout = {},
        spans = [];
      let offset = 0;
      for (const key of keys) {
        if (!key.startsWith(prefix) || key.includes('.mlp.experts.')) continue;
        const [start, end] = this.header[key].data_offsets;
        layout[key.slice(prefix.length)] = offset / 4;
        spans.push([8 + HEADER_SIZE + start, end - start]);
        offset += end - start;
      }
      this.fixed.push(spans);
      layers.push(layout);
    }
    // Network reads must remain independent of the tokens in the conversation.
    const embedding = this.matrix('model.embedding', 0, VOCAB);
    let offset = 0;
    this.embeddingParts = embedding.map(([start, size]) => {
      const part = { start, offset, stride: size / VOCAB };
      offset += size;
      return part;
    });
    if (this.pagedWeights) {
      await this.storeEmbeddings(embedding, offset, signal, stats);
      this.storedEmbeddingBytes = offset;
    } else {
      this.embeddings = new Uint8Array(
        await this.packed(embedding, signal, stats, 'embedding', this.progress),
      );
      this.embeddingBytes = this.embeddings.byteLength;
    }
    return {
      source: DIRECT_SOURCE,
      revision: REVISION,
      residentBanks: true,
      layers,
      q8: [...this.q8].sort((a, b) => a - b),
      availableMemoryMiB: null,
    };
  }

  async storeEmbeddings(spans, total, signal, stats) {
    const chunks = [];
    const step = 4 * 1024 ** 2;
    for (const [start, size] of spans)
      for (let offset = 0; offset < size; offset += step)
        chunks.push([start + offset, Math.min(step, size - offset)]);
    let done = 0;
    this.progress(0, total);
    await runJobs(chunks, 2, signal, async ([start, size], requestSignal) => {
      const covered = async () =>
        (await storageParts(this.file.url, start, size)).parts.every(
          isStoredPart,
        );
      if (!(await covered())) {
        await this.file.read(start, size, requestSignal, stats);
        if (!(await covered()))
          throw Error(
            'Le stockage du navigateur doit pouvoir conserver les 248 Mo de la table des tokens. Vérifiez l’espace libre sur cet appareil.',
          );
      }
      this.prepared('embedding', start, size);
      this.progress((done += size), total);
    });
  }

  async storedEmbedding(token, signal) {
    // Never fall back to HTTP for an individual token, even after storage eviction.
    signal?.throwIfAborted();
    const spans = this.embeddingParts.map(({ start, stride }) => [
      start + token * stride,
      stride,
    ]);
    const direct = await readOPFSPackets(this.file.url, [spans], signal);
    if (direct) {
      this.file.onTransfer?.('disk', direct[0].byteLength);
      return direct[0];
    }
    const segments = await Promise.all(
      this.embeddingParts.map(async ({ start, stride }) => {
        const { parts } = await storageParts(
          this.file.url,
          start + token * stride,
          stride,
        );
        if (!parts.every(isStoredPart))
          throw Error(
            'La copie locale de la table des tokens est incomplète. Rechargez la page pour la restaurer.',
          );
        return parts;
      }),
    );
    const row = new Uint8Array(
      this.embeddingParts.reduce((size, part) => size + part.stride, 0),
    );
    let offset = 0;
    for (const parts of segments) {
      for (const part of parts) {
        const bytes = await readStoredPart(part, signal);
        row.set(bytes, offset);
        offset += bytes.byteLength;
      }
    }
    signal?.throwIfAborted();
    this.counts.diskBytes += row.byteLength;
    this.onTransfer(this.transferInfo());
    return row.buffer;
  }

  embedding(token, signal) {
    if (this.pagedWeights) return this.storedEmbedding(token, signal);
    const result = new Uint8Array(this.embeddingBytes / VOCAB);
    let dest = 0;
    for (const { offset, stride } of this.embeddingParts) {
      const start = offset + token * stride;
      result.set(this.embeddings.subarray(start, start + stride), dest);
      dest += stride;
    }
    return result.buffer;
  }

  async get(route, json = false, signal, stats) {
    signal?.throwIfAborted();
    if (route === 'tokenizer') {
      const bytes = await this.tokenizerFile.read(
        0,
        TOKENIZER_SIZE,
        signal,
        stats,
      );
      await verify(bytes, TOKENIZER_HASH, 'Tokeniseur Olala');
      this.prepared('tokenizer', 0, TOKENIZER_SIZE);
      return json ? JSON.parse(new TextDecoder().decode(bytes)) : bytes;
    }
    if (!this.ready) {
      this.ready = this.prepare(signal, stats).catch((error) => {
        this.ready = undefined;
        throw error;
      });
    }
    const manifest = await this.ready;
    signal?.throwIfAborted();
    if (route === 'manifest')
      return json
        ? manifest
        : new TextEncoder().encode(JSON.stringify(manifest)).buffer;
    const parts = route.split('/');
    const [type, rawIndex, rawIds] = parts;
    if (parts.length === 2) {
      if (type === 'embedding')
        return this.embedding(index(rawIndex, VOCAB), signal);
      if (type === 'head') {
        const first = index(rawIndex, VOCAB);
        if (first % HEAD_ROWS !== 0) throw Error('Bloc de projection invalide');
        return this.packed(
          this.matrix('lm_head', first, Math.min(HEAD_ROWS, VOCAB - first)),
          signal,
          stats,
          'head/' + first,
        );
      }
      const layer = index(rawIndex, LAYERS);
      if (type === 'fixed')
        return this.packed(this.fixed[layer], signal, stats, 'fixed/' + layer);
      if (type === 'bank')
        return this.packed(
          this.expert(layer, 0, 256),
          signal,
          stats,
          'bank/' + layer,
        );
    }
    if (parts.length === 3 && (type === 'experts' || type === 'experts8')) {
      const layer = index(rawIndex, LAYERS);
      const ids = rawIds.split(',').map((id) => index(id, 256));
      if (ids.length > 32) throw Error('Trop d’experts dans un paquet');
      if (type === 'experts')
        return this.readExperts(layer, ids, signal, stats);
      if (ids.some((id) => !this.q8.has(layer * 256 + id)))
        throw Error('Expert absent du profil Q8');
      const size = 626688;
      const result = new Uint8Array(size * ids.length);
      await runJobs(
        [...ids.entries()],
        3,
        signal,
        async ([i, id], requestSignal) => {
          const packet = await this.quant.expert(
            layer,
            id,
            requestSignal,
            stats,
          );
          result.set(new Uint8Array(packet), i * size);
        },
      );
      return result.buffer;
    }
    throw Error('Route de poids Olala inconnue');
  }
}
