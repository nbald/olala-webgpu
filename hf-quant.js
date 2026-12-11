import { HubFile } from './hf-range.js';
import { prepareOPFS } from './hf-storage.js';
import { publishedQ8Pack } from './model-origin.js';

const REVISION = 'b40f8165ee2254c18601220e19842600c6d91794';
const MODEL =
  'https://huggingface.co/OVHaiLLM/Olala-v1.0-mini-7A1B/resolve/' +
  REVISION +
  '/model.safetensors';
const TOTAL = 13579677592;
const EXPERTS = 256,
  GROUP = 64,
  VALUES = 768 * 384;
const MATRIX_BYTES = VALUES + 4 * (VALUES / GROUP);
const MATRICES = [
  ['experts', 768, 384],
  ['output_experts', 384, 768],
];

class ExpertPack extends HubFile {
  constructor({ url, sha256 }, onTransfer) {
    super(url, 2 * MATRIX_BYTES, onTransfer);
    this.sha256 = sha256;
  }
  async verify(bytes) {
    const digest = new Uint8Array(await crypto.subtle.digest('SHA-256', bytes));
    const hex = Array.from(digest, (byte) =>
      byte.toString(16).padStart(2, '0'),
    ).join('');
    if (hex !== this.sha256)
      throw Error('Expert Q8 · empreinte SHA-256 invalide.');
  }
  async networkRead(start, size, signal) {
    const bytes = await super.networkRead(start, size, signal);
    // A new pack is fetched as a whole. Verify it before HubFile persists it.
    if (start === 0 && size === this.total) {
      await this.verify(bytes);
      this.verified = bytes;
    }
    return bytes;
  }
  async packet(signal, stats) {
    await prepareOPFS(this.url, this.total, signal);
    const bytes = await this.read(0, this.total, signal, stats);
    // A disk hit or a response assembled from partial ranges needs its own verification.
    if (bytes !== this.verified) await this.verify(bytes);
    return bytes;
  }
}

// BF16 values occur repeatedly in each matrix. Decode each bit pattern once.
let bf16;
function quantize(raw, packet, offset) {
  if (!bf16) {
    bf16 = new Float32Array(65536);
    const words = new Uint32Array(bf16.buffer);
    for (let i = 0; i < words.length; i++) words[i] = i << 16;
  }
  if (raw.byteLength !== VALUES * 2) throw Error('Matrice BF16 incomplète.');
  const src = new DataView(raw),
    meta = new DataView(packet.buffer);
  const scaleFloat = new Float32Array(1),
    scaleBits = new Uint32Array(scaleFloat.buffer);
  const scaleOffset = offset + VALUES,
    biasOffset = scaleOffset + 2 * (VALUES / GROUP);
  for (let start = 0; start < VALUES; start += GROUP) {
    let loBits = src.getUint16(start * 2, true);
    let lo = bf16[loBits],
      hi = lo;
    for (let i = start + 1; i < start + GROUP; i++) {
      const bits = src.getUint16(i * 2, true);
      const value = bf16[bits];
      if (value < lo) {
        lo = value;
        loBits = bits;
      }
      if (value > hi) hi = value;
    }
    scaleFloat[0] = (hi - lo) / 255;
    const bits = scaleBits[0];
    const scale = (bits + 0x7fff + ((bits >>> 16) & 1)) >>> 16;
    const groupOffset = 2 * (start / GROUP);
    meta.setUint16(scaleOffset + groupOffset, scale, true);
    meta.setUint16(biasOffset + groupOffset, loBits, true);
    if (!scale) continue;
    const invScale = 1 / bf16[scale];
    for (let i = start; i < start + GROUP; i++) {
      const q = (bf16[src.getUint16(i * 2, true)] - lo) * invScale;
      const floor = Math.floor(q);
      // precision.py uses Python round(), including ties to the even integer.
      const rounded = q - floor === 0.5 ? floor + (floor & 1) : Math.round(q);
      packet[offset + i] = Math.min(255, Math.max(0, rounded));
    }
  }
}

export class DirectQuant {
  constructor(file, onTransfer) {
    this.file = file ?? new HubFile(MODEL, TOTAL, onTransfer);
    this.usePublishedPacks = !file;
    this.onTransfer = onTransfer;
    this.pendingHeaders = new WeakMap();
    this.recent = new Map();
  }
  async loadHeader(signal, stats) {
    const first = await this.file.read(0, 8, signal, stats);
    const size = Number(new DataView(first).getBigUint64(0, true));
    if (!Number.isSafeInteger(size) || size < 2 || size > 4 * 1024 ** 2)
      throw Error('Taille d’en-tête BF16 inattendue.');
    const raw = await this.file.read(8, size, signal, stats);
    return (this.header = {
      base: 8 + size,
      specs: JSON.parse(new TextDecoder().decode(raw)),
    });
  }
  async getHeader(signal, stats) {
    if (this.header) return this.header;
    const key = signal ?? this;
    if (this.pendingHeaders.has(key)) return this.pendingHeaders.get(key);
    const pending = this.loadHeader(signal, stats);
    this.pendingHeaders.set(key, pending);
    try {
      return await pending;
    } finally {
      this.pendingHeaders.delete(key);
    }
  }
  async expert(layer, id, signal, stats) {
    signal?.throwIfAborted();
    if (
      !Number.isInteger(layer) ||
      layer < 0 ||
      layer >= 36 ||
      !Number.isInteger(id) ||
      id < 0 ||
      id >= EXPERTS
    )
      throw Error('Expert Q8 hors limites.');
    const key = layer * EXPERTS + id;
    const hit = this.recent.get(key);
    if (hit) {
      this.recent.delete(key);
      this.recent.set(key, hit);
      return hit;
    }
    const published = this.usePublishedPacks && publishedQ8Pack(layer, id);
    const packet = published
      ? await new ExpertPack(published, this.onTransfer).packet(signal, stats)
      : await this.quantizeExpert(layer, id, signal, stats);
    signal?.throwIfAborted();
    this.recent.set(key, packet);
    if (this.recent.size > 4)
      this.recent.delete(this.recent.keys().next().value);
    return packet;
  }
  async quantizeExpert(layer, id, signal, stats) {
    const { base, specs } = await this.getHeader(signal, stats);
    const starts = MATRICES.map(([name, rows, cols]) => {
      const spec = specs[`model.layers.${layer}.mlp.experts.${name}.weight`];
      const [a, b] = spec?.data_offsets ?? [];
      if (
        spec?.dtype !== 'BF16' ||
        String(spec.shape) !== String([EXPERTS, rows, cols]) ||
        !Number.isSafeInteger(a) ||
        !Number.isSafeInteger(b) ||
        a < 0 ||
        base + b > TOTAL ||
        b - a !== EXPERTS * VALUES * 2
      )
        throw Error(`Format BF16 inattendu · ${name}`);
      return base + a + id * VALUES * 2;
    });
    const matrix = await Promise.all(
      starts.map((start) => this.file.read(start, VALUES * 2, signal, stats)),
    );
    signal?.throwIfAborted();
    const packet = new Uint8Array(MATRIX_BYTES * 2);
    for (let i = 0; i < matrix.length; i++)
      quantize(matrix[i], packet, i * MATRIX_BYTES);
    return packet.buffer;
  }
}
