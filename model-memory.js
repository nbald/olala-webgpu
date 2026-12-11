import { mobileMemoryMode } from './memory-budget.js';

const MIB = 1024 ** 2;
const LAYERS = 36;
const ATTENTION = 7;
const MAMBA = LAYERS - ATTENTION;
const VOCAB = 151936;
const HIDDEN = 1536;
const BATCH = 24;
const CONTEXT = 32768;
const Q4 = 368640;
const Q8 = 626688;
// MLX q4e8 revision 9878ae6, including scales and biases. The embedding and
// the output projection are separate Q8 tensors, even in the Q4 expert profile.
const FIXED_ATTENTION = 34985680;
const FIXED_MAMBA = 25184656;
const TABLE_ROW = HIDDEN + (HIDDEN / 64) * 4;
const TABLE = VOCAB * TABLE_ROW;
const BANK = 256 * Q4;
const MAX_Q8_PER_LAYER = 4; // precision-profile.json, all in layer zero
const F32 = Float32Array.BYTES_PER_ELEMENT;

function activationBytes(limit) {
  // Mirrors ChatEngine.init. Scratch is sized for device.contextLimit at
  // startup, even for a short prompt. Positions and MAP_READ are separate.
  const scalar = [
    1536,
    1536,
    1536,
    11776,
    132,
    4608,
    1024,
    48 * limit,
    48 * 128,
    Math.ceil(limit / 128) * 4608,
    1920,
    6 * 768,
    6,
    2 * Math.ceil(VOCAB / 1024),
    1,
    6 * 384,
    256,
    6,
    1920,
    VOCAB,
  ];
  const batch = [1536, 1536, 1920, 256, 6, 11776, 132, 4608, HIDDEN, 1920];
  const sum = (values) => values.reduce((total, n) => total + n, 0);
  return F32 * (sum(scalar) + BATCH * sum(batch) + BATCH);
}

/**
 * Budget for this checkpoint with all fixed weights resident and every expert
 * available on the GPU. ramOnlyMiB is an independent host-cache test ceiling.
 * Totals are concurrent peak estimates in bytes. Driver mappings, JS heap
 * layout, metadata and transfers are platform dependent; their allowances
 * are explicitly identified instead of being counted as checkpoint tensors.
 */
export function modelMemoryTarget({
  context = CONTEXT,
  kvFormat = 'fp32',
  mixed = false,
  prefixMiB = 0,
  mobile = mobileMemoryMode(),
  maxStorageBufferBindingSize = Infinity,
  maxBufferSize = Infinity,
} = {}) {
  if (!Number.isSafeInteger(context) || context < 1)
    throw RangeError('Contexte invalide');
  if (!['fp32', 'fp8'].includes(kvFormat))
    throw RangeError('Format KV invalide');
  for (const limit of [maxBufferSize, maxStorageBufferBindingSize]) {
    if (limit !== Infinity && (!Number.isSafeInteger(limit) || limit < 0))
      throw RangeError('Limite WebGPU invalide');
  }
  if (
    !Number.isSafeInteger(prefixMiB) ||
    prefixMiB < 0 ||
    !Number.isSafeInteger(prefixMiB * MIB)
  )
    throw RangeError('Budget de préfixes invalide');
  const requestedContext = context;
  context = Math.min(CONTEXT, context);
  const tokenBytes = kvFormat === 'fp8' ? 3072 + 12 * F32 : 3072 * F32;
  const engineContextLimit = Math.min(
    CONTEXT,
    Math.floor(
      Math.min(maxStorageBufferBindingSize, maxBufferSize) / tokenBytes,
    ),
  );
  // Size the requested configuration even if the current adapter falls short.
  const storageContext = Math.max(context, engineContextLimit);
  let kvCapacity = 128,
    previousCapacity = 0;
  while (kvCapacity < context) {
    previousCapacity = kvCapacity;
    kvCapacity = Math.min(storageContext, 2 * kvCapacity);
  }

  const attentionPreviousBytes = ATTENTION * 3072 * F32;
  const mambaStateBytes =
    MAMBA * (48 * 32 + 48 * 64 * 128 + 6288 + 2 * 49152) * F32;
  const kvBytes = ATTENTION * kvCapacity * tokenBytes;
  // growKV replaces layers in sequence, fencing the copy before destroying
  // the old buffer. Only the last layer's old allocation overlaps the peak.
  const kvGrowthBytes = previousCapacity * tokenBytes;
  const prefillBytes = activationBytes(storageContext);
  const readbackBytes = VOCAB * F32;
  const shaderParametersReserveBytes = 64 * 1024;
  const fixedLayerBytes = ATTENTION * FIXED_ATTENTION + MAMBA * FIXED_MAMBA;
  const expertWeightBytes =
    LAYERS * BANK + (mixed ? MAX_Q8_PER_LAYER * (Q8 - Q4) : 0);
  // Tier assigns exactly one thirty-sixth of its budget to each layer.
  const expertCacheBytes =
    LAYERS * (BANK + (mixed ? MAX_Q8_PER_LAYER * (Q8 - Q4) : 0));
  const gpuWeightBytes = fixedLayerBytes + TABLE + expertWeightBytes;
  const prefixBytes = prefixMiB * MIB;
  const gpuResidentBytes =
    gpuWeightBytes +
    attentionPreviousBytes +
    mambaStateBytes +
    kvBytes +
    prefillBytes +
    readbackBytes;
  const gpuBytes =
    gpuResidentBytes +
    kvGrowthBytes +
    prefixBytes +
    shaderParametersReserveBytes;

  const embeddingRowCacheBytes = 1024 * HIDDEN * F32;
  const routerBytes = 2 * LAYERS * 256 * F32; // router biases + frequency arrays
  // Resident Q4 banks are prepared/uploaded serially. Tiered mixed prefill may
  // route 6 experts per token, split/copy the packed arrays, and generate Q8
  // from individual BF16 rows. No full BF16 layer or second model is loaded.
  const mixedRoutedBytes = BATCH * 6 * Q4 + MAX_Q8_PER_LAYER * (Q8 - Q4);
  const packingBytes = mixed ? mixedRoutedBytes : BANK;
  // packedRanges: one bank uses six 16 MiB reads (two on mobile). Several
  // tiered packets share up to 24, but collectively read from ONE Q4 layer.
  // Two copies cover the source halves and assembled destination, or partial
  // local/network coverage. All concurrent source windows of one bank are
  // provisioned on desktop; the mobile reader opens at most two 16 MiB ranges.
  const readWindowBytes = mobile ? 2 * 16 * MIB : BANK;
  const transferReserveBytes = Math.max(2 * readWindowBytes, packingBytes);
  const quantizationReserveBytes = mixed
    ? 3 * (2 * 768 * 384 * 2 + Q8) + 65536 * F32
    : 0;
  const stagingBytes =
    packingBytes + transferReserveBytes + quantizationReserveBytes;
  // Browser-native overhead is unobservable. 160 MiB covers the tokenizer's
  // transient JSON/text, vocab, merges and worker objects (about 146 MiB extra
  // RSS during construction in a local V8 run with the pinned tokenizer).
  const tokenizerReserveBytes = 160 * MIB;
  const runtimeReserveBytes = 32 * MIB; // command metadata, JS maps, history, UI
  const ramBytes =
    TABLE +
    embeddingRowCacheBytes +
    routerBytes +
    stagingBytes +
    tokenizerReserveBytes +
    runtimeReserveBytes;

  // Snapshots concatenate a layer's previous vector and its live K/V prefix.
  // A prefix can use at most the positions that fit the complete snapshot
  // (all 36 layers); these buffers are COPY-only and do not require a binding.
  const snapshotFixedBytes =
    mambaStateBytes - MAMBA * 49152 * F32 + attentionPreviousBytes;
  const snapshotTokens = Math.max(
    0,
    Math.min(
      context,
      Math.floor((prefixBytes - snapshotFixedBytes) / (ATTENTION * tokenBytes)),
    ),
  );
  const requiredBindingBytes = Math.max(
    kvCapacity * tokenBytes,
    mixed ? Q8 : BANK,
    FIXED_ATTENTION,
    8192 * TABLE_ROW,
    48 * storageContext * F32,
    Math.ceil(storageContext / 128) * 4608 * F32,
  );
  const requiredBufferBytes = Math.max(
    requiredBindingBytes,
    snapshotTokens ? snapshotTokens * tokenBytes + 3072 * F32 : 0,
  );
  return {
    requestedContext,
    context,
    engineContextLimit,
    engineMaxKVBytes: ATTENTION * engineContextLimit * tokenBytes,
    kvCapacity,
    kvFormat,
    prefixMiB,
    mixed,
    kvBytes,
    gpuBytes,
    ramBytes,
    gpuMiB: Math.ceil(gpuBytes / MIB),
    ramMiB: Math.ceil(ramBytes / MIB),
    ramOnlyMiB: Math.ceil((ramBytes + expertCacheBytes) / MIB),
    weightBytes: gpuWeightBytes + TABLE,
    expertWeightBytes,
    expertCacheBytes,
    expertCacheMiB: Math.ceil(expertCacheBytes / MIB),
    ramCacheMiB: 0,
    requiredBindingBytes,
    requiredBufferBytes,
    requiredMaxStorageBufferBindingSize: requiredBindingBytes,
    requiredMaxBufferSize: requiredBufferBytes,
    breakdown: {
      embeddingBytes: TABLE,
      headBytes: TABLE,
      fixedLayerBytes,
      expertWeightBytes,
      gpuWeightBytes,
      gpuResidentBytes,
      kvBytes,
      kvGrowthBytes,
      mambaStateBytes,
      attentionPreviousBytes,
      prefillBytes,
      readbackBytes,
      prefixBytes,
      shaderParametersReserveBytes,
      embeddingRowCacheBytes,
      routerBytes,
      packingBytes,
      transferReserveBytes,
      quantizationReserveBytes,
      stagingBytes,
      tokenizerReserveBytes,
      runtimeReserveBytes,
    },
  };
}
