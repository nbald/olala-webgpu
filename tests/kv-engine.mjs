// Hardware test. Pass an optional model reader with the ChatEngine.open API
// to use a local Q4 fixture. Each format runs sequentially on a fresh device.
import { ChatEngine, emptyStats } from '../chat-engine.js';

export async function compareKVFormats(readModel, progress = () => {}) {
  const signal = new AbortController().signal;
  const prefix = [151643, 151644, 9125, 198];
  const inputs = [25];
  const results = {};
  const reference = [];
  const relativeErrors = [];
  const steps = 5;

  for (const format of ['fp32', 'fp8']) {
    progress(format + ' · initialisation');
    const e = await ChatEngine.open(() => {}, 384, 384, signal, undefined, readModel, false, format);
    try {
      await e.prepareExperts('tiered', signal);
      await e.forward(prefix, false, emptyStats(), signal);
      await e.prefixCache.remember(null, prefix.length);
      // Force reallocation with a live prefix. A restore later reconstructs
      // the same state from its pre-growth snapshot.
      await e.growKV(129);
      const kvLayers = e.layers.filter((layer) => layer.attn);
      const bytes = kvLayers.reduce((sum, layer) => sum + layer.state.kv.size, 0);
      if (bytes !== kvLayers.length * e.kvCapacity * e.kvTokenBytes)
        throw Error('Taille du cache KV incohérente');
      const read = () => e.finishRead(e.d.createCommandEncoder(), e.s.lm, 151936);
      const predictions = [];
      let last;
      for (let i = 0; i < steps; i++) {
        progress(format + ' · token ' + (i + 1));
        const best = await e.forward([inputs[i]], true, emptyStats(), signal);
        predictions.push(best);
        last = await read();
        if (format === 'fp32') {
          if (i + 1 < steps) inputs.push(best);
          reference.push(last);
        } else {
          let error = 0, squaredNorm = 0;
          for (let j = 0; j < last.length; j++) {
            error += (last[j] - reference[i][j]) ** 2;
            squaredNorm += reference[i][j] ** 2;
          }
          const relative = Math.sqrt(error / squaredNorm);
          if (!Number.isFinite(relative))
            throw Error('Logits FP8 non finis au token ' + (i + 1));
          relativeErrors.push(relative);
        }
      }

      e.reset();
      const restored = await e.prefixCache.restore([...prefix, ...inputs], signal);
      if (restored.source !== 'snapshot' || restored.tokens !== prefix.length)
        throw Error('Échec de la restauration du cache KV');
      progress(format + ' · relecture depuis le préfixe');
      const start = performance.now();
      for (const token of inputs) await e.forward([token], true, emptyStats(), signal);
      const elapsed = performance.now() - start;
      const replay = await read();
      if (!replay.every((v, i) => last[i] === v))
        throw Error('Logits différents après restauration en ' + format);
      results[format] = {
        predictions, kvBytes: bytes, snapshots: e.prefixCache.bytes,
        layers: kvLayers.length, capacity: e.kvCapacity, context: e.contextLimit,
        tokensPerSecond: inputs.length * 1000 / elapsed,
      };
    } finally {
      e.d.destroy();
    }
  }
  if (results.fp8.kvBytes * 12288 !== results.fp32.kvBytes * 3120)
    throw Error('Taille incorrecte du cache KV FP8 et de ses échelles');
  const prefixSavings = prefix.length * results.fp8.layers * (12288 - 3120);
  if (results.fp32.snapshots - results.fp8.snapshots !== prefixSavings)
    throw Error('Taille incorrecte des instantanés du préfixe FP8');
  return { ...results, inputs, relativeErrors };
}
