// The recurrent state cannot be recovered by truncating a KV buffer. Save the
// Mamba state at the same token boundary as the attention keys and values.
const MIB = 1024 * 1024;
const INTERVAL = 256;
// Preserve short shared instructions at natural prefill boundaries as well.
const EARLY_OFFSETS = [24, 48, 96];

function matches(prefix, tokens) {
  return (
    prefix.length <= tokens.length && prefix.every((id, i) => id === tokens[i])
  );
}

function pieces(layer, position, kvTokenBytes = 3072 * 4) {
  const state = layer.state;
  if (layer.attn)
    return [
      [state.prev, state.prev.size],
      [state.kv, position * kvTokenBytes],
    ];
  // Only the previous token's rotated keys are read on the next step. The other
  // parity buffer is overwritten before it is used.
  return [
    state.phase,
    state.state,
    state.oldProj,
    state.kq[(position - 1) % 2],
  ].map((buffer) => [buffer, buffer.size]);
}

export class PrefixCache {
  constructor(engine) {
    this.engine = engine;
    this.entries = [];
    this.bytes = 0;
    this.limit = 512 * MIB;
  }
  evict(required) {
    while (this.entries.length && this.bytes + required > this.limit) {
      // Keep the system prefix while any less widely shared entry can go first.
      let index = this.entries.findIndex((entry) => !entry.system);
      if (index < 0) index = 0;
      const [entry] = this.entries.splice(index, 1);
      entry.buffers.forEach((buf) => buf.destroy());
      this.bytes -= entry.bytes;
    }
  }
  clear() {
    this.evict(this.limit + 1);
  }
  setBudgetMiB(mib) {
    if (!Number.isFinite(mib) || mib < 0)
      throw Error('Budget de préfixes invalide');
    this.limit = Math.floor(mib * MIB);
    this.evict(0);
  }
  batchEnd(start, length, batch, systemEnd) {
    let end = Math.min(length, start + batch);
    if (!this.limit) return end;
    if (start < systemEnd) end = Math.min(end, systemEnd);
    for (const offset of EARLY_OFFSETS) {
      const boundary = systemEnd + offset;
      if (start < boundary) end = Math.min(end, boundary);
    }
    return Math.min(end, INTERVAL * (Math.floor(start / INTERVAL) + 1));
  }
  async remember(next, systemEnd) {
    const e = this.engine,
      position = e.position;
    const system = position === systemEnd;
    const shortPrefix = EARLY_OFFSETS.includes(position - systemEnd);
    if (
      !position ||
      !this.limit ||
      (!system && !shortPrefix && position % INTERVAL && next == null)
    )
      return;
    const existing = this.entries.find(
      (entry) =>
        entry.ids.length === position && matches(entry.ids, e.processed),
    );
    if (existing) {
      if (next != null) existing.next = next;
      return;
    }
    const plan = e.layers.map((layer) => pieces(layer, position, e.kvTokenBytes));
    const sizes = plan.map((parts) => parts.reduce((sum, [, n]) => sum + n, 0));
    const bytes = sizes.reduce((a, b) => a + b, 0);
    if (bytes > this.limit) return;
    this.evict(bytes);
    const d = e.d,
      buffers = [];
    d.pushErrorScope('out-of-memory');
    try {
      for (const size of sizes)
        buffers.push(
          d.createBuffer({
            size,
            usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
          }),
        );
    } finally {
      const error = await d.popErrorScope();
      if (error) buffers.splice(0).forEach((b) => b.destroy());
    }
    if (!buffers.length) return;
    const encoder = d.createCommandEncoder();
    for (const [i, parts] of plan.entries()) {
      let offset = 0;
      for (const [source, n] of parts) {
        encoder.copyBufferToBuffer(source, 0, buffers[i], offset, n);
        offset += n;
      }
    }
    d.queue.submit([encoder.finish()]);
    this.entries.push({
      ids: e.processed.slice(),
      next,
      bytes,
      buffers,
      system,
    });
    this.bytes += bytes;
  }
  async restore(tokens, signal) {
    signal.throwIfAborted();
    const e = this.engine;
    const live =
      matches(e.processed, tokens) &&
      (e.position < tokens.length || e.lastPrediction != null)
        ? e.position
        : 0;
    let best;
    for (const entry of this.entries) {
      if (entry.ids.length <= (best?.ids.length ?? live)) continue;
      if (entry.ids.length === tokens.length && entry.next == null) continue;
      if (matches(entry.ids, tokens)) best = entry;
    }
    if (!best) {
      if (!live && e.position) e.reset();
      return {
        tokens: live,
        source: live ? 'live' : 'none',
        next: live === tokens.length ? e.lastPrediction : null,
      };
    }
    const position = best.ids.length;
    await e.growKV(position);
    signal.throwIfAborted();
    const encoder = e.d.createCommandEncoder();
    for (const [i, layer] of e.layers.entries()) {
      let offset = 0;
      for (const [target, n] of pieces(layer, position, e.kvTokenBytes)) {
        encoder.copyBufferToBuffer(best.buffers[i], offset, target, 0, n);
        offset += n;
      }
    }
    e.d.queue.submit([encoder.finish()]);
    e.position = position;
    e.processed = best.ids.slice();
    e.lastPrediction = best.next;
    this.entries.splice(this.entries.indexOf(best), 1);
    this.entries.push(best);
    return {
      tokens: position,
      source: 'snapshot',
      next: position === tokens.length ? best.next : null,
    };
  }
}
