import {
  readStoredPart,
  isStoredPart,
  readOPFSRange,
  storageParts,
  storeCoverage,
  pinFile,
  pinnedAmount,
  availableAmount,
} from './hf-storage.js';
import { WRITE_BYTES, withStagingFile } from './hf-stage.js';
import { hasHubCopy, modelObjectURL } from './model-origin.js';
export { getHubStorage, clearHubStorage } from './hf-storage.js';
// Read immutable Hub files directly from the browser. Signed CDN URLs only live
// in memory. Persistent coverage is indexed by revision and file offsets.
const MIB = 1024 ** 2;
const READ_LIMIT = 32 * MIB;
const options = {
  mode: 'cors',
  credentials: 'omit',
  cache: 'no-store',
  referrerPolicy: 'no-referrer',
};
function interruptible(promise, signal) {
  if (!signal) return promise;
  signal.throwIfAborted();
  return new Promise((resolve, reject) => {
    const abort = () => reject(signal.reason);
    signal.addEventListener('abort', abort, { once: true });
    promise
      .then(resolve, reject)
      .finally(() => signal.removeEventListener('abort', abort));
  });
}

function requestSignal(signal, timeout) {
  const deadline = AbortSignal.timeout(timeout);
  return signal ? AbortSignal.any([signal, deadline]) : deadline;
}

class RangeErrorHTTP extends Error {
  constructor(message, retry = false) {
    super(message);
    this.retry = retry;
  }
}

class StagingWriteError extends Error {
  constructor(cause) {
    super(cause.message, { cause });
  }
}

function initialLink() {
  return {
    active: 0,
    bytes: 0,
    reads: 0,
    rateSamples: 0,
    failed: 0,
    queuedBytes: 0,
    latency: 100,
    rate: (16 * MIB) / 1000,
    lastSample: -Infinity,
    retryAt: 0,
  };
}

// Times are learned from useful, disjoint reads in this tab. No synthetic
// speed test or race downloads extra bytes from either mirror.
export class WeightSourceRouter {
  constructor() {
    this.mode = 'auto';
    this.links = { ovh: initialLink(), hf: initialLink() };
  }

  setMode(mode) {
    if (!['auto', 'both', 'hf', 'ovh'].includes(mode))
      throw Error('Source de poids inconnue');
    this.mode = mode;
  }

  choose(sources, size) {
    if (sources.length === 1) return sources[0];
    const now = performance.now();
    const ready = sources.filter((id) => this.links[id].retryAt <= now);
    if (!ready.length)
      return sources.reduce((a, b) =>
        this.links[a].retryAt <= this.links[b].retryAt ? a : b,
      );
    if (ready.includes(this.mode)) return this.mode;
    if (this.mode === 'both') {
      return ready.reduce((a, b) => {
        const first = this.links[a],
          second = this.links[b];
        if (first.active !== second.active)
          return first.active < second.active ? a : b;
        return first.lastSample <= second.lastSample ? a : b;
      });
    }
    const sample = ready.find((id) => {
      const link = this.links[id];
      return link.active === 0 && now - link.lastSample >= 60000;
    });
    if (sample) return sample;
    const cost = (id) => {
      const link = this.links[id];
      return (
        link.latency * (1 + link.active / 6) +
        (link.queuedBytes + size) / link.rate
      );
    };
    return ready.reduce((a, b) => (cost(a) <= cost(b) ? a : b));
  }

  status() {
    const view = ({
      active,
      bytes,
      reads,
      failed,
      latency,
      rate,
      rateSamples,
    }) => ({
      active,
      bytes,
      reads,
      failed,
      latencyMs: reads ? Math.round(latency) : null,
      bytesPerSecond: rateSamples ? Math.round(rate * 1000) : null,
    });
    return {
      mode: this.mode,
      hf: view(this.links.hf),
      ovh: view(this.links.ovh),
    };
  }
}

const weightRouter = new WeightSourceRouter();
export const setWeightSource = (mode) => weightRouter.setMode(mode);
export const weightSourceStatus = () => weightRouter.status();
export const weightRequestsActive = () =>
  weightRouter.links.ovh.active + weightRouter.links.hf.active > 0;

async function verifiedRead(
  url,
  start,
  size,
  total,
  signal,
  onTransfer,
  fromBucket,
  timing,
  headerTimeout,
  write,
) {
  const end = start + size - 1,
    whole = size === total,
    source = fromBucket ? 'OVHcloud S3' : 'Hugging Face';
  const headersController = new AbortController();
  const deadline = requestSignal(signal, 90000);
  const timer = setTimeout(() => headersController.abort(), headerTimeout);
  let response;
  try {
    response = await fetch(url, {
      ...options,
      redirect: fromBucket ? 'error' : 'follow',
      signal: AbortSignal.any([deadline, headersController.signal]),
      headers: whole && !fromBucket ? {} : { Range: `bytes=${start}-${end}` },
    });
  } finally {
    clearTimeout(timer);
  }
  timing.headers = performance.now();
  const span = response.headers.get('Content-Range');
  const length = response.headers.get('Content-Length');
  if (response.status !== 206 && !(whole && response.status === 200)) {
    await response.body?.cancel();
    const status = response.status;
    throw new RangeErrorHTTP(
      `${source} · HTTP ${status} pour la plage demandée.`,
      status === 408 || status === 429 || status >= 500,
    );
  }
  // A complete tokenizer.json may be gzip encoded; its wire length can differ
  // from its decoded length. Always count and bound the actual stream below.
  if (
    (span !== null && span !== `bytes ${start}-${end}/${total}`) ||
    (response.status === 206 && length !== null && Number(length) !== size) ||
    !response.body
  ) {
    await response.body?.cancel();
    throw new RangeErrorHTTP(`Tranche ${source} incorrecte.`);
  }
  let reader, transferBuffer;
  if (write) {
    try {
      reader = response.body.getReader({ mode: 'byob' });
      transferBuffer = new ArrayBuffer(WRITE_BYTES);
    } catch {
      // Fetch streams need not expose a byte reader in every browser.
    }
  }
  reader ??= response.body.getReader();
  const result = write ? null : new Uint8Array(size);
  let offset = 0;
  try {
    while (true) {
      const { done, value } = transferBuffer
        ? await reader.read(new Uint8Array(transferBuffer), {
            min: Math.min(WRITE_BYTES, Math.max(1, size - offset)),
          })
        : await reader.read();
      // A BYOB read with a minimum can return the final short view with
      // done=true. Its bytes are still part of the verified response.
      if (done && !value?.byteLength) break;
      if (transferBuffer) transferBuffer = value.buffer;
      onTransfer?.('network', value.byteLength);
      if (value.byteLength > size - offset) {
        timing.resumable = 0;
        await reader.cancel();
        throw new RangeErrorHTTP(
          `La réponse ${source} dépasse la taille attendue.`,
        );
      }
      if (write) {
        for (let at = 0; at < value.byteLength; at += WRITE_BYTES) {
          const part = value.subarray(at, at + WRITE_BYTES);
          try {
            await write(start + offset, part);
          } catch (error) {
            await reader.cancel().catch(() => {});
            throw new StagingWriteError(error);
          }
          offset += part.byteLength;
          // With an exact 206 range header, a transport failure can resume at
          // the next byte. Keep the last block pending until EOF is verified.
          if (span !== null && response.status === 206 && offset < size)
            timing.resumable = offset;
        }
      } else {
        result.set(value, offset);
        offset += value.byteLength;
      }
      if (done) break;
    }
  } finally {
    reader.releaseLock();
  }
  if (offset !== size)
    throw new RangeErrorHTTP(`Tranche ${source} incomplète.`, true);
  return result?.buffer;
}

export class HubFile {
  constructor(url, total, onTransfer, storageBase, router = weightRouter) {
    this.onTransfer = onTransfer;
    const source = new URL(url);
    if (
      source.origin !== 'https://huggingface.co' ||
      source.username ||
      source.password ||
      !/^\/[^/]+\/[^/]+\/resolve\/[0-9a-f]{40}\/.+/.test(source.pathname) ||
      !Number.isSafeInteger(total) ||
      total < 1
    )
      throw Error('Fichier Hugging Face ou révision invalide.');
    // All storage keys retain the pinned Hub identity across origin changes.
    this.url = source.origin + source.pathname;
    this.objectURL = modelObjectURL(this.url, storageBase);
    this.sources = [];
    if (this.objectURL) this.sources.push('ovh');
    if (hasHubCopy(this.url)) this.sources.push('hf');
    if (!this.sources.length) throw Error('Aucune source pour cet expert Q8.');
    this.router = router;
    this.total = total;
    this.cdn = null;
    this.recheck = 0;
    this.resolving = null;
    this.reads = new Set();
  }

  async resolveCDN() {
    if (Date.now() < this.recheck) return this.cdn;
    if (this.resolving) return this.resolving;
    this.resolving = (async () => {
      let cdn = null;
      try {
        const response = await fetch(this.url + '?download=true', {
          ...options,
          method: 'HEAD',
          signal: AbortSignal.timeout(this.sources.length > 1 ? 4000 : 12000),
        });
        const length = response.headers.get('Content-Length');
        if (
          response.ok &&
          response.redirected &&
          (length === null || Number(length) === this.total)
        ) {
          const signed = new URL(response.url);
          if (
            signed.protocol === 'https:' &&
            signed.origin !== 'https://huggingface.co'
          )
            cdn = signed.href;
        }
      } catch {
        /* A Hub range request can also negotiate its own redirect. */
      }
      this.cdn = cdn;
      this.recheck = Date.now() + (cdn ? 900000 : 30000);
      this.resolving = null;
      return cdn;
    })();
    return this.resolving;
  }

  async read(start, size, signal, stats) {
    if (
      !Number.isSafeInteger(start) ||
      start < 0 ||
      !Number.isSafeInteger(size) ||
      size < 1 ||
      size > READ_LIMIT ||
      start > this.total - size
    )
      throw RangeError(
        'Plage de fichier Hugging Face invalide (32 Mio maximum).',
      );
    signal?.throwIfAborted();
    // Disjoint requests run concurrently. If another reader is filling an
    // overlapping interval, query disk coverage after its transaction commits.
    const end = start + size;
    const preceding = [...this.reads].filter(
      (r) => r.start < end && start < r.end,
    );
    const covering = preceding.find((r) => r.start <= start && r.end >= end);
    if (covering) {
      try {
        const bytes = await interruptible(covering.pending, signal);
        return bytes.slice(start - covering.start, end - covering.start);
      } catch {
        signal?.throwIfAborted();
        // A previous caller may have cancelled its transfer. This caller's
        // read can still use persisted bytes or make its own request below.
      }
    }
    const pending = (async () => {
      if (preceding.length)
        await interruptible(
          Promise.allSettled(preceding.map((r) => r.pending)),
          signal,
        );
      return this.readCovered(start, size, signal, stats);
    })();
    const active = { start, end, pending };
    this.reads.add(active);
    try {
      return await pending;
    } finally {
      this.reads.delete(active);
    }
  }

  async readCovered(start, size, signal, stats, getParts = storageParts) {
    if (getParts === storageParts) {
      const bytes = await readOPFSRange(this.url, start, size, signal);
      if (bytes) {
        this.onTransfer?.('disk', size);
        if (stats) stats.originHits = (stats.originHits ?? 0) + 1;
        return bytes;
      }
    }
    const { parts, epoch } = await interruptible(
      getParts(this.url, start, size),
      signal,
    );
    if (!parts.some(isStoredPart))
      return this.readMissing(start, size, epoch, signal, stats);

    // IndexedDB pieces can have independent backing files. Read their bytes
    // individually and keep only one temporary fragment alongside the result.
    let output = parts.length === 1 ? null : new Uint8Array(size);
    for (const part of parts) {
      signal?.throwIfAborted();
      let bytes;
      if (isStoredPart(part)) {
        try {
          bytes = await interruptible(readStoredPart(part, signal), signal);
          this.onTransfer?.('disk', part.size);
        } catch (error) {
          if (
            !part.opfs ||
            !['NotFoundError', 'DataError'].includes(error.name)
          )
            throw error;
          // The storage index has discarded the broken shard's coverage.
          bytes = new Uint8Array(
            await this.readMissing(part.start, part.size, epoch, signal, stats),
          );
        }
      } else {
        bytes = new Uint8Array(
          await this.readMissing(part.start, part.size, epoch, signal, stats),
        );
      }
      if (output) output.set(bytes, part.start - start);
      else
        output =
          bytes.byteLength === bytes.buffer.byteLength ? bytes : bytes.slice();
    }
    if (stats) stats.originHits = (stats.originHits ?? 0) + 1;
    return output.buffer;
  }

  async readMissing(start, size, epoch, signal, stats) {
    if (stats) stats.originMisses = (stats.originMisses ?? 0) + 1;
    const bytes = await this.networkRead(start, size, signal);
    if (stats) stats.hubBytes = (stats.hubBytes ?? 0) + size;
    // Finish the write of a validated body even if this caller is stopped.
    // Overlapping waiters then see the committed coverage on their next read.
    await storeCoverage(this.url, this.total, start, bytes, epoch);
    signal?.throwIfAborted();
    return bytes;
  }

  pin(signal, onProgress) {
    return pinFile(this, signal, onProgress);
  }

  pinnedBytes() {
    return pinnedAmount(this.url, this.total);
  }

  availableBytes() {
    return availableAmount(this.url, this.total);
  }

  async fetchSource(id, start, size, signal, timing, onBytes, write) {
    const bucket = id === 'ovh',
      whole = size === this.total;
    const origin = bucket
      ? this.objectURL
      : whole
        ? this.url
        : `${this.url}?slice=${start}-${start + size - 1}`;
    const cdn =
      !bucket && !whole ? await interruptible(this.resolveCDN(), signal) : null;
    const read = (url) =>
      verifiedRead(
        url,
        start,
        size,
        this.total,
        signal,
        onBytes,
        bucket,
        timing,
        this.sources.length > 1 ? 8000 : 90000,
        write,
      );
    if (!cdn) return read(origin);
    try {
      return await read(cdn);
    } catch (error) {
      signal?.throwIfAborted();
      if (this.cdn === cdn) {
        this.cdn = null;
        this.recheck = Date.now() + 30000;
      }
      // The Hub can issue a fresh, range-specific signed redirect. With a
      // mirrored checkpoint an alternative host can already serve this range.
      if (
        this.sources.length > 1 ||
        error instanceof StagingWriteError ||
        timing.resumable
      )
        throw error;
      return read(origin);
    }
  }

  async readPart(start, size, signal, preferred, write) {
    const tried = new Set();
    let source = preferred ?? this.router.choose(this.sources, size);
    let lastError,
      staged = 0;
    for (let attempt = 0; attempt < 3; attempt++) {
      signal?.throwIfAborted();
      const link = this.router.links[source];
      const started = performance.now(),
        timing = {};
      const remainingBytes = size - staged;
      link.active++;
      link.queuedBytes += remainingBytes;
      try {
        const result = await this.fetchSource(
          source,
          start + staged,
          remainingBytes,
          signal,
          timing,
          (type, n) => {
            link.bytes += n;
            this.onTransfer?.(type, n);
          },
          write,
        );
        const finished = performance.now();
        const measured = (old, value) =>
          link.reads ? old * 0.7 + value * 0.3 : value;
        link.latency = measured(
          link.latency,
          Math.max(1, timing.headers - started),
        );
        if (remainingBytes >= 64 * 1024) {
          const rate = remainingBytes / Math.max(1, finished - timing.headers);
          link.rate = link.rateSamples ? link.rate * 0.7 + rate * 0.3 : rate;
          link.rateSamples++;
        }
        link.lastSample = finished;
        link.retryAt = 0;
        link.reads++;
        return result;
      } catch (error) {
        if (error instanceof StagingWriteError) throw error.cause;
        signal?.throwIfAborted();
        staged += timing.resumable ?? 0;
        link.failed++;
        link.retryAt = performance.now() + 30000;
        lastError =
          error instanceof RangeErrorHTTP
            ? error
            : Error(
                `Lecture directe ${source === 'ovh' ? 'OVHcloud S3' : 'Hugging Face'} impossible (réseau ou CORS).`,
              );
        tried.add(source);
        const remaining = this.sources.filter((id) => !tried.has(id));
        if (remaining.length) source = this.router.choose(remaining, size);
        else if (
          attempt >= 2 ||
          (error instanceof RangeErrorHTTP && !error.retry)
        )
          break;
        else {
          tried.clear();
          source = this.router.choose(this.sources, size);
          await interruptible(
            new Promise((ok) => setTimeout(ok, 300 * 2 ** attempt)),
            signal,
          );
        }
      } finally {
        link.active--;
        link.queuedBytes -= remainingBytes;
      }
    }
    throw lastError;
  }

  async streamRange(start, size, signal, commit) {
    if (
      !Number.isSafeInteger(start) ||
      start < 0 ||
      !Number.isSafeInteger(size) ||
      size < 1 ||
      size > READ_LIMIT ||
      start > this.total - size
    )
      throw RangeError('Plage de préchargement invalide.');
    signal?.throwIfAborted();
    const boundedReads = async () => {
      for (let offset = 0; offset < size; offset += WRITE_BYTES) {
        signal?.throwIfAborted();
        const length = Math.min(WRITE_BYTES, size - offset);
        const bytes = await this.networkRead(start + offset, length, signal);
        signal?.throwIfAborted();
        await commit(start + offset, new Blob([bytes]));
      }
    };
    if (size <= WRITE_BYTES) return boundedReads();
    return withStagingFile(async (handle, writer) => {
      await this.networkRead(start, size, signal, (at, data) =>
        writer.write({ type: 'write', position: at - start, data }),
      );
      await writer.close();
      const file = await handle.getFile();
      if (file.size !== size)
        throw Error('Taille du fichier temporaire incorrecte.');
      for (let offset = 0; offset < size; offset += WRITE_BYTES) {
        signal?.throwIfAborted();
        await commit(
          start + offset,
          file.slice(offset, Math.min(offset + WRITE_BYTES, size)),
        );
      }
    }, boundedReads);
  }

  async networkRead(start, size, signal, write) {
    signal?.throwIfAborted();
    // Pinning and inference normally request several independent intervals.
    // In dual-source mode, one large isolated interval can use both links too.
    if (
      this.router.mode !== 'both' ||
      this.sources.length !== 2 ||
      size < 2 * MIB ||
      this.sources.some(
        (id) => this.router.links[id].retryAt > performance.now(),
      )
    )
      return this.readPart(start, size, signal, undefined, write);
    const first = Math.floor(size / 2),
      other = size - first;
    const stop = new AbortController();
    const abort = signal ? AbortSignal.any([signal, stop.signal]) : stop.signal;
    const reads = [
      this.readPart(start, first, abort, this.sources[0], write),
      this.readPart(start + first, other, abort, this.sources[1], write),
    ];
    try {
      const [left, right] = await Promise.all(reads);
      if (write) return;
      const bytes = new Uint8Array(size);
      bytes.set(new Uint8Array(left));
      bytes.set(new Uint8Array(right), first);
      return bytes.buffer;
    } finally {
      stop.abort();
      await Promise.allSettled(reads);
    }
  }
}
