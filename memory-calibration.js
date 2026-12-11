import { modelMemoryTarget } from './model-memory.js';
import { createMemoryProbe } from './memory-probe.js';

export const CALIBRATION_KEY = 'olala.memory-calibration.v1';
export const MAX_CALIBRATION_MIB = Math.floor(
  Number.MAX_SAFE_INTEGER / 1024 ** 2,
);
const phases = ['ram', 'gpu', 'combined'];
const emptyPhases = () => ({ ram: null, gpu: null, combined: null });
const lockName = CALIBRATION_KEY + '.lock';
const stoppedReasons = new Set([
  'slow-page',
  'slow-memory',
  'allocation',
  'timeout',
  'gpu-unavailable',
  'ceiling',
  'previous-limit',
  'hidden',
  'stopped',
  'interrupted',
  'storage',
  'busy',
  'page-not-ready',
  'invalid-limit',
  'skipped',
]);
const limitingReasons = new Set([
  'slow-page',
  'slow-memory',
  'allocation',
  'timeout',
  'gpu-unavailable',
  'interrupted',
  'previous-limit',
]);
const ramTargets = [
  32, 64, 128, 192, 256, 384, 512, 640, 768, 1024, 1280, 1536, 1792, 2048, 2560,
  3072, 3584, 4096, 4608, 5120, 5632, 6144, 6656, 7168, 7680, 8192,
];

export function calibrationPlan({
  extended = false,
  modelTarget = modelMemoryTarget(),
  ramLimitMiB,
  gpuLimitMiB,
} = {}) {
  const usefulRAM = modelTarget.ramOnlyMiB;
  const ramLimit = (extended ? ramLimitMiB : undefined) ?? usefulRAM;
  const gpuLimit = (extended ? gpuLimitMiB : undefined) ?? modelTarget.gpuMiB;
  if (
    !Number.isInteger(ramLimit) ||
    ramLimit < 1 ||
    ramLimit > MAX_CALIBRATION_MIB ||
    !Number.isInteger(gpuLimit) ||
    gpuLimit < 0 ||
    gpuLimit > MAX_CALIBRATION_MIB
  )
    throw new RangeError('Plafond de calibration invalide.');
  const steps = [];
  let ramMiB = 0,
    gpuMiB = 0,
    target = 0;
  for (let index = 0; ramMiB < ramLimit || gpuMiB < gpuLimit; index++) {
    // The explicit large-device plan remains logarithmic above the desktop presets.
    target = ramTargets[index] ?? Math.ceil((target * 1.25) / 16) * 16;
    if (ramMiB < ramLimit) {
      ramMiB = Math.min(target, ramLimit);
      steps.push({ ramMiB, gpuMiB });
    }
    if (gpuMiB < gpuLimit) {
      gpuMiB = Math.min(target / 2, gpuLimit);
      steps.push({ ramMiB, gpuMiB });
    }
  }
  return steps;
}

function validPair(value) {
  return (
    value &&
    Number.isInteger(value.ramMiB) &&
    value.ramMiB >= 0 &&
    value.ramMiB <= MAX_CALIBRATION_MIB &&
    Number.isInteger(value.gpuMiB) &&
    value.gpuMiB >= 0 &&
    value.gpuMiB <= MAX_CALIBRATION_MIB &&
    (value.ramMiB > 0 || value.gpuMiB > 0)
  );
}

function validMeasurement(value) {
  return (
    validPair(value) &&
    Number.isFinite(value.ramMiBPerSecond) &&
    (value.ramMiB ? value.ramMiBPerSecond > 0 : value.ramMiBPerSecond === 0) &&
    Number.isFinite(value.gpuMiBPerSecond) &&
    (value.gpuMiB > 0
      ? value.gpuMiBPerSecond > 0
      : value.gpuMiBPerSecond === 0) &&
    Number.isFinite(value.frameMs) &&
    value.frameMs >= 0
  );
}

// Independent allocation sizes do not establish that the engine can bind
// a complete attention layer. Require both limits and a live binding test.
function supportsBindings(last, target) {
  return [
    [
      last?.maxStorageBufferBindingSize,
      target.requiredMaxStorageBufferBindingSize,
    ],
    [last?.maxBufferSize, target.requiredMaxBufferSize],
    [last?.testedBindingBytes, target.requiredBindingBytes],
  ].every(
    ([tested, needed]) =>
      Number.isSafeInteger(tested) &&
      Number.isSafeInteger(needed) &&
      needed > 0 &&
      tested >= needed,
  );
}

function validModelTarget(target) {
  return (
    validPair(target) &&
    target.ramMiB > 0 &&
    target.gpuMiB > 0 &&
    Number.isSafeInteger(target.ramOnlyMiB) &&
    target.ramOnlyMiB >= target.ramMiB &&
    target.ramOnlyMiB <= MAX_CALIBRATION_MIB &&
    Number.isSafeInteger(target.expertCacheMiB) &&
    target.expertCacheMiB > 0 &&
    Number.isFinite(target.kvBytes) &&
    target.kvBytes > 0 &&
    Number.isFinite(target.prefixMiB) &&
    target.prefixMiB >= 0
  );
}

export function calibrationOutcome(last, target) {
  const targetReached = Boolean(
    target && last && atMost(target, last) && supportsBindings(last, target),
  );
  if (targetReached) {
    return {
      targetReached,
      recommendation: {
        fixedWeights: 'resident',
        cacheMode: target.mixed ? 'tiered' : 'resident',
        ramMiB: 0,
        gpuMiB: target.expertCacheMiB,
        prefixMiB: target.prefixMiB,
      },
    };
  }
  return { targetReached, recommendation: partialBudgets(last, target) };
}

function partialBudgets(last, target) {
  if (!last || Math.min(last.ramMiB, last.gpuMiB) * 0.8 < 384) return null;
  const cache = (n) => Math.max(0, 16 * Math.floor((n * 0.8 - 384) / 16));
  const ram = cache(last.ramMiB);
  // Preserve space for long KV buffers even in tiered mode. A small device
  // can still keep part of its expert working set while the KV grows on demand.
  const gpuPool = cache(last.gpuMiB);
  const kvMiB = Math.ceil((target?.kvBytes ?? 0) / 1024 ** 2);
  const availableForKV = gpuPool - Math.min(256, gpuPool / 2);
  const gpu = 16 * Math.floor((gpuPool - Math.min(kvMiB, availableForKV)) / 16);

  const resident = gpu >= 1200 + 384 && ram >= 256 + 128;
  return {
    cacheMode: 'tiered',
    ramMiB: Math.min(
      target?.expertCacheMiB ?? Infinity,
      ram - (resident ? 256 : 0),
    ),
    gpuMiB: Math.min(
      target?.expertCacheMiB ?? Infinity,
      gpu - (resident ? 1200 : 0),
    ),
    fixedWeights: resident ? 'resident' : 'paged',
    prefixMiB: Math.min(64, target?.prefixMiB ?? 64),
  };
}

function storageFor(options) {
  try {
    return options?.storage ?? globalThis.localStorage;
  } catch {
    return null;
  }
}

function validBoundary(boundary) {
  return (
    boundary == null ||
    (limitingReasons.has(boundary.reason) &&
      (boundary.good === null || validPair(boundary.good)) &&
      (boundary.pending === null || validPair(boundary.pending)))
  );
}

function validPhases(item) {
  if (!phases.includes(item.phase)) return false;
  for (const phase of phases) {
    const result = item.phaseResults?.[phase];
    const stop = item.phaseStops?.[phase];
    const older = item.historicalPhaseResults?.[phase];
    if (older != null && !validMeasurement(older)) return false;
    if (
      result === undefined ||
      (result !== null &&
        (!validMeasurement(result) ||
          (phase === 'ram' && result.gpuMiB !== 0) ||
          (phase === 'gpu' && result.ramMiB !== 0)))
    )
      return false;
    if (
      stop === undefined ||
      (stop !== null &&
        !stoppedReasons.has(stop) &&
        !['disabled', 'prerequisite'].includes(stop))
    )
      return false;
    if (!item.boundaries || !validBoundary(item.boundaries[phase]))
      return false;
  }
  const joint = item.phaseResults.combined;
  return item.lastGood === null
    ? !(joint?.ramMiB && joint?.gpuMiB)
    : Boolean(
        joint?.ramMiB &&
          joint?.gpuMiB &&
          item.lastGood.ramMiB === joint.ramMiB &&
          item.lastGood.gpuMiB === joint.gpuMiB,
      );
}

function read(storage) {
  try {
    const item = JSON.parse(storage.getItem(CALIBRATION_KEY));
    if (
      ![1, 2].includes(item?.version) ||
      !['running', 'complete', 'skipped'].includes(item.status) ||
      !Number.isFinite(item.updatedAt) ||
      !Number.isInteger(item.step) ||
      !Number.isInteger(item.steps) ||
      item.step < 0 ||
      item.steps < item.step ||
      (item.lastGood !== null && !validMeasurement(item.lastGood)) ||
      (item.historicalGood != null && !validMeasurement(item.historicalGood)) ||
      !validBoundary(item.boundary) ||
      (item.version === 2 && !validPhases(item)) ||
      (item.modelTarget != null && !validModelTarget(item.modelTarget)) ||
      (item.pending !== null && !validPair(item.pending)) ||
      (item.status !== 'running' && !stoppedReasons.has(item.reason))
    )
      return null;
    return { ...item, ...calibrationOutcome(item.lastGood, item.modelTarget) };
  } catch {
    return null;
  }
}

let current = null;

function atMost(pair, upper) {
  return Boolean(
    upper && pair.ramMiB <= upper.ramMiB && pair.gpuMiB <= upper.gpuMiB,
  );
}

export function effectiveCalibrationCeiling(requested, boundary) {
  if (!boundary) return requested;
  return {
    ramMiB: Math.min(requested.ramMiB, boundary.good?.ramMiB ?? 0),
    gpuMiB: Math.min(requested.gpuMiB, boundary.good?.gpuMiB ?? 0),
  };
}

function tightestBoundary(previous, lastGood, pending, reason) {
  if (
    previous &&
    (!previous.good || (lastGood && atMost(previous.good, lastGood)))
  )
    return previous;
  const good = lastGood && { ramMiB: lastGood.ramMiB, gpuMiB: lastGood.gpuMiB };
  return { good, pending, reason };
}

export function getCalibration(options) {
  const item = read(storageFor(options));
  if (item?.status === 'running' && item.runId !== current?.runId) {
    const good = item.phaseResults
      ? item.phaseResults[item.phase]
      : item.lastGood;
    const boundary = item.phaseStops?.[item.phase]
      ? item.boundary
      : tightestBoundary(item.boundary, good, item.pending, 'interrupted');
    return {
      ...item,
      status: 'interrupted',
      reason: 'interrupted',
      boundary,
      ...(item.phaseResults
        ? {
            boundaries: { ...item.boundaries, [item.phase]: boundary },
            phaseStops: {
              ...item.phaseStops,
              [item.phase]: item.phaseStops[item.phase] ?? 'interrupted',
            },
          }
        : {}),
    };
  }
  return item;
}

export async function getCalibrationReview(options) {
  const locks = options?.locks ?? globalThis.navigator?.locks;
  if (locks?.query && !current) {
    try {
      const { held } = await locks.query();
      if (held.some((lock) => lock.name === lockName)) {
        const saved = read(storageFor(options));
        return {
          ...(saved ?? record('running', null)),
          status: 'running',
          reason: 'busy',
          external: true,
        };
      }
    } catch {
      /* The saved record can still be inspected without Web Locks. */
    }
  }
  return getCalibration(options);
}

function record(status, reason, fields = {}) {
  const item = {
    version: 2,
    phase: 'ram',
    phaseResults: emptyPhases(),
    historicalPhaseResults: emptyPhases(),
    phaseStops: emptyPhases(),
    boundaries: emptyPhases(),
    step: 0,
    steps: 0,
    lastGood: null,
    historicalGood: null,
    boundary: null,
    pending: null,
    ...fields,
    status,
    reason,
    updatedAt: Date.now(),
  };
  return Object.assign(
    item,
    calibrationOutcome(item.lastGood, item.modelTarget),
  );
}

function save(storage, item) {
  // A blocked, read-only or exhausted store must stop the test before the next
  // allocation; checking only the presence of window.localStorage misses these.
  storage.setItem(CALIBRATION_KEY, JSON.stringify(item));
}

async function exclusive(options, work) {
  if (current) return record('complete', 'busy');
  const locks = options?.locks ?? globalThis.navigator?.locks;
  if (locks?.request) {
    return locks.request(lockName, { ifAvailable: true }, (lock) =>
      lock ? work() : record('complete', 'busy'),
    );
  }
  return work();
}

export function skipCalibration(options) {
  return exclusive(options, () => {
    const storage = storageFor(options);
    const prior = getCalibration(options);
    if (prior) return prior;
    const skipped = record('skipped', 'skipped');
    try {
      save(storage, skipped);
    } catch {
      /* Defaults work without storage. */
    }
    return skipped;
  });
}

export function resetCalibration(options) {
  return exclusive(options, () => {
    try {
      storageFor(options).removeItem(CALIBRATION_KEY);
      return null;
    } catch {
      return record('complete', 'storage');
    }
  });
}

const stopError = (reason) =>
  Object.assign(new Error(reason), { stopReason: reason });

// First paint, window activation and a busy compositor can delay frames even
// in an empty tab. Establish that the visible page can paint before probing.
async function settlePage(signal) {
  signal.throwIfAborted();
  let raf, timer, cancel;
  try {
    await new Promise((resolve, reject) => {
      let prior,
        regular = 0;
      cancel = () => reject(signal.reason);
      signal.addEventListener('abort', cancel, { once: true });
      timer = setTimeout(() => reject(stopError('page-not-ready')), 5000);
      const frame = () => {
        const now = performance.now();
        regular = prior !== undefined && now - prior <= 100 ? regular + 1 : 0;
        if (regular >= 3) {
          resolve();
          return;
        }
        prior = now;
        raf = requestAnimationFrame(frame);
      };
      raf = requestAnimationFrame(frame);
    });
  } finally {
    clearTimeout(timer);
    cancelAnimationFrame(raf);
    signal.removeEventListener('abort', cancel);
  }
}

// Include a few frames even when the worker completes a small step immediately.
// Timer/worker completions can precede the next frame after an actual freeze.
async function measureWithFrames(probe, target, signal, warming) {
  let raf,
    timer,
    maxGap = 0,
    late = 0,
    frames = 0;
  let last = performance.now();
  let rejectHealth, enoughFrames;
  const health = new Promise((_, reject) => {
    rejectHealth = reject;
  });
  const painted = new Promise((resolve) => {
    enoughFrames = resolve;
  });
  function frame() {
    const now = performance.now(),
      gap = now - last;
    last = now;
    maxGap = Math.max(maxGap, gap);
    if (gap > 100) late++;
    if (!warming && (gap > 350 || late >= 3)) {
      rejectHealth(stopError('slow-page'));
      return;
    }
    if (++frames >= 3) enoughFrames();
    raf = requestAnimationFrame(frame);
  }
  const aborted = () => rejectHealth(signal.reason);
  signal.throwIfAborted();
  signal.addEventListener('abort', aborted, { once: true });
  try {
    raf = requestAnimationFrame(frame);
    timer = setTimeout(() => rejectHealth(stopError('timeout')), 25000);
    const [io] = await Promise.race([
      Promise.all([probe.measure(target), painted]),
      health,
    ]);
    const frameMs = Math.max(maxGap, performance.now() - last);
    if (frameMs > 350 || late >= 3) {
      if (!warming) throw stopError('slow-page');
      return { ...io, frameMs, warmupSlow: true };
    }
    return { ...io, frameMs };
  } finally {
    cancelAnimationFrame(raf);
    clearTimeout(timer);
    signal.removeEventListener('abort', aborted);
  }
}

function slowIO(results, sample) {
  if (results.length < 3) return false;
  return ['ramMiBPerSecond', 'gpuMiBPerSecond'].some((key) => {
    const rates = results
      .slice(-5)
      .map((s) => s[key])
      .filter((n) => n > 0)
      .sort((a, b) => a - b);
    if (rates.length < 3 || !(sample[key] > 0)) return false;
    return sample[key] < rates[Math.floor(rates.length / 2)] * 0.3;
  });
}

function verifyMeasurement(metrics, pair) {
  if (
    !validMeasurement(metrics) ||
    metrics.ramMiB !== pair.ramMiB ||
    metrics.gpuMiB !== pair.gpuMiB
  )
    throw Error('Mesure mémoire incomplète.');
}

function phasePlan(phase, ceiling) {
  if (!ceiling.ramMiB && !ceiling.gpuMiB) return [];
  if (phase === 'combined' && (!ceiling.ramMiB || !ceiling.gpuMiB)) return [];
  const base = calibrationPlan({
    extended: true,
    ramLimitMiB: Math.max(1, ceiling.ramMiB),
    gpuLimitMiB: ceiling.gpuMiB,
  });
  if (phase === 'combined') return base.filter((s) => s.ramMiB && s.gpuMiB);
  if (phase === 'ram') return base;
  return base
    .filter((s, i) => s.gpuMiB > (base[i - 1]?.gpuMiB ?? 0))
    .map((s) => ({ ramMiB: 0, gpuMiB: s.gpuMiB }));
}

export function limitsFromPrevious(prior) {
  if (prior?.boundaries) return { ...prior.boundaries };
  const bounds = emptyPhases();
  if (prior) {
    // Version 1 only measured a joint ladder. An explicit failure obtaining
    // the first adapter can also protect the new independent GPU phase.
    bounds.combined =
      prior.boundary ??
      (limitingReasons.has(prior.reason)
        ? tightestBoundary(null, prior.lastGood, prior.pending, prior.reason)
        : null);
    if (
      bounds.combined?.reason === 'gpu-unavailable' &&
      !bounds.combined.good?.gpuMiB
    )
      bounds.gpu = {
        reason: 'gpu-unavailable',
        good: null,
        pending: { ramMiB: 0, gpuMiB: bounds.combined.pending?.gpuMiB || 16 },
      };
  }
  return bounds;
}

export async function runCalibration(
  {
    signal,
    onProgress,
    extended = false,
    retake = false,
    modelTarget = modelMemoryTarget(),
    ramLimitMiB,
    gpuLimitMiB,
  } = {},
  options = {},
) {
  try {
    return await exclusive(options, async () => {
      const page = options.document ?? globalThis.document;
      const storage = storageFor(options);
      const prior = getCalibration(options);
      let ceiling;
      try {
        ceiling = (
          options.plan ??
          calibrationPlan({ extended, modelTarget, ramLimitMiB, gpuLimitMiB })
        ).at(-1);
        if (!validPair(ceiling) || !validModelTarget(modelTarget))
          throw new RangeError();
      } catch {
        return record('complete', 'invalid-limit');
      }
      const boundaries = limitsFromPrevious(prior);
      // Historical results are for review only. Each new pool starts from
      // zero, even if the previous run validated a larger allocation.
      const historicalPhaseResults = emptyPhases();
      for (const phase of phases) {
        const joint = phase === 'combined';
        const last =
          prior?.phaseResults?.[phase] ?? (joint ? prior?.lastGood : null);
        const best =
          prior?.historicalPhaseResults?.[phase] ??
          (joint ? prior?.historicalGood : null);
        historicalPhaseResults[phase] =
          best && (!last || atMost(last, best)) ? best : (last ?? null);
      }
      const historicalGood = historicalPhaseResults.combined;
      const runId = globalThis.crypto.randomUUID();
      let state = record('running', null, {
        runId,
        extended,
        modelTarget,
        ceiling,
        historicalGood,
        historicalPhaseResults,
        boundaries,
      });
      const stop = new AbortController();
      const cancel = () => stop.abort(stopError('stopped'));
      const hide = () => {
        if (page?.hidden) stop.abort(stopError('hidden'));
      };
      const measure = options.measureStep ?? measureWithFrames;
      const settle =
        options.settlePage ?? (options.measureStep ? null : settlePage);
      let started = false;
      function checkpoint(fields) {
        const next = record('running', null, { ...state, ...fields });
        if (started && read(storage)?.runId !== runId) throw stopError('busy');
        try {
          save(storage, next);
        } catch {
          throw stopError('storage');
        }
        started = true;
        current = state = next;
        onProgress?.(next);
      }
      function failureReason(err) {
        return (
          (stop.signal.aborted && stop.signal.reason?.stopReason) ||
          err?.stopReason ||
          (err?.name === 'TimeoutError' ? 'timeout' : 'allocation')
        );
      }
      let reason = 'ceiling';
      try {
        signal?.addEventListener('abort', cancel, { once: true });
        page?.addEventListener('visibilitychange', hide);
        if (signal?.aborted) cancel();
        hide();
        stop.signal.throwIfAborted();
        current = state;
        if (settle) await settle(stop.signal);
        // A custom plan is the single-session seam used for driver-level tests.
        for (const phase of options.plan ? ['combined'] : phases) {
          stop.signal.throwIfAborted();
          const isJoint = phase === 'combined';
          const phaseResults = state.phaseResults;
          let target =
            phase === 'ram'
              ? { ramMiB: ceiling.ramMiB, gpuMiB: 0 }
              : phase === 'gpu'
                ? { ramMiB: 0, gpuMiB: ceiling.gpuMiB }
                : options.plan
                  ? ceiling
                  : {
                      ramMiB: phaseResults.ram?.ramMiB ?? 0,
                      gpuMiB: phaseResults.gpu?.gpuMiB ?? 0,
                    };
          // A GPU-resident model requires only its host staging footprint.
          // If GPU residency cannot fit, a larger RAM tier can serve the
          // experts. The joint test actually holds those buffers together.
          if (
            isJoint &&
            !extended &&
            !options.plan &&
            phaseResults.gpu?.gpuMiB >= modelTarget.gpuMiB &&
            supportsBindings(phaseResults.gpu, modelTarget)
          )
            target.ramMiB = Math.min(target.ramMiB, modelTarget.ramMiB);
          let phaseStop = 'ceiling';
          let boundary = state.boundaries[phase];
          if (!options.plan && phase !== 'ram' && !ceiling.gpuMiB)
            phaseStop = 'disabled';
          else if (isJoint && (!target.ramMiB || !target.gpuMiB))
            phaseStop = 'prerequisite';
          else if (!retake && boundary) {
            const safe = effectiveCalibrationCeiling(target, boundary);
            if (!atMost(target, safe)) phaseStop = 'previous-limit';
            target = safe;
          }
          if (['disabled', 'prerequisite'].includes(phaseStop)) {
            state = record('running', null, {
              ...state,
              phaseStops: { ...state.phaseStops, [phase]: phaseStop },
            });
            continue;
          }
          const steps = options.plan
            ? options.plan.filter((s) => atMost(s, target))
            : phasePlan(phase, target);
          state = record('running', null, {
            ...state,
            phase,
            phaseCeiling: target,
            step: 0,
            steps: steps.length,
            pending: null,
            boundary,
          });
          let probe;
          const results = [];
          try {
            // Let the previous worker/device retire and check that the page
            // paints before creating the next pair of memory pools.
            if (started && settle) await settle(stop.signal);
            for (const [i, pair] of steps.entries()) {
              stop.signal.throwIfAborted();
              checkpoint({ step: i + 1, pending: pair });
              stop.signal.throwIfAborted();
              probe ??= (options.createProbe ?? createMemoryProbe)({
                signal: stop.signal,
                modelTarget,
              });
              const last = state.phaseResults[phase];
              const warming = !last || (!last.gpuMiB && pair.gpuMiB > 0);
              let metrics = await measure(probe, pair, stop.signal, warming);
              stop.signal.throwIfAborted();
              if (warming && metrics.warmupSlow) {
                if (settle) await settle(stop.signal);
                metrics = await measure(probe, pair, stop.signal, false);
                stop.signal.throwIfAborted();
              }
              verifyMeasurement(metrics, pair);
              if (slowIO(results, metrics)) {
                metrics = await measure(probe, pair, stop.signal);
                stop.signal.throwIfAborted();
                verifyMeasurement(metrics, pair);
                if (slowIO(results, metrics)) throw stopError('slow-memory');
              }
              results.push(metrics);
              if (
                retake &&
                boundary &&
                (boundary.pending
                  ? atMost(boundary.pending, metrics)
                  : !atMost(metrics, boundary.good))
              )
                boundary = null;
              checkpoint({
                lastGood:
                  isJoint && pair.ramMiB && pair.gpuMiB
                    ? metrics
                    : state.lastGood,
                phaseResults: { ...state.phaseResults, [phase]: metrics },
                pending: null,
                boundary,
                boundaries: { ...state.boundaries, [phase]: boundary },
              });
            }
          } catch (err) {
            phaseStop = failureReason(err);
            if (limitingReasons.has(phaseStop))
              boundary = tightestBoundary(
                boundary,
                state.phaseResults[phase],
                state.pending,
                phaseStop,
              );
          } finally {
            probe?.close();
          }
          // A renderer freeze, timeout or manual stop terminates the run. A
          // clean rejection can delimit one pool independently of the other.
          const pending = limitingReasons.has(phaseStop)
            ? (state.pending ??
              (phaseStop === 'previous-limit' ? boundary?.pending : null))
            : null;
          state = record('running', null, {
            ...state,
            pending,
            boundary,
            phaseStops: { ...state.phaseStops, [phase]: phaseStop },
            boundaries: { ...state.boundaries, [phase]: boundary },
          });
          if (phaseStop !== 'ceiling') {
            if (reason === 'ceiling' || phaseStop !== 'previous-limit')
              reason = phaseStop;
            if (
              ![
                'previous-limit',
                'allocation',
                'gpu-unavailable',
                'slow-memory',
              ].includes(phaseStop)
            )
              break;
          }
          // Persist the independent result before switching phase. A reload
          // here must not manufacture a failing allocation.
          if (!isJoint && started) checkpoint({});
        }
      } catch (err) {
        reason = failureReason(err);
      } finally {
        stop.abort();
        page?.removeEventListener('visibilitychange', hide);
        signal?.removeEventListener('abort', cancel);
        current = null;
      }
      const final = record('complete', reason, state);
      if (started && reason !== 'busy') {
        try {
          if (read(storage)?.runId === runId) save(storage, final);
        } catch {
          return { ...final, reason: 'storage' };
        }
      } else if (!started && reason === 'previous-limit' && prior) return prior;
      return final;
    });
  } catch {
    return record('complete', 'storage');
  }
}
