import assert from 'node:assert/strict';
import test from 'node:test';
import {
  CALIBRATION_KEY,
  MAX_CALIBRATION_MIB,
  calibrationOutcome,
  calibrationPlan,
  getCalibration,
  getCalibrationReview,
  resetCalibration,
  runCalibration,
  skipCalibration,
} from '../memory-calibration.js';
import { modelMemoryTarget } from '../model-memory.js';

const pair = (ramMiB, gpuMiB) => ({ ramMiB, gpuMiB });
const sample = (target, rate = 800) => ({
  ...target,
  ramMiBPerSecond: target.ramMiB ? rate : 0,
  gpuMiBPerSecond: target.gpuMiB ? rate : 0,
  frameMs: 18,
});
function environment(plan = calibrationPlan({ mobile: true }).slice(0, 5)) {
  const data = new Map();
  const storage = {
    getItem: (key) => data.get(key) ?? null,
    setItem: (key, value) => data.set(key, value),
    removeItem: (key) => data.delete(key),
  };
  let closes = 0;
  const allocations = [];
  return {
    storage,
    plan,
    allocations,
    document: Object.assign(new EventTarget(), { hidden: false }),
    locks: false,
    createProbe: () => ({
      close() {
        closes++;
      },
    }),
    measureStep: async (_, target) => {
      const saved = JSON.parse(storage.getItem(CALIBRATION_KEY));
      assert.deepEqual(saved.pending, target);
      allocations.push(target);
      return sample(target);
    },
    get closes() {
      return closes;
    },
  };
}

test('the model and context select identical calibration limits on mobile and desktop', () => {
  const modelTarget = modelMemoryTarget();
  const neutral = calibrationPlan({ modelTarget });
  assert.deepEqual(
    neutral.at(-1),
    pair(modelTarget.ramOnlyMiB, modelTarget.gpuMiB),
  );
  for (const mobile of [true, false]) {
    assert.deepEqual(calibrationPlan({ mobile }), neutral);
    assert.deepEqual(calibrationPlan({ mobile, extended: true }), neutral);
  }
  let last = pair(0, 0);
  for (const target of neutral) {
    assert.ok(target.ramMiB >= last.ramMiB && target.gpuMiB >= last.gpuMiB);
    assert.notEqual(
      target.ramMiB === last.ramMiB,
      target.gpuMiB === last.gpuMiB,
    );
    last = target;
  }
});

test('a validated pair is checkpointed before progression with conservative working reserves', async () => {
  const env = environment([pair(1536, 768), pair(6144, 3072)]);
  const reports = [];
  const record = await runCalibration(
    { onProgress: (s) => reports.push(s) },
    env,
  );
  assert.deepEqual(
    reports.map((s) => s.pending !== null),
    [true, false, true, false],
  );
  assert.equal(record.reason, 'ceiling');
  assert.deepEqual(reports[1].recommendation, {
    cacheMode: 'tiered',
    ramMiB: 832,
    gpuMiB: 112,
    fixedWeights: 'paged',
    prefixMiB: 0,
  });
  // A large FP32 KV working set gets space before the expert cache grows.
  assert.equal(record.targetReached, false);
  assert.equal(record.recommendation.fixedWeights, 'paged');
  assert.equal(record.recommendation.gpuMiB, 256);
  assert.equal(
    record.recommendation.ramMiB,
    modelMemoryTarget().expertCacheMiB,
  );
  assert.deepEqual(getCalibration(env), record);
  assert.equal(env.closes, 1);
});

test('interrupted reload reads the last good pair and avoids the unconfirmed palier', async () => {
  const env = environment();
  let interrupted;
  await runCalibration(
    {
      onProgress(s) {
        if (s.step === 3 && s.pending)
          interrupted = env.storage.getItem(CALIBRATION_KEY);
      },
    },
    env,
  );
  env.storage.setItem(CALIBRATION_KEY, interrupted);
  const recovered = getCalibration(env);
  assert.equal(recovered.reason, 'interrupted');
  assert.deepEqual(recovered.pending, env.plan[2]);
  assert.equal(recovered.lastGood.ramMiB, env.plan[1].ramMiB);
  env.allocations.length = 0;
  assert.equal((await runCalibration({}, env)).reason, 'previous-limit');
  assert.deepEqual(env.allocations, env.plan.slice(0, 2));
  env.allocations.length = 0;
  await runCalibration({}, env);
  assert.deepEqual(env.allocations, env.plan.slice(0, 2));
  assert.equal((await runCalibration({ retake: true }, env)).reason, 'ceiling');
});

test('GPU failure keeps RAM-only validation and produces no GPU budget', async () => {
  const env = environment();
  const base = env.measureStep;
  env.measureStep = (probe, target) => {
    if (target.gpuMiB)
      throw Object.assign(Error('Adapter unavailable'), {
        stopReason: 'gpu-unavailable',
      });
    return base(probe, target);
  };
  const end = await runCalibration({}, env);
  assert.equal(end.reason, 'gpu-unavailable');
  assert.equal(end.lastGood, null);
  assert.equal(end.recommendation, null);
  assert.deepEqual(end.pending, env.plan[1]);
  assert.equal(env.closes, 1);
});

test('slow I/O is checked twice with identical allocations before stopping the test', async () => {
  for (const recover of [false, true]) {
    const env = environment();
    const suspect = env.plan[3];
    let repeat = 0;
    env.measureStep = async (_, target) => {
      if (target === suspect && (++repeat === 1 || !recover))
        return sample(target, 20);
      return sample(target);
    };
    const end = await runCalibration({}, env);
    assert.equal(repeat, 2);
    assert.equal(end.reason, recover ? 'ceiling' : 'slow-memory');
    assert.deepEqual(end.pending, recover ? null : suspect);
  }
});

test('storage must accept checkpoints before allocation and corruption cannot set a budget', async () => {
  const env = environment();
  env.storage.setItem(
    CALIBRATION_KEY,
    '{"version":1,"status":"complete","lastGood":{}}',
  );
  assert.equal(getCalibration(env), null);
  env.storage.setItem = () => {
    throw Error('disabled');
  };
  const end = await runCalibration({}, env);
  assert.equal(end.reason, 'storage');
  assert.equal(env.allocations.length, 0);
  assert.equal(env.closes, 0);
});

test('a hidden page or manual stop keeps only finished steps without discarding a valid budget', async () => {
  for (const hidden of [true, false]) {
    const env = environment();
    const ctl = new AbortController();
    const base = env.measureStep;
    env.measureStep = (probe, target, signal) => {
      if (target !== env.plan[2]) return base(probe, target);
      if (hidden) {
        env.document.hidden = true;
        env.document.dispatchEvent(new Event('visibilitychange'));
      } else ctl.abort();
      signal.throwIfAborted();
    };
    const end = await runCalibration({ signal: ctl.signal }, env);
    assert.equal(end.reason, hidden ? 'hidden' : 'stopped');
    assert.deepEqual(end.pending, null);
    assert.equal(end.lastGood.gpuMiB, env.plan[1].gpuMiB);
    assert.equal(env.closes, 1);
  }
});

test('another active run cannot start, reset, or replace the pending checkpoint', async () => {
  const env = environment();
  const waiting = Promise.withResolvers();
  const reached = Promise.withResolvers();
  env.measureStep = async (_, target) => {
    reached.resolve();
    await waiting.promise;
    return sample(target);
  };
  const run = runCalibration({}, env);
  await reached.promise;
  assert.equal(getCalibration(env).status, 'running');
  assert.equal((await runCalibration({}, env)).reason, 'busy');
  assert.equal((await skipCalibration(env)).reason, 'busy');
  assert.equal((await resetCalibration(env)).reason, 'busy');
  waiting.resolve();
  await run;
  assert.equal(await resetCalibration(env), null);
  assert.equal(getCalibration(env), null);
  assert.equal((await skipCalibration(env)).status, 'skipped');
});

test('the actual frame heartbeat catches a main-thread stall before validating the next pair', async (t) => {
  const env = environment();
  delete env.measureStep;
  let clock = 0,
    stalled = false;
  const originalRaf = globalThis.requestAnimationFrame;
  const originalCancel = globalThis.cancelAnimationFrame;
  t.mock.method(performance, 'now', () => clock);
  globalThis.requestAnimationFrame = (cb) =>
    setImmediate(() => {
      const stall = allocations.length === 3 && !stalled;
      if (stall) stalled = true;
      clock += stall ? 450 : 16;
      cb(clock);
    });
  globalThis.cancelAnimationFrame = clearImmediate;
  t.after(() => {
    if (originalRaf) globalThis.requestAnimationFrame = originalRaf;
    else delete globalThis.requestAnimationFrame;
    if (originalCancel) globalThis.cancelAnimationFrame = originalCancel;
    else delete globalThis.cancelAnimationFrame;
  });
  const allocations = [];
  env.createProbe = () => ({
    measure(target) {
      allocations.push(target);
      return Promise.resolve(sample(target));
    },
    close() {},
  });
  const result = await runCalibration({}, env);
  assert.equal(result.reason, 'slow-page');
  assert.deepEqual(allocations, env.plan.slice(0, 3));
  assert.deepEqual(result.pending, env.plan[2]);
  assert.equal(result.lastGood.frameMs, 16);
});

test('review distinguishes another live tab from a crash and retains larger historical results', async () => {
  const env = environment();
  const previous = await runCalibration({}, env);
  const base = env.measureStep;
  let raw;
  env.measureStep = async () => {
    raw = env.storage.getItem(CALIBRATION_KEY);
    throw Error('fixture');
  };
  await runCalibration({}, env);
  env.storage.setItem(CALIBRATION_KEY, raw);
  env.locks = {
    query: async () => ({ held: [{ name: CALIBRATION_KEY + '.lock' }] }),
  };
  const live = await getCalibrationReview(env);
  assert.equal(live.reason, 'busy');
  assert.equal(live.external, true);
  env.locks = { query: async () => ({ held: [] }) };
  const lost = await getCalibrationReview(env);
  assert.equal(lost.reason, 'interrupted');
  assert.deepEqual(lost.historicalGood, previous.lastGood);
  assert.equal(lost.lastGood, null);
  assert.equal(lost.recommendation, null);
  env.measureStep = base;
  env.allocations.length = 0;
  await runCalibration({}, env);
  assert.deepEqual(env.allocations, []);
});

test('stopping a recheck does not erase knowledge of a previous failing rung', async () => {
  const env = environment();
  const base = env.measureStep;
  const failed = env.plan[3];
  env.measureStep = async (p, t) => {
    if (t === failed) throw Error('OOM');
    return base(p, t);
  };
  const first = await runCalibration({}, env);
  assert.deepEqual(first.pending, failed);
  const ctl = new AbortController();
  env.measureStep = async (p, t) => {
    if (t === env.plan[1]) ctl.abort();
    return base(p, t);
  };
  const second = await runCalibration({ signal: ctl.signal }, env);
  assert.equal(second.reason, 'stopped');
  assert.equal(second.pending, null);
  assert.deepEqual(second.boundary.pending, failed);
  env.measureStep = base;
  env.allocations.length = 0;
  await runCalibration({}, env);
  assert.deepEqual(env.allocations, env.plan.slice(0, 3));
  const full = await runCalibration({ retake: true }, env);
  assert.equal(full.boundary, null);
});

test('initial worker or GPU startup jank is rechecked at the same tiny pair before any growth', async () => {
  const env = environment([pair(32, 0), pair(32, 16), pair(64, 16)]);
  let settled = 0;
  env.settlePage = async () => {
    settled++;
  };
  const visits = [];
  env.measureStep = async (_probe, target, _signal, warming) => {
    visits.push(target);
    return { ...sample(target), warmupSlow: Boolean(warming) };
  };
  const end = await runCalibration({}, env);
  assert.equal(end.reason, 'ceiling');
  assert.deepEqual(visits, [
    env.plan[0],
    env.plan[0],
    env.plan[1],
    env.plan[1],
    env.plan[2],
  ]);
  assert.equal(settled, 3);
  assert.equal(end.recommendation, null);
});

test('no allocation is attempted and no limit is inferred when the idle viewport cannot settle', async () => {
  const env = environment();
  env.settlePage = () => {
    throw Object.assign(Error('timeout'), { stopReason: 'page-not-ready' });
  };
  const end = await runCalibration({}, env);
  assert.equal(end.reason, 'page-not-ready');
  assert.equal(end.boundary, null);
  assert.equal(getCalibration(env), null);
  assert.deepEqual(env.allocations, []);
});

test('explicit independent limits can exceed presets, retain the other pool, or select RAM only', async () => {
  for (const [ramMiB, gpuMiB] of [
    [4096, 8192],
    [97, 31],
    [20480, 256],
    [113, 0],
    [1, 1],
    [MAX_CALIBRATION_MIB, MAX_CALIBRATION_MIB],
  ]) {
    const plan = calibrationPlan({
      extended: true,
      ramLimitMiB: ramMiB,
      gpuLimitMiB: gpuMiB,
    });
    assert.deepEqual(plan.at(-1), { ramMiB, gpuMiB });
    assert.ok(plan.length < 250);
    let prior = pair(0, 0);
    for (const step of plan) {
      assert.ok(step.ramMiB >= prior.ramMiB && step.gpuMiB >= prior.gpuMiB);
      assert.notEqual(
        step.ramMiB === prior.ramMiB,
        step.gpuMiB === prior.gpuMiB,
      );
      prior = step;
    }
  }
  for (const limit of [-2, NaN, 0.75, Infinity, MAX_CALIBRATION_MIB + 1]) {
    assert.throws(
      () => calibrationPlan({ extended: true, gpuLimitMiB: limit }),
      RangeError,
    );
  }
  const env = environment();
  delete env.plan;
  const wide = await runCalibration(
    { extended: true, ramLimitMiB: 4096, gpuLimitMiB: 8192 },
    env,
  );
  assert.deepEqual(wide.ceiling, pair(4096, 8192));
  assert.equal(getCalibration(env).lastGood.gpuMiB, 8192);
  const ramOnly = await runCalibration(
    { extended: true, ramLimitMiB: 1024, gpuLimitMiB: 0 },
    env,
  );
  assert.equal(ramOnly.lastGood, null);
  assert.equal(ramOnly.phaseResults.ram.ramMiB, 1024);
  assert.equal(ramOnly.phaseResults.ram.gpuMiB, 0);
  assert.equal(ramOnly.recommendation, null);
});

function profiledEnvironment() {
  const env = environment();
  delete env.plan;
  const sessions = [];
  env.sessions = sessions;
  env.createProbe = () => {
    assert.ok(sessions.every((s) => s.closed));
    const session = {
      closed: false,
      visits: [],
      close() {
        this.closed = true;
      },
    };
    sessions.push(session);
    return session;
  };
  const measure = env.measureStep;
  env.measureStep = async (session, target) => {
    const saved = JSON.parse(env.storage.getItem(CALIBRATION_KEY));
    if (!session.phase) session.phase = saved.phase;
    assert.equal(session.phase, saved.phase);
    assert.equal(session.closed, false);
    session.visits.push(target);
    return measure(session, target);
  };
  return env;
}
const limits = (ramLimitMiB, gpuLimitMiB) => ({
  extended: true,
  ramLimitMiB,
  gpuLimitMiB,
});

test('an independent probe is released between RAM, GPU and actual joint tests, only joint tests produce budgets', async () => {
  const env = profiledEnvironment();
  const reports = [];
  const out = await runCalibration(
    { ...limits(1536, 768), onProgress: (r) => reports.push(r) },
    env,
  );
  assert.equal(out.reason, 'ceiling');
  assert.deepEqual(
    env.sessions.map((s) => s.phase),
    ['ram', 'gpu', 'combined'],
  );
  assert.ok(env.sessions.every((s) => s.closed));
  assert.ok(env.sessions[0].visits.every((s) => s.ramMiB && s.gpuMiB === 0));
  assert.ok(env.sessions[1].visits.every((s) => s.gpuMiB && s.ramMiB === 0));
  assert.ok(env.sessions[2].visits.every((s) => s.ramMiB && s.gpuMiB));
  assert.ok(
    reports
      .filter((r) => r.phase !== 'combined')
      .every((r) => !r.recommendation && !r.lastGood),
  );
  assert.deepEqual(out.phaseResults.ram, sample(pair(1536, 0)));
  assert.deepEqual(out.phaseResults.gpu, sample(pair(0, 768)));
  assert.deepEqual(out.phaseResults.combined, sample(pair(1536, 768)));
  assert.deepEqual(out.phaseResults.combined, out.lastGood);
  assert.deepEqual(out.phaseStops, {
    ram: 'ceiling',
    gpu: 'ceiling',
    combined: 'ceiling',
  });
  assert.deepEqual(out.recommendation, {
    cacheMode: 'tiered',
    ramMiB: 832,
    gpuMiB: 112,
    fixedWeights: 'paged',
    prefixMiB: 0,
  });
  assert.deepEqual(getCalibration(env), out);
});

test('clean isolated allocation limits bound the joint ladder and never restrict the other isolated pool on reload', async () => {
  const env = profiledEnvironment();
  const measure = env.measureStep;
  env.measureStep = async (s, t) => {
    const metrics = await measure(s, t);
    if (s.phase === 'gpu' && t.gpuMiB > 512) throw Error('OOM');
    if (s.phase === 'combined' && t.ramMiB > 768) throw Error('OOM');
    return metrics;
  };
  const out = await runCalibration(limits(1536, 768), env);
  assert.deepEqual(out.phaseResults.ram, sample(pair(1536, 0)));
  assert.deepEqual(out.phaseResults.gpu, sample(pair(0, 512)));
  assert.ok(env.sessions[2].visits.every((t) => t.gpuMiB <= 512));
  assert.deepEqual(out.lastGood, sample(pair(768, 384)));
  assert.equal(out.recommendation, null);
  assert.deepEqual(out.phaseStops, {
    ram: 'ceiling',
    gpu: 'allocation',
    combined: 'allocation',
  });
  assert.deepEqual(out.boundaries.gpu.good, pair(0, 512));
  assert.deepEqual(out.boundaries.combined.good, pair(768, 384));
  assert.equal(out.boundaries.ram, null);
  env.measureStep = measure;
  const ram = await runCalibration(limits(2048, 0), env);
  assert.deepEqual(ram.phaseResults.ram, sample(pair(2048, 0)));
  assert.deepEqual(ram.phaseStops, {
    ram: 'ceiling',
    gpu: 'disabled',
    combined: 'disabled',
  });
  assert.equal(ram.phaseResults.gpu, null);
  assert.equal(ram.recommendation, null);
  assert.deepEqual(ram.boundaries, out.boundaries);
  const again = await runCalibration(limits(2048, 768), env);
  assert.deepEqual(again.phaseResults.ram, ram.phaseResults.ram);
  assert.deepEqual(again.phaseResults.gpu, out.phaseResults.gpu);
  assert.deepEqual(again.lastGood, out.lastGood);
  assert.equal(again.reason, 'previous-limit');
  const retake = await runCalibration(
    { ...limits(2048, 768), retake: true },
    env,
  );
  assert.deepEqual(retake.lastGood, sample(pair(2048, 768)));
  assert.deepEqual(retake.boundaries, { ram: null, gpu: null, combined: null });
});

test('after a crash in the isolated GPU phase, reloading never starts memory work or retries the failed rung implicitly', async () => {
  const env = profiledEnvironment();
  let raw;
  await runCalibration(
    {
      ...limits(128, 64),
      onProgress: (r) => {
        if (r.phase === 'gpu' && r.pending?.gpuMiB === 32)
          raw = env.storage.getItem(CALIBRATION_KEY);
      },
    },
    env,
  );
  env.storage.setItem(CALIBRATION_KEY, raw);
  const before = env.sessions.length;
  const old = await getCalibrationReview(env);
  assert.equal(old.phase, 'gpu');
  assert.equal(old.reason, 'interrupted');
  assert.equal(old.phaseStops.gpu, 'interrupted');
  assert.deepEqual(old.phaseResults.ram, sample(pair(128, 0)));
  assert.deepEqual(old.phaseResults.gpu, sample(pair(0, 16)));
  assert.equal(old.phaseResults.combined, null);
  assert.equal(old.lastGood, null);
  assert.equal(old.recommendation, null);
  assert.equal(env.sessions.length, before);
  const out = await runCalibration(limits(192, 64), env);
  assert.equal(out.reason, 'previous-limit');
  assert.deepEqual(env.sessions[before + 1].visits, [pair(0, 16)]);
  assert.deepEqual(out.lastGood, sample(pair(192, 16)));
  assert.equal(out.recommendation, null);
});

test('missing GPU skips the joint phase but permits future RAM-only checks, while an isolated page freeze stops all subsequent work', async () => {
  for (const reason of ['gpu-unavailable', 'slow-page']) {
    const env = profiledEnvironment();
    const measure = env.measureStep;
    env.measureStep = async (s, t) => {
      const metrics = await measure(s, t);
      if (
        reason === 'slow-page'
          ? s.phase === 'ram' && t.ramMiB === 64
          : s.phase === 'gpu'
      )
        throw Object.assign(Error('fixture'), { stopReason: reason });
      return metrics;
    };
    const out = await runCalibration(limits(128, 64), env);
    assert.equal(out.reason, reason);
    assert.equal(out.lastGood, null);
    assert.equal(out.recommendation, null);
    if (reason === 'slow-page') {
      assert.deepEqual(
        env.sessions.map((s) => s.phase),
        ['ram'],
      );
      assert.equal(out.phaseStops.gpu, null);
      assert.equal(out.phaseStops.combined, null);
    } else {
      assert.deepEqual(
        env.sessions.map((s) => s.phase),
        ['ram', 'gpu'],
      );
      assert.equal(out.phaseStops.combined, 'prerequisite');
      env.measureStep = measure;
      const ram = await runCalibration(limits(384, 0), env);
      assert.equal(ram.phaseResults.ram.ramMiB, 384);
      assert.equal(ram.reason, 'ceiling');
      const retry = await runCalibration(limits(384, 64), env);
      assert.equal(retry.reason, 'previous-limit');
      assert.equal(retry.phaseResults.gpu, null);
      assert.equal(retry.phaseStops.combined, 'prerequisite');
    }
  }
});

test('previous joint-only records remain readable and their boundaries constrain only the relevant new phases', async () => {
  const env = profiledEnvironment();
  const prior = {
    version: 1,
    status: 'complete',
    reason: 'allocation',
    updatedAt: Date.now(),
    step: 5,
    steps: 10,
    lastGood: sample(pair(64, 32)),
    historicalGood: null,
    pending: pair(128, 32),
    boundary: {
      good: pair(64, 32),
      pending: pair(128, 32),
      reason: 'allocation',
    },
  };
  env.storage.setItem(CALIBRATION_KEY, JSON.stringify(prior));
  assert.deepEqual(getCalibration(env).lastGood, prior.lastGood);
  const out = await runCalibration(limits(192, 64), env);
  assert.equal(out.version, 2);
  assert.equal(out.phaseResults.ram.ramMiB, 192);
  assert.equal(out.phaseResults.gpu.gpuMiB, 64);
  assert.deepEqual(out.lastGood, prior.lastGood);
  assert.equal(out.reason, 'previous-limit');
});

test('restarting then stopping early keeps each older independent result without applying it', async () => {
  const env = profiledEnvironment();
  const older = await runCalibration(limits(1024, 512), env);
  const cancel = new AbortController();
  const out = await runCalibration(
    {
      ...limits(1024, 512),
      signal: cancel.signal,
      onProgress: (r) => {
        if (r.phase === 'ram' && r.pending?.ramMiB === 64) cancel.abort();
      },
    },
    env,
  );
  assert.equal(out.reason, 'stopped');
  assert.equal(out.phaseStops.ram, 'stopped');
  assert.equal(out.phaseStops.gpu, null);
  assert.deepEqual(out.phaseResults, {
    ram: sample(pair(32, 0)),
    gpu: null,
    combined: null,
  });
  assert.deepEqual(out.historicalPhaseResults, older.phaseResults);
  assert.equal(out.recommendation, null);
  assert.deepEqual(getCalibration(env), out);
});

function bindingEvidence(target) {
  return {
    maxStorageBufferBindingSize: target.requiredMaxStorageBufferBindingSize,
    maxBufferSize: target.requiredMaxBufferSize,
    testedBindingBytes: target.requiredBindingBytes,
  };
}

test('the default joint goal holds a complete model and configured KV without duplicating its expert banks in RAM', async () => {
  for (const mixed of [false, true]) {
    const target = modelMemoryTarget({
      context: 32768,
      kvFormat: 'fp8',
      mixed,
      prefixMiB: 128,
    });
    const env = profiledEnvironment();
    const originalProbe = env.createProbe;
    env.createProbe = (options) => {
      assert.equal(options.modelTarget, target);
      return originalProbe(options);
    };
    const measure = env.measureStep;
    env.measureStep = async (session, pair) => ({
      ...(await measure(session, pair)),
      ...(pair.gpuMiB ? bindingEvidence(target) : {}),
    });
    const out = await runCalibration({ modelTarget: target }, env);
    assert.equal(out.targetReached, true);
    assert.ok(target.ramOnlyMiB > target.ramMiB);
    assert.equal(out.phaseResults.ram.ramMiB, target.ramOnlyMiB);
    assert.equal(out.phaseResults.gpu.gpuMiB, target.gpuMiB);
    assert.deepEqual(out.phaseCeiling, pair(target.ramMiB, target.gpuMiB));
    assert.equal(out.lastGood.ramMiB, target.ramMiB);
    assert.equal(out.lastGood.gpuMiB, target.gpuMiB);
    assert.deepEqual(out.recommendation, {
      fixedWeights: 'resident',
      cacheMode: mixed ? 'tiered' : 'resident',
      ramMiB: 0,
      gpuMiB: target.expertCacheMiB,
      prefixMiB: 128,
    });
    assert.deepEqual(getCalibration(env), out);
    const short = calibrationOutcome(
      { ...out.lastGood, gpuMiB: target.gpuMiB - 1 },
      target,
    );
    assert.equal(short.targetReached, false);
    for (const key of [
      'testedBindingBytes',
      'maxStorageBufferBindingSize',
      'maxBufferSize',
    ]) {
      const evidence = { ...out.lastGood, [key]: out.lastGood[key] - 1 };
      assert.equal(calibrationOutcome(evidence, target).targetReached, false);
    }
    assert.equal(
      calibrationOutcome(
        sample(out.lastGood),
        modelMemoryTarget({
          context: 32768,
          kvFormat: 'fp32',
          mixed,
          prefixMiB: 128,
        }),
      ).targetReached,
      false,
    );
  }
});

test('short GPU uses the entire tested host tier in the joint phase and heads toward that fallback gradually', async () => {
  const target = modelMemoryTarget({ context: 32768, kvFormat: 'fp32' });
  const env = profiledEnvironment();
  const measure = env.measureStep;
  env.measureStep = async (s, t) => {
    const measured = await measure(s, t);
    if (s.phase === 'gpu' && t.gpuMiB > 384) throw Error('allocation');
    return { ...measured, ...(t.gpuMiB ? bindingEvidence(target) : {}) };
  };
  const out = await runCalibration({ modelTarget: target }, env);
  assert.equal(out.reason, 'allocation');
  assert.equal(out.targetReached, false);
  assert.deepEqual(out.phaseCeiling, pair(target.ramOnlyMiB, 384));
  assert.equal(out.lastGood.ramMiB, target.ramOnlyMiB);
  assert.equal(out.lastGood.gpuMiB, 384);
  assert.ok(env.sessions[2].visits.length > 5);
  assert.ok(env.sessions[2].visits.every((t) => t.gpuMiB <= 384));
});

test('passing byte totals without binding evidence cannot enable model residency', async () => {
  const target = modelMemoryTarget();
  const env = profiledEnvironment();
  const out = await runCalibration({ modelTarget: target }, env);
  assert.deepEqual(out.phaseCeiling, pair(target.ramOnlyMiB, target.gpuMiB));
  assert.equal(out.targetReached, false);
  assert.equal(out.recommendation.cacheMode, 'tiered');
  const upper = { ...sample(target), ...bindingEvidence(target) };
  // Removing GPU proof also rules out reusing an older report for a larger context.
  delete upper.testedBindingBytes;
  assert.equal(calibrationOutcome(upper, target).targetReached, false);
});
