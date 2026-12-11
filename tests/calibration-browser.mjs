// Run against a locally served build with a disposable desktop browser profile.
// BROWSER selects the executable. --vulkan uses the Intel Linux rendering path.
// --layout-report FILE checks only the layout, using a saved calibration record.
import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import { once } from 'node:events';
import { mkdtemp, readFile, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { setTimeout as delay } from 'node:timers/promises';

const site = process.argv[2];
const layoutFlag = process.argv.indexOf('--layout-report');
const layoutReport = layoutFlag < 0 ? null : process.argv[layoutFlag + 1];
if (!site || (layoutFlag >= 0 && !layoutReport))
  throw Error(
    'Usage: node tests/calibration-browser.mjs URL [--vulkan | --layout-report FILE]',
  );
const profile = await mkdtemp(join(tmpdir(), 'olala-calibration-'));
const vulkan = process.argv.includes('--vulkan');
const browser = spawn(
  process.env.BROWSER || 'chromium',
  [
    '--user-data-dir=' + profile,
    '--remote-debugging-port=0',
    '--no-first-run',
    '--no-default-browser-check',
    ...(vulkan
      ? [
          '--ozone-platform=x11',
          '--enable-features=Vulkan',
          '--use-angle=vulkan',
        ]
      : []),
    'about:blank',
  ],
  { stdio: ['ignore', 'ignore', 'pipe'] },
);
let bootLog = '';
browser.stderr.on('data', (line) => {
  bootLog = (bootLog + line).slice(-4096);
});
const ended = once(browser, 'exit');
async function until(fn, ms = 25000, period = 65) {
  const start = Date.now();
  let lastError;
  while (Date.now() - start < ms) {
    if (browser.exitCode !== null || browser.signalCode)
      throw Error('Browser exited: ' + bootLog);
    try {
      const value = await fn();
      if (value) return value;
    } catch (e) {
      lastError = e;
    }
    await delay(period);
  }
  throw lastError || Error('Timed out: ' + String(fn).slice(0, 140));
}
function connect(url) {
  const ws = new WebSocket(url),
    ready = once(ws, 'open'),
    pending = new Map(),
    events = new Map();
  let serial = 0;
  ws.addEventListener('message', ({ data }) => {
    const msg = JSON.parse(data);
    events.get(msg.method)?.(msg.params);
    const item = pending.get(msg.id);
    if (!item) return;
    pending.delete(msg.id);
    msg.error
      ? item.reject(Error(msg.error.message))
      : item.resolve(msg.result);
  });
  ws.addEventListener('close', () => {
    for (const op of pending.values()) op.reject(Error('CDP closed'));
    pending.clear();
  });
  return {
    close: () => ws.close(),
    nextEvent(name) {
      return new Promise((resolve, reject) => {
        const timeout = setTimeout(() => {
          events.delete(name);
          reject(Error('Event timed out: ' + name));
        }, 35000);
        events.set(name, (data) => {
          clearTimeout(timeout);
          events.delete(name);
          resolve(data);
        });
      });
    },
    async send(method, params = {}) {
      await ready;
      const id = ++serial;
      return new Promise((resolve, reject) => {
        pending.set(id, { resolve, reject });
        ws.send(JSON.stringify({ id, method, params }));
      });
    },
  };
}
let page, remote, port;
async function tab(id) {
  const target = await until(async () =>
    (
      await (await fetch('http://127.0.0.1:' + port + '/json/list')).json()
    ).find((t) => t.id === id),
  );
  page = connect(target.webSocketDebuggerUrl);
  await page.send('Page.bringToFront');
}
async function evaluate(expression) {
  const r = await page.send('Runtime.evaluate', {
    expression,
    awaitPromise: true,
    returnByValue: true,
  });
  if (r.exceptionDetails)
    throw Error(
      r.exceptionDetails.exception?.description || r.exceptionDetails.text,
    );
  return r.result.value;
}
const click = (id) =>
  evaluate('document.getElementById(' + JSON.stringify(id) + ').click()');
const visible = (id) =>
  evaluate(
    '!!document.getElementById(' +
      JSON.stringify(id) +
      ')?.getClientRects().length',
  );
const ready = () =>
  until(() =>
    evaluate(
      "!!document.querySelector('#form')?.onsubmit && document.readyState === 'complete'",
    ),
  );
const record = () =>
  evaluate("JSON.parse(localStorage.getItem('olala.memory-calibration.v1'))");
const dialog = () =>
  evaluate("document.querySelector('#memory-onboarding')?.open");
const budgets = () =>
  evaluate(
    "['hot','warm','fixed-weights','cache-mode','prefix-budget'].map(id=>document.getElementById(id).value)",
  );

async function setManualTarget(ram, gpu) {
  await click('memory-extended');
  await evaluate(`for (const [id,n] of [['memory-ram-limit',${ram}],['memory-gpu-limit',${gpu}]]) {
    const field=document.getElementById(id); field.value=n; field.dispatchEvent(new Event('input',{bubbles:true}));
  }`);
}

// This function runs inside the page, so it checks the actual CSS boxes and hit targets.
function inspectDialogLayout(review) {
  const modal = document.getElementById('memory-onboarding');
  const body = modal.querySelector('.calibration-body');
  const errors = [];
  for (const element of [document.documentElement, modal, body]) {
    if (element.scrollWidth > element.clientWidth + 1)
      errors.push(
        (element.id || element.className || 'page') + ' scrolls horizontally',
      );
  }
  if (review) {
    let previousBottom = -Infinity;
    const values = ['ram', 'gpu', 'combined'].map((phase) =>
      document.getElementById('memory-phase-' + phase),
    );
    const measure = document.createElement('canvas').getContext('2d');
    for (const value of values) {
      const id = value.id;
      const row = value.parentElement.getBoundingClientRect();
      const box = value.getBoundingClientRect();
      const text = document.createRange();
      text.selectNodeContents(value);
      const lines = [...text.getClientRects()];
      if (row.top < previousBottom - 1)
        errors.push(id + ' shares a row with the preceding phase');
      previousBottom = row.bottom;
      // A legitimate short status can have an intrinsic width below 90 px.
      // Long values must have room to wrap by word; a zero-width box wraps by character.
      measure.font = getComputedStyle(value).font;
      const readableWidth = Math.min(
        90,
        measure.measureText(value.textContent).width,
      );
      if (!lines.length || box.width + 1 < readableWidth)
        errors.push(
          id + ' has only ' + Math.round(box.width) + ' px for its value',
        );
      if (
        lines.some(
          (line) => line.left < box.left - 1 || line.right > box.right + 1,
        )
      )
        errors.push(id + ' text spills out of its value column');
    }
    for (const value of values) {
      value.scrollIntoView({ block: 'center' });
      const box = value.getBoundingClientRect();
      const hit = document.elementFromPoint(
        box.x + box.width / 2,
        box.y + box.height / 2,
      );
      if (!value.contains(hit))
        errors.push(value.id + ' is covered when scrolled into view');
    }
  }
  const buttons = [
    ...modal.querySelectorAll('.calibration-actions button:not([hidden])'),
  ];
  if (
    !buttons.some(
      (button) => button.id === (review ? 'memory-skip' : 'memory-start'),
    )
  )
    errors.push('Expected dialog action is missing');
  for (const position of [0, body.scrollHeight]) {
    body.scrollTop = position;
    for (const button of buttons) {
      const box = button.getBoundingClientRect();
      const bounds = modal.getBoundingClientRect();
      const hit = document.elementFromPoint(
        box.x + box.width / 2,
        box.y + box.height / 2,
      );
      if (
        box.top < Math.max(0, bounds.top) - 1 ||
        box.bottom > Math.min(innerHeight, bounds.bottom) + 1 ||
        box.left < Math.max(0, bounds.left) - 1 ||
        box.right > Math.min(innerWidth, bounds.right) + 1 ||
        !button.contains(hit)
      )
        errors.push(
          button.id + ' is clipped or covered at scrollTop ' + body.scrollTop,
        );
    }
  }
  body.scrollTop = 0;
  return errors;
}

async function checkMobileLayout(review) {
  try {
    for (const [width, height] of [
      [320, 568],
      [360, 740],
      [448, 850],
      [740, 360],
    ]) {
      await page.send('Emulation.setDeviceMetricsOverride', {
        width,
        height,
        mobile: true,
        deviceScaleFactor: 2,
      });
      const errors = await evaluate(
        '(' + inspectDialogLayout + ')(' + review + ')',
      );
      assert.deepEqual(
        errors,
        [],
        (review ? 'Result' : 'Welcome') +
          ' at ' +
          width +
          ' × ' +
          height +
          ': ' +
          errors.join('; '),
      );
    }
  } finally {
    await page.send('Emulation.clearDeviceMetricsOverride');
  }
}

async function run() {
  port = await until(async () =>
    Number(
      (await readFile(join(profile, 'DevToolsActivePort'), 'utf8')).split(
        '\n',
      )[0],
    ),
  );
  const version = await (
    await fetch('http://127.0.0.1:' + port + '/json/version')
  ).json();
  remote = connect(version.webSocketDebuggerUrl);
  const first = await remote.send('Target.createTarget', { url: site });
  await tab(first.targetId);
  await ready();
  await until(dialog);
  await checkMobileLayout(false);
  if (layoutReport) {
    const saved = JSON.parse(await readFile(layoutReport, 'utf8'));
    const state = saved.result ?? saved;
    assert.ok(
      state.phaseResults?.combined,
      'A saved report with a joint measurement is required',
    );
    await evaluate(
      "localStorage.setItem('olala.memory-calibration.v1'," +
        JSON.stringify(JSON.stringify(state)) +
        ')',
    );
    await page.send('Page.reload');
    await until(() => visible('memory-manage'));
    await checkMobileLayout(true);
    console.log(
      'Mobile welcome and saved-result layout validated at four viewport sizes.',
    );
    return;
  }
  await click('memory-skip');
  await until(async () => !(await dialog()));
  await page.send('Page.reload');
  await delay(250);
  await ready();
  assert.equal(await dialog(), false);
  await click('memory-open');
  await until(() => visible('memory-start'));
  // Observe persisted progress without introducing delays between benchmark steps.
  await evaluate(`(() => {
    window.seenPhases = [];
    window.prematureBudget = false;
    const write = Storage.prototype.setItem;
    Storage.prototype.setItem = function(key,value) {
      write.call(this,key,value);
      if (key !== 'olala.memory-calibration.v1') return;
      const state = JSON.parse(value);
      if (state.status !== 'running' || !state.pending) return;
      if (state.phase !== window.seenPhases.at(-1)) window.seenPhases.push(state.phase);
      if (state.phase !== 'combined' && state.recommendation) window.prematureBudget = true;
    };
  })()`);
  await click('memory-start');
  const completed = await until(async () => {
    const m = await record();
    return m?.status === 'complete' && m;
  }, 240000);
  await until(() => visible('memory-manage'));
  await checkMobileLayout(true);
  const summary = {
    browser: version.Browser,
    brave: await evaluate('!!navigator.brave'),
    vulkan,
    reason: completed.reason,
    lastGood: completed.lastGood,
    phaseResults: completed.phaseResults,
    phaseStops: completed.phaseStops,
    modelTarget: completed.modelTarget,
    targetReached: completed.targetReached,
    recommendation: completed.recommendation,
    steps: completed.step,
  };
  console.log(JSON.stringify(summary));
  assert.equal(await evaluate('window.prematureBudget'), false);
  assert.ok(await visible('memory-phases'));
  const displayed = await evaluate(
    "['ram','gpu','combined'].map(k=>document.getElementById('memory-phase-'+k).textContent)",
  );
  const { ram, gpu, combined } = completed.phaseResults;
  assert.ok(ram.ramMiB > 0);
  assert.equal(ram.gpuMiB, 0);
  if (gpu) {
    assert.ok(gpu.gpuMiB > 0);
    assert.equal(gpu.ramMiB, 0);
  }
  if (combined?.gpuMiB) {
    assert.ok(displayed.every((value) => /\d/.test(value)));
    assert.deepEqual(await evaluate('window.seenPhases'), [
      'ram',
      'gpu',
      'combined',
    ]);
    assert.ok(combined.ramMiB <= ram.ramMiB && combined.gpuMiB <= gpu.gpuMiB);
    assert.deepEqual(completed.lastGood, combined);
  } else assert.equal(completed.recommendation, null);
  if (completed.recommendation) {
    await click('memory-apply');
    await until(async () => !(await dialog()));
    const selected = await budgets();
    assert.equal(+selected[0], completed.recommendation.gpuMiB);
    assert.equal(+selected[1], completed.recommendation.ramMiB);
    assert.equal(selected[2], completed.recommendation.fixedWeights);
    assert.equal(selected[3], completed.recommendation.cacheMode ?? 'tiered');
    assert.ok(+selected[4] <= completed.recommendation.prefixMiB);
    await page.send('Page.reload');
    await delay(250);
    await ready();
    assert.equal(await dialog(), false);
    assert.deepEqual(await budgets(), selected);
    await click('memory-open');
    await until(() => visible('memory-reset'));
  } else if (vulkan && !gpu)
    throw Error('No hardware GPU level validated: ' + completed.reason);
  if (
    !completed.recommendation &&
    !(await visible('memory-start')) &&
    completed.reason === 'busy'
  )
    throw Error('Unexpected concurrent run');
  await click('memory-reset');
  await until(() => visible('memory-start'));
  // Stop the renderer immediately after a real checkpoint is durably written.
  // The debugger is enabled only here, outside the timed calibration.
  const crashPhase =
    vulkan && combined?.gpuMiB ? (summary.brave ? 'gpu' : 'combined') : 'ram';
  await setManualTarget(128, 64);
  await page.send('Debugger.enable');
  await evaluate(`(() => {
    const write = Storage.prototype.setItem;
    Storage.prototype.setItem = function(key, value) {
      write.call(this, key, value);
      if (key === 'olala.memory-calibration.v1') {
        const saved = JSON.parse(value);
        if (saved.status === 'running' && saved.phase === ${JSON.stringify(crashPhase)}
            && saved.phaseResults?.[saved.phase] && saved.pending) debugger;
      }
    };
  })()`);
  const paused = page.nextEvent('Debugger.paused');
  void click('memory-start').catch(() => {});
  await paused;
  await page.send('Inspector.enable');
  const crashed = page.nextEvent('Inspector.targetCrashed');
  void page.send('Page.crash').catch(() => {});
  // Page.crash executes on the renderer. Let it process the queued crash:
  // detaching from a still-paused target can leave its calibration lock held.
  void page.send('Debugger.resume').catch(() => {});
  await crashed;
  page.close();
  const fresh = await remote.send('Target.createTarget', { url: site });
  await tab(fresh.targetId);
  await ready();
  await until(dialog);
  const recovered = await evaluate(
    "import('./memory-calibration.js').then(m=>m.getCalibrationReview())",
  );
  assert.equal(recovered.status, 'interrupted');
  assert.ok(recovered.pending);
  assert.equal(recovered.phase, crashPhase);
  assert.ok(recovered.phaseResults.ram.ramMiB > 0);
  assert.ok(recovered.phaseResults[crashPhase]);
  if (crashPhase !== 'combined') {
    assert.equal(recovered.phaseResults.combined, null);
    assert.equal(recovered.recommendation, null);
  }
  const previous = await record();
  await delay(300);
  assert.deepEqual(await record(), previous);
  await click('memory-skip');
  await until(async () => !(await dialog()));
  console.log(
    JSON.stringify({
      phase: recovered.phase,
      recovered: recovered.phaseResults[crashPhase],
      unconfirmed: recovered.pending,
      automaticRetry: false,
    }),
  );
  await click('memory-open');
  await until(() => visible('memory-reset'));
  await click('memory-reset');
  await until(() => visible('memory-start'));
  await setManualTarget(96, 0);
  await click('memory-start');
  const onlyRam = await until(async () => {
    const m = await record();
    return m?.status === 'complete' && m;
  });
  assert.equal(onlyRam.reason, 'ceiling');
  assert.equal(onlyRam.phaseResults.ram.ramMiB, 96);
  assert.equal(onlyRam.phaseResults.ram.gpuMiB, 0);
  assert.equal(onlyRam.phaseResults.gpu, null);
  assert.equal(onlyRam.phaseResults.combined, null);
  assert.equal(onlyRam.recommendation, null);
  console.log('RAM-only ceiling validated');
}

try {
  await run();
} finally {
  page?.close();
  remote?.close();
  if (browser.exitCode === null && !browser.signalCode) browser.kill('SIGTERM');
  await ended;
  await rm(profile, {
    recursive: true,
    force: true,
    maxRetries: 5,
    retryDelay: 200,
  });
}
