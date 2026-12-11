// Node 22+. Use an isolated Chromium profile and a debugging pipe. The test
// exercises the same form as the demo. Optional second argument dumps logits
// for the independent NumPy comparison. --precision-switch checks that a
// change in expert precision invalidates the previous conversation snapshots.
// --hf-pinned downloads the full Q4 checkpoint into its own temporary profile,
// then checks offline GPU generation and deletion. Set TMPDIR to control where
// this profile is created. Use xvfb-run -a for an isolated X11 display.
import { spawn } from 'node:child_process';
import { mkdtemp, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { setTimeout as delay } from 'node:timers/promises';
import assert from 'node:assert/strict';
const url = process.argv[2] ?? 'http://127.0.0.1:8793/';
const pinned = process.argv[3] === '--hf-pinned';
const direct = pinned || process.argv[3] === '--hf-direct';
const pinnedTotal = 4868688892 + 11421883;
let pageOrigin = new URL(url).origin;
let remoteAttempts = 0;
const cdn = new Set(),
  localWeights = new Set();
const weightRequestIds = new Set(),
  weightLocations = new Set();
function weightURL(endpoint) {
  const path = endpoint.pathname;
  return (
    /\/(?:[^/]+\.safetensors|tokenizer\.json)$/.test(path) ||
    /\/q8-g64-v1\/[^/]+\.pack$/.test(path) ||
    weightLocations.has(endpoint.origin + path)
  );
}
function relayURL(endpoint) {
  return (
    endpoint.origin === pageOrigin &&
    /\/(?:hub|model)\//.test(endpoint.pathname)
  );
}
let partialReads = 0,
  received = 0;
const profile = await mkdtemp(join(tmpdir(), 'olala-smoke-'));
const browser = spawn(
  process.env.CHROMIUM ?? 'chromium',
  [
    '--user-data-dir=' + profile,
    '--ozone-platform=x11',
    '--enable-features=Vulkan',
    '--use-angle=vulkan',
    '--no-first-run',
    '--no-default-browser-check',
    '--remote-debugging-pipe',
    'about:blank',
  ],
  { stdio: ['ignore', 'ignore', 'ignore', 'pipe', 'pipe'] },
);
let serial = 0,
  sessionId,
  inbox = '';
const pending = new Map();
function send(method, params = {}, session) {
  return new Promise((resolve, reject) => {
    if (browser.exitCode !== null || browser.signalCode !== null)
      return reject(Error('Chromium fermé'));
    const id = ++serial;
    pending.set(id, { resolve, reject });
    browser.stdio[3].write(
      JSON.stringify({ id, method, params, sessionId: session }) + '\0',
      (error) => {
        if (error) {
          pending.delete(id);
          reject(error);
        }
      },
    );
  });
}
browser.stdio[4].setEncoding('utf8').on('data', (part) => {
  inbox += part;
  let end;
  while ((end = inbox.indexOf('\0')) >= 0) {
    const msg = JSON.parse(inbox.slice(0, end));
    inbox = inbox.slice(end + 1);
    if (msg.method === 'Fetch.requestPaused') {
      // Installed only after pinning. S3 can serve scripts, documents, JSON
      // configuration and model ranges from the very same public origin.
      const { requestId, request, resourceType } = msg.params;
      const endpoint = new URL(request.url);
      const blocked =
        weightURL(endpoint) ||
        relayURL(endpoint) ||
        (['Fetch', 'XHR'].includes(resourceType) &&
          /^https?:$/.test(endpoint.protocol) &&
          endpoint.origin !== pageOrigin);
      if (blocked) remoteAttempts++;
      const method = blocked ? 'Fetch.failRequest' : 'Fetch.continueRequest';
      const params = blocked
        ? { requestId, errorReason: 'BlockedByClient' }
        : { requestId };
      send(method, params, msg.sessionId).catch((error) => {
        if (browser.exitCode === null && browser.signalCode === null)
          console.error(error.message);
      });
    }
    if (direct && msg.method === 'Network.requestWillBeSent') {
      const endpoint = new URL(msg.params.request.url);
      const id = msg.params.requestId;
      if (weightURL(endpoint) || weightRequestIds.has(id)) {
        weightRequestIds.add(id);
        // Recognize subsequent range reads issued straight to a signed CDN
        // target learned via HEAD. The signed query is never retained or logged.
        weightLocations.add(endpoint.origin + endpoint.pathname);
      }
      if (relayURL(endpoint)) localWeights.add(endpoint.pathname);
    }
    if (direct && msg.method === 'Network.responseReceived') {
      const res = msg.params.response,
        endpoint = new URL(res.url);
      if (
        res.status === 206 &&
        (weightURL(endpoint) || weightRequestIds.has(msg.params.requestId))
      ) {
        cdn.add(endpoint.hostname);
        partialReads++;
        received += Number(
          Object.entries(res.headers).find(
            ([k]) => k.toLowerCase() === 'content-length',
          )?.[1] || 0,
        );
      }
    }
    if (
      msg.method === 'Network.loadingFinished' ||
      msg.method === 'Network.loadingFailed'
    )
      weightRequestIds.delete(msg.params.requestId);
    const p = pending.get(msg.id);
    if (!p) continue;
    pending.delete(msg.id);
    if (msg.error) p.reject(Error(msg.error.message));
    else p.resolve(msg.result);
  }
});
const exited = new Promise((resolve) =>
  browser.once('exit', () => {
    for (const p of pending.values()) p.reject(Error('Chromium fermé'));
    resolve();
  }),
);
const timeout = setTimeout(
  () => browser.kill('SIGTERM'),
  direct ? 1800000 : 300000,
);
async function evaluate(expression) {
  const res = await send(
    'Runtime.evaluate',
    { expression, awaitPromise: true, returnByValue: true },
    sessionId,
  );
  if (res.exceptionDetails)
    throw Error(
      res.exceptionDetails.exception?.description ?? res.exceptionDetails.text,
    );
  return res.result.value;
}
async function waitFor(expression) {
  for (let n = 0; n < (direct ? 5900 : 600); n++) {
    if (await evaluate(expression)) return;
    if (direct && n && n % 150 === 0)
      console.error(
        await evaluate("document.querySelector('#status')?.textContent"),
        Math.round(received / 1048576),
        'Mio',
      );
    await delay(300);
  }
  throw Error('Délai dépassé · ' + expression);
}
async function submit(prompt) {
  await evaluate(
    `document.querySelector('#input').value=${JSON.stringify(prompt)};document.querySelector('#form').requestSubmit()`,
  );
  await waitFor("document.querySelector('#stop').hidden");
  const run = await evaluate('window.lastChatRun');
  assert.equal(
    run?.question,
    prompt,
    await evaluate("document.querySelector('#status').textContent"),
  );
  return run;
}
async function pinnedSmoke(expectedSource) {
  await evaluate(
    `if (matchMedia('(max-width: 55rem)').matches) location.hash = 'model-settings'`,
  );
  await waitFor(
    `!document.querySelector('#preload').disabled || document.querySelector('#pin-percent').textContent === '100 %'`,
  );
  const conditions = await evaluate(
    `['hot','warm'].map(id=>{const el=document.getElementById(id); return {value:el.value, visible:el.getClientRects().length>0}})`,
  );
  assert.ok(conditions.every((c) => c.visible && Number(c.value) > 0));
  const status = async () =>
    evaluate(
      `({p:document.querySelector('#pin-bar').value,total:document.querySelector('#pin-bar').max, message:document.querySelector('#storage-message').textContent, button:document.querySelector('#preload').textContent})`,
    );
  const before = await status();
  console.error('État initial', before.p, 'octets');
  if (before.p < pinnedTotal) {
    await evaluate(`document.querySelector('#preload').click()`);
    if (!before.p) {
      await waitFor(
        `document.querySelector('#pin-bar').value>0 || !!document.querySelector('#storage-message.error')`,
      );
      await evaluate(`document.querySelector('#preload').click()`);
      await waitFor(
        `document.querySelector('#storage-message').textContent.includes('pause') || !!document.querySelector('#storage-message.error')`,
      );
      const paused = await status();
      assert.ok(
        paused.p > 0 &&
          paused.p < pinnedTotal &&
          paused.button.includes('Reprendre'),
        JSON.stringify(paused),
      );
      await evaluate(`document.querySelector('#preload').click()`);
      console.error(
        'Pause et reprise',
        paused.p,
        'octets · budgets',
        conditions.map((c) => c.value),
      );
    }
    for (let n = 0; ; n++) {
      const progress = await status();
      if (progress.message.includes('terminé') && progress.p === pinnedTotal)
        break;
      if (n % 30 === 0)
        console.error(
          'Préchargement',
          Math.round(progress.p / 1048576),
          '/',
          Math.round(pinnedTotal / 1048576),
          'Mio',
          progress.message,
        );
      assert.ok(
        !(await evaluate(`!!document.querySelector('#storage-message.error')`)),
        progress.message,
      );
      if (
        progress.message.includes('pause') &&
        progress.button.includes('Reprendre')
      )
        throw Error(
          'Pause inattendue · ' +
            (await evaluate("document.querySelector('#status').textContent")),
        );
      await delay(1000);
    }
  }
  assert.equal((await status()).p, pinnedTotal);
  assert.ok(partialReads > 0);
  await send('Fetch.enable', { patterns: [{ urlPattern: '*' }] }, sessionId);
  await evaluate('window.olalaSmokeBeforeReload=true');
  await send('Page.reload', { ignoreCache: true }, sessionId);
  await waitFor(
    `!window.olalaSmokeBeforeReload && !!document.querySelector('#form')?.onsubmit && document.querySelector('#preload')?.textContent.includes('Modèle préchargé')`,
  );
  await evaluate(
    `document.querySelector('#cache-mode').value='resident'; document.querySelector('#precision').value='q4'; document.querySelector('#limit').value='16'`,
  );
  const run = await submit('Combien font 2 + 2 ? Réponds avec un chiffre.');
  assert.equal(run.answer.trim(), '4');
  assert.equal(run.source, expectedSource);
  assert.equal(run.cacheMode, 'resident');
  assert.equal(run.contextLimit, 32768);
  await waitFor(
    `document.querySelector('#load-percent').textContent==='100 %'`,
  );
  const d = await evaluate(
    `({received:document.querySelector('#received-size').textContent, disk:document.querySelector('#disk-read-size').textContent, load:document.querySelector('#load-detail').textContent})`,
  );
  assert.equal(d.received, '0 o');
  assert.notEqual(d.disk, '0 o');
  assert.equal(remoteAttempts, 0);
  assert.deepEqual([...localWeights], []);
  await waitFor(`!document.querySelector('#delete-weights').disabled`);
  await evaluate(
    `document.querySelector('#delete-weights').click();document.querySelector('#confirm-delete').click()`,
  );
  await waitFor(
    `document.querySelector('#storage-message').textContent.includes('supprimés') && document.querySelector('#stored-size').textContent==='0 o'`,
  );
  await evaluate('window.olalaSmokeBeforeReload=true');
  await send('Page.reload', { ignoreCache: true }, sessionId);
  await waitFor(
    `!window.olalaSmokeBeforeReload && !!document.querySelector('#form')?.onsubmit && !document.querySelector('#preload').disabled && document.querySelector('#stored-size').textContent==='0 o'`,
  );
  assert.equal(remoteAttempts, 0);
  console.log(
    JSON.stringify({
      run,
      stored: pinnedTotal,
      offline: d,
      remoteAttempts,
      afterDelete: 0,
      budgets: conditions,
      partialReads,
      hosts: [...cdn],
    }),
  );
}

try {
  const target = await send('Target.createTarget', { url: 'about:blank' });
  ({ sessionId } = await send('Target.attachToTarget', {
    targetId: target.targetId,
    flatten: true,
  }));
  if (direct) await send('Network.enable', {}, sessionId);
  await send('Page.navigate', { url }, sessionId);
  await waitFor(
    `document.readyState==='complete' && !!document.querySelector('#form')?.onsubmit`,
  );
  if (await evaluate(`!!document.querySelector('#memory-onboarding')`)) {
    await waitFor(`document.querySelector('#memory-onboarding').open`);
    await evaluate(`document.getElementById('memory-skip').click()`);
    await waitFor(`!document.querySelector('#memory-onboarding').open`);
  }
  pageOrigin = await evaluate('location.origin');
  const expectedSource = direct
    ? (await evaluate(
        "import('./model-origin.js').then(m => m.MODEL_SOURCE_LABEL)",
      )) + ' direct'
    : null;
  if (pinned) {
    await pinnedSmoke(expectedSource);
  } else if (direct) {
    await evaluate(
      "document.querySelector('#cache-mode').value='resident'; document.querySelector('#limit').value='16'",
    );
    const run = await submit('Combien font 2 + 2 ? Réponds avec un chiffre.');
    assert.equal(run.answer.trim(), '4');
    assert.equal(run.source, expectedSource);
    assert.equal(run.cacheMode, 'resident');
    assert.equal(run.contextLimit, 32768);
    assert.ok(partialReads > 0);
    assert.deepEqual([...localWeights], []);
    console.log(
      JSON.stringify({
        run,
        partialReads,
        received,
        hosts: [...cdn],
        localWeights: [...localWeights],
      }),
    );
  } else if (process.argv[3] === '--precision-switch') {
    const prompt = 'Combien font 2 + 2 ? Réponds avec un chiffre.';
    await evaluate(`document.querySelector('#cache-mode').value='tiered';
      document.querySelector('#hot').value='384'; document.querySelector('#warm').value='768';`);
    for (const [i, precision] of ['q4', 'mixed', 'mixed'].entries()) {
      if (i) await evaluate("document.querySelector('#reset').click()");
      await evaluate(
        `document.querySelector('#precision').value=${JSON.stringify(precision)}`,
      );
      const run = await submit(prompt);
      assert.equal(run.answer.trim(), '4');
      assert.equal(run.precision, precision);
      assert.equal(run.cacheMode, 'tiered');
      assert.equal(run.reusedTokens, i === 2 ? run.promptTokens : 0);
      assert.equal(run.prefixSource, i === 2 ? 'snapshot' : 'none');
      if (i === 1) assert.ok(run.stats.q8 > 0);
      console.log(JSON.stringify(run));
    }
  } else if (process.argv[3]) {
    const mode = process.argv[4] ?? 'auto';
    const ids = (process.argv[5] ?? '151643,151644').split(',').map(Number);
    assert.ok(
      ids.length >= 2 &&
        ids.length <= 24 &&
        ids.every((n) => Number.isInteger(n) && n >= 0 && n < 151936),
    );
    assert.ok(['auto', 'tiered', 'resident'].includes(mode));
    const data = await evaluate(`(async()=>{
      const {ChatEngine,emptyStats}=await import('./chat-engine.js');
      const e=await ChatEngine.open(()=>{}), signal=new AbortController().signal;
      const ids=${JSON.stringify(ids)},mode=${JSON.stringify(mode)};
      try{
        const chosen=await e.prepareExperts(mode,signal,()=>{});
        if(mode!=='auto' && chosen!==mode)throw Error(e.residentFallback);
        const prefix=ids.slice(0,-1),tail=ids.slice(-1);
        await e.forward(prefix,false,emptyStats(),signal);
        await e.prefixCache.remember(null,prefix.length);
        const read=()=>e.finishRead(e.d.createCommandEncoder(),e.s.lm,151936);
        await e.forward(tail,true,emptyStats(),signal);
        const logits=await read();
        e.reset();const hit=await e.prefixCache.restore(ids,signal);
        if(hit.tokens!==prefix.length || hit.source!=='snapshot')throw Error('Préfixe absent');
        await e.forward(tail,true,emptyStats(),signal);
        const restored=await read();
        if(!restored.every((v,i)=>v===logits[i]))throw Error('Logits divergents après restauration du préfixe');
        return {mode:chosen,context:e.contextLimit,reused:hit.tokens,base64:btoa(Array.from(new Uint8Array(logits.buffer),n=>String.fromCharCode(n)).join(''))};
      }finally{e.d.destroy();}
    })()`);
    await writeFile(process.argv[3], Buffer.from(data.base64, 'base64'));
    console.log(
      JSON.stringify({
        mode: data.mode,
        context: data.context,
        reused: data.reused,
        restoredLogitsIdentical: true,
      }),
    );
  } else {
    for (const [prompt, expected] of [
      ['Quelle est la capitale de la France ? Réponds en un mot.', /paris/i],
      [
        'Dans quel pays se trouve cette ville ? Réponds par une phrase courte.',
        /france/i,
      ],
    ]) {
      const run = await submit(prompt);
      assert.match(run.answer, expected);
      console.log(JSON.stringify(run));
    }
  }
} finally {
  clearTimeout(timeout);
  browser.kill('SIGTERM');
  await exited;
  await rm(profile, { recursive: true, force: true, maxRetries: 3 });
}
