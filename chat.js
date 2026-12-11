import { ChatEngine, CONTEXT, BATCH, emptyStats } from './chat-engine.js';
import { special } from './tokenizer.js';
import { TokenizerClient } from './tokenizer-client.js';
import { DirectModel } from './hf-model.js';
import { MODEL_SOURCE_LABEL } from './model-origin.js';
import { setWeightSource, weightRequestsActive } from './hf-range.js';
import { modelPanel } from './model-panel.js';
import { defaultMemoryBudgets, mobileMemoryMode } from './memory-budget.js';
import { monitorMemory } from './memory-gauges.js';
import { memoryOnboarding } from './memory-onboarding.js';
import { modelMemoryTarget } from './model-memory.js';

const el = (id) => document.getElementById(id);
const numberFormats = [0, 1, 2].map(
  (maximumFractionDigits) =>
    new Intl.NumberFormat('fr-FR', { maximumFractionDigits }),
);
const fmt = (n, decimals = 1) => numberFormats[decimals].format(n);
const mib = (bytes) => fmt(bytes / 1048576);
const settingIds = [
  'weight-source',
  'fixed-weights',
  'kv-format',
  'cache-mode',
  'hot',
  'warm',
  'prefix-budget',
  'precision',
  'limit',
];
const settingsKey = 'olala.chat.settings.v3';
const labels = {
  load: 'Chargement du modèle',
  migrate: 'Optimisation du stockage local',
  download: 'Téléchargement du modèle',
  read: 'Lecture du prompt',
  decode: 'Décodage',
};
let engine, loadingEngine, tokenizer, controller, panel, onboarding;
const origin = new DirectModel(
  (done, total) => {
    if (controller && !controller.signal.aborted)
      step(
        weightRequestsActive() ? 'download' : 'load',
        'Table des tokens · ' + mib(done) + ' / ' + mib(total) + ' Mio',
      );
  },
  () => panel?.update(),
  (done, total) => {
    if (total && done < total && controller && !controller.signal.aborted)
      step('migrate', mib(done) + ' / ' + mib(total) + ' Mio');
  },
);
const readModel = origin.get.bind(origin);
let history = [];

function status(message, phase, error = false) {
  const node = el('status');
  node.textContent = message;
  if (phase) node.dataset.phase = phase;
  else delete node.dataset.phase;
  node.classList.toggle('error', error);
}

function step(phase, detail) {
  status(labels[phase] + (detail ? ' · ' + detail : ''), phase);
}

function renderContext(used = engine?.position ?? 0) {
  el('context').textContent =
    fmt(used, 0) + ' / ' + fmt(engine?.contextLimit ?? CONTEXT, 0);
}

function clearStats() {
  for (const key of ['gpu', 'ram', 'net']) el(key).textContent = '0';
  el('wire').textContent = '0 Mio depuis le réseau';
  el('origin-counts').hidden = true;
  for (const id of ['rate', 'ttft', 'init-time', 'prefix'])
    el(id).textContent = '—';
}

function refresh(s) {
  for (const key of ['gpu', 'ram', 'net']) el(key).textContent = fmt(s[key], 0);
  el('wire').textContent = mib(s.hubBytes ?? 0) + ' Mio depuis le réseau';
  el('prefix-size').textContent = mib(engine.prefixCache.bytes) + ' Mio';
  el('gpu-size').textContent =
    mib(engine.residentBytes + engine.cache.gpu.bytes) + ' Mio résidents';
  el('ram-size').textContent = mib(engine.cache.ram.bytes) + ' Mio résidents';
  {
    const node = el('origin-counts');
    node.hidden = engine.resident;
    node.textContent =
      'Plages de poids · cache disque ' +
      fmt(s.originHits, 0) +
      ' · réseau ' +
      fmt(s.originMisses, 0);
  }
  renderContext();
}

function showMode() {
  const mode = engine.resident
    ? 'Tous les experts sur le GPU'
    : 'Cache GPU → RAM → disque → réseau';
  const bits = engine.mixed ? 'Q4/Q8' : 'Q4';
  el('cache-state').textContent =
    mode +
    ' · ' +
    bits +
    (engine.pagedWeights ? ' · poids fixes lus couche par couche' : '') +
    (engine.residentFallback ? ' · ' + engine.residentFallback : '');
  el('counts-note').textContent = engine.resident
    ? 'Activations d’experts sur le GPU pendant ce tour.'
    : 'Experts distincts consultés par lot et par couche pendant ce tour.';
}

function bubble(role, text = '') {
  const p = document.createElement('div');
  p.className = 'msg ' + role;
  p.textContent = text;
  el('stream').append(p);
  el('stream').scrollTop = el('stream').scrollHeight;
  return p;
}

async function prepare(signal) {
  const progress = (detail) => {
    if (!signal.aborted)
      step(weightRequestsActive() ? 'download' : 'load', detail);
  };
  if (!engine || engine.failure) {
    panel.stage('base');
    progress('Initialisation du GPU');
    engine?.d.destroy();
    engine = null;
    try {
      engine = await ChatEngine.open(
        progress,
        +el('hot').value,
        +el('warm').value,
        signal,
        (opening) => {
          loadingEngine = opening;
        },
        readModel,
        origin.pagedWeights,
        el('kv-format').value,
      );
    } finally {
      loadingEngine = null;
      renderMemory();
    }
    el('adapter').textContent =
      [engine.info.vendor, engine.info.architecture]
        .filter(Boolean)
        .join(' · ') || 'WebGPU';
    renderContext();
  }
  signal.throwIfAborted();
  if (!tokenizer || tokenizer.closed) {
    progress('Vocabulaire');
    const bytes = await readModel('tokenizer', false, signal);
    tokenizer = new TokenizerClient();
    try {
      await tokenizer.request('init', bytes, signal);
    } catch (error) {
      tokenizer.close(error);
      throw error;
    }
  }
  engine.prefixCache.setBudgetMiB(+el('prefix-budget').value);
  engine.configure(
    +el('hot').value,
    +el('warm').value,
    el('precision').value === 'mixed',
  );
  await engine.prepareExperts(el('cache-mode').value, signal, (detail) => {
    panel.stage('banks');
    progress(detail);
  });
  panel.stage(engine.resident ? 'resident' : 'tiered');
  renderMemory();
  showMode();
}

function setBusy(busy) {
  panel.busy(busy);
  onboarding?.setBusy(busy);
  el('send').hidden = busy;
  el('stop').hidden = !busy;
  el('input').disabled = busy;
  el('reset').disabled = busy || !history.length;
  el('sample').disabled = busy;
  for (const id of settingIds) el(id).disabled = busy;
}

function setCacheBudget(id, sizeMiB) {
  const select = el(id);
  if (
    !Number.isInteger(sizeMiB) ||
    sizeMiB < 0 ||
    !Number.isSafeInteger(sizeMiB * 1048576)
  )
    return;
  const value = String(sizeMiB);
  if (![...select.options].some((option) => option.value === value)) {
    select.querySelector('option[data-calibrated]')?.remove();
    const option = new Option(
      sizeMiB ? fmt(sizeMiB, 0) + ' Mio' : 'Désactivé',
      value,
    );
    option.dataset.calibrated = '';
    select.add(
      option,
      [...select.options].find((entry) => +entry.value > sizeMiB) ?? null,
    );
  }
  select.value = value;
}

function loadSettings() {
  try {
    const saved = JSON.parse(localStorage.getItem(settingsKey));
    for (const id of settingIds) {
      if ((id === 'hot' || id === 'warm') && /^\d+$/.test(saved?.[id]))
        setCacheBudget(id, Number(saved[id]));
      else if (
        [...el(id).options].some((option) => option.value === saved?.[id])
      )
        el(id).value = saved[id];
    }
  } catch {
    /* Storage can be unavailable in private browsing. */
  }
}

function saveSettings() {
  try {
    localStorage.setItem(
      settingsKey,
      JSON.stringify(
        Object.fromEntries(settingIds.map((id) => [id, el(id).value])),
      ),
    );
  } catch {
    /* The settings still apply to this tab. */
  }
}

function usePagedWeights() {
  const mode = el('fixed-weights').value;
  return mode === 'paged' || (mode === 'auto' && mobileMemoryMode());
}

const defaults = defaultMemoryBudgets();
el('hot').value = String(defaults.gpuMiB);
el('warm').value = String(defaults.ramMiB);
if (mobileMemoryMode()) el('prefix-budget').value = '64';
loadSettings();
origin.setPagedWeights(usePagedWeights());
setWeightSource(el('weight-source').value);
el('source').textContent = MODEL_SOURCE_LABEL + ' · inférence WebGPU';
panel = modelPanel(origin);
const renderMemory = monitorMemory(
  () => loadingEngine ?? engine,
  () => +el('hot').value,
  () => +el('warm').value,
  () => origin.embeddingBytes,
  origin,
);

function releaseEngine() {
  engine?.d.destroy();
  engine = null;
  window.lastChatRun = null;
  clearStats();
  el('adapter').textContent = '—';
  el('prefix-size').textContent = '0 Mio';
  for (const metric of ['cache-state', 'gpu-size', 'ram-size'])
    el(metric).textContent = '';
  panel.stage('idle');
  renderContext();
  renderMemory();
}

onboarding = memoryOnboarding({
  getModelTarget() {
    return modelMemoryTarget({
      context: CONTEXT,
      kvFormat: el('kv-format').value,
      mixed: el('precision').value === 'mixed',
      prefixMiB: +el('prefix-budget').value,
    });
  },
  canStart() {
    if (controller || loadingEngine) return 'Attendez la fin de la réponse.';
    if (panel.storageBusy)
      return 'Terminez ou mettez en pause le préchargement avant de calibrer.';
    return true;
  },
  onBeforeStart() {
    if (!engine && !tokenizer && !origin.ready) return;
    tokenizer?.close();
    tokenizer = null;
    origin.releasePreparedWeights(false);
    releaseEngine();
    status('Mémoire du chat libérée pour la calibration.');
  },
  onApply({ ramMiB, gpuMiB, fixedWeights, cacheMode, prefixMiB }) {
    setCacheBudget('hot', gpuMiB);
    setCacheBudget('warm', ramMiB);
    el('fixed-weights').value =
      fixedWeights === 'resident' ? 'resident' : 'paged';
    el('cache-mode').value = cacheMode === 'resident' ? 'resident' : 'tiered';
    if (Number.isFinite(prefixMiB))
      el('prefix-budget').value = String(
        Math.min(+el('prefix-budget').value, prefixMiB),
      );
    origin.setPagedWeights(usePagedWeights());
    if (engine) releaseEngine();
    saveSettings();
    renderMemory();
    status('Budgets mémoire appliqués.');
  },
});
for (const id of settingIds)
  el(id).onchange = () => {
    saveSettings();
    const weightsChanged =
      id === 'fixed-weights' && origin.setPagedWeights(usePagedWeights());
    const kvChanged =
      id === 'kv-format' && engine && engine.kvFormat !== el(id).value;
    if (weightsChanged || kvChanged) {
      // Settings are editable between turns. The next engine replays history
      // with its new weight layout; the transcript and tokenizer stay usable.
      releaseEngine();
      const change = kvChanged
        ? 'Format du cache KV modifié.'
        : 'Mode des poids fixes modifié.';
      status(
        change +
          (history.length
            ? ' La conversation sera relue au prochain message.'
            : ''),
      );
    }
    if (id === 'weight-source') {
      setWeightSource(el(id).value);
      panel.update();
    }
    if ((id === 'hot' || id === 'warm') && engine && !engine.failure) {
      const hot = +el('hot').value;
      engine.configure(hot, +el('warm').value, engine.mixed);
      if (
        el('cache-mode').value === 'auto' &&
        engine.resident &&
        engine.residentBytes > hot * 1048576
      ) {
        engine.dropResident();
        panel.stage('tiered');
        showMode();
      }
    }
    renderMemory();
  };
renderContext();
el('sample').onclick = () => {
  el('input').value = el('sample').textContent.trim();
  el('input').focus();
};
el('input').onkeydown = (e) => {
  if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) {
    e.preventDefault();
    el('form').requestSubmit();
  }
};
el('stop').onclick = () => {
  controller?.abort();
  status('Arrêt en cours…');
};
el('reset').onclick = () => {
  history = [];
  if (engine && !engine.failure) engine.reset();
  el('stream')
    .querySelectorAll('.msg')
    .forEach((n) => n.remove());
  el('intro').hidden = false;
  clearStats();
  renderContext(0);
  setBusy(false);
  status('Nouvelle conversation.');
  el('input').focus();
};

el('form').onsubmit = async (event) => {
  event.preventDefault();
  const text = el('input').value.trim();
  if (!text || controller) return;
  controller = new AbortController();
  const signal = controller.signal;
  const question = { role: 'user', content: text };
  const ids = [],
    decoder = new TextDecoder(),
    stats = emptyStats();
  const requested = performance.now();
  let start,
    first,
    last,
    tokens,
    reused,
    coldTimer,
    metadata,
    forwardStarted = false;
  window.lastChatRun = null;
  let reply = '',
    phase,
    detail;
  const phaseStatus = (name, message) => {
    phase = name;
    detail = message;
    if (!signal.aborted) step(phase, detail);
  };
  const transfer = (layer, count) => {
    clearTimeout(coldTimer);
    if (signal.aborted) return;
    if (count) {
      coldTimer = setTimeout(() => {
        if (!signal.aborted && weightRequestsActive())
          step(
            'download',
            labels[phase] + ' · ' + count + ' experts, couche ' + layer,
          );
      }, 300);
    } else if (el('status').dataset.phase === 'download') step(phase, detail);
  };
  const forward = async (input, logits, onLayer) => {
    forwardStarted = true;
    return engine.forward(input, logits, stats, signal, onLayer, transfer);
  };

  clearStats();
  setBusy(true);
  el('intro').hidden = true;
  const questionNode = bubble('user', text);
  const answerNode = bubble('assistant');
  const answerText = answerNode.appendChild(document.createTextNode(''));
  el('input').value = '';

  const appendAnswer = (chunk) => {
    if (!chunk) return;
    const stream = el('stream');
    const follow =
      stream.scrollHeight - stream.clientHeight - stream.scrollTop < 40;
    answerText.appendData(chunk);
    reply += chunk;
    if (follow) stream.scrollTop = stream.scrollHeight;
  };

  function recordRun(reason) {
    window.lastChatRun = {
      question: text,
      answer: reply,
      tokens: ids.length,
      ...metadata,
      prefixCacheBytes: engine.prefixCache.bytes,
      stats,
      stopReason: reason,
      initializationMs: start - requested,
      ttftMs: first ? first - start : null,
      totalMs: performance.now() - start,
      totalWithPreparationMs: performance.now() - requested,
      decodeTokensPerSecond:
        ids.length > 1 ? (1000 * (ids.length - 1)) / (last - first) : null,
      revision: engine.revision,
      source: engine.source,
      precision: engine.mixed ? 'mixed' : 'q4',
      cacheMode: engine.resident ? 'resident' : 'tiered',
      kvFormat: engine.kvFormat,
      pagedWeights: engine.pagedWeights,
      residentBytes: engine.residentBytes,
    };
  }

  try {
    await panel.beforeChat();
    await prepare(signal);
    signal.throwIfAborted();
    const context = engine.contextLimit;
    start = performance.now();
    el('init-time').textContent = fmt((start - requested) / 1000) + ' s';
    phaseStatus('read', 'Tokenisation');
    tokens = await tokenizer.request('prompt', [...history, question], signal);
    if (tokens.length >= context) {
      throw Error(
        'Le prompt occupe ' +
          fmt(tokens.length, 0) +
          ' tokens pour une fenêtre de ' +
          fmt(context, 0) +
          '. Raccourcissez le message ou ouvrez une nouvelle conversation.',
      );
    }
    const hit = await engine.prefixCache.restore(tokens, signal);
    reused = hit.tokens;
    const prefixLabel = { live: 'conversation', snapshot: 'cache', none: '' }[
      hit.source
    ];
    el('prefix').textContent =
      fmt(reused, 0) + ' tokens' + (prefixLabel ? ' · ' + prefixLabel : '');
    const systemEnd = tokens.indexOf(special.end) + 1;
    const free = context - tokens.length;
    const outputLimit =
      el('limit').value === 'auto' ? Infinity : +el('limit').value;
    metadata = {
      promptTokens: tokens.length,
      reusedTokens: reused,
      prefixSource: hit.source,
      contextLimit: context,
      maxOutputTokens: Number.isFinite(outputLimit) ? outputLimit : null,
    };
    const max = Math.min(free, outputLimit);
    let next = hit.next;
    refresh(stats);
    let lastProgress = 0;
    for (let i = reused; i < tokens.length; ) {
      signal.throwIfAborted();
      const end = engine.prefixCache.batchEnd(
        i,
        tokens.length,
        mobileMemoryMode() || engine.pagedWeights ? 4 : BATCH,
        systemEnd,
      );
      const range =
        fmt(i + 1, 0) + '–' + fmt(end, 0) + ' / ' + fmt(tokens.length, 0);
      phaseStatus('read', range + ' tokens');
      // Progress from each layer is useful on cold HTTP and while a long prompt runs.
      next = await forward(
        tokens.slice(i, end),
        end === tokens.length,
        (layer) => {
          if (
            (layer === 1 || layer % 4 === 0) &&
            performance.now() - lastProgress >= 100
          ) {
            lastProgress = performance.now();
            phaseStatus('read', range + ' tokens · couche ' + layer + ' / 36');
            refresh(stats);
          }
        },
      );
      await engine.prefixCache.remember(next, systemEnd);
      i = end;
      refresh(stats);
    }
    phaseStatus('decode', 'Premier token');
    let reason = 'eos';
    while (ids.length < max) {
      signal.throwIfAborted();
      if ([special.close, special.end, special.bos].includes(next)) break;
      if (next >= 151643)
        throw Error('Le modèle a produit un canal inattendu.');
      const bytes = await tokenizer.request('bytes', next, signal);
      ids.push(next);
      appendAnswer(decoder.decode(bytes, { stream: true }));
      last = performance.now();
      if (!first) {
        first = last;
        el('ttft').textContent = fmt((first - start) / 1000) + ' s';
      } else {
        el('rate').textContent =
          fmt((1000 * (ids.length - 1)) / (last - first), 2) + ' tok/s';
      }
      phaseStatus(
        'decode',
        fmt(ids.length, 0) + (ids.length === 1 ? ' token' : ' tokens'),
      );
      if (ids.length === max) {
        reason = max === free ? 'context' : 'limit';
        break;
      }
      next = await forward([next], true);
      refresh(stats);
    }
    appendAnswer(decoder.decode());
    if (!reply) answerText.data = 'Réponse vide.';
    history.push(question, { role: 'assistant', content: reply, ids });
    renderContext(tokens.length + ids.length);
    status(
      {
        eos: 'Réponse terminée.',
        limit: 'Limite de réponse atteinte.',
        context: 'Fenêtre de contexte pleine.',
      }[reason],
    );
    recordRun(reason);
  } catch (e) {
    // A forward pass may have partially updated a layer when interrupted.
    if (forwardStarted && !engine.failure) engine.reset();
    if (ids.length) {
      appendAnswer(decoder.decode());
      history.push(question, { role: 'assistant', content: reply, ids });
      renderContext(tokens.length + ids.length);
    } else {
      questionNode.remove();
      answerNode.remove();
      el('input').value = text;
      el('intro').hidden = history.length > 0;
      renderContext();
    }
    if (metadata) recordRun(signal.aborted ? 'stopped' : 'error');
    status(
      signal.aborted ? 'Génération arrêtée.' : e.message || String(e),
      null,
      !signal.aborted,
    );
  } finally {
    clearTimeout(coldTimer);
    renderMemory();
    controller = null;
    setBusy(false);
    el('input').focus();
  }
};
status('Prêt à discuter.');
