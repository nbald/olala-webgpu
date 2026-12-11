import {
  CALIBRATION_KEY,
  MAX_CALIBRATION_MIB,
  calibrationOutcome,
  calibrationPlan,
  effectiveCalibrationCeiling,
  getCalibration,
  getCalibrationReview,
  limitsFromPrevious,
  resetCalibration,
  runCalibration,
  skipCalibration,
} from './memory-calibration.js';
import { modelMemoryTarget } from './model-memory.js';

const reviewedKey = 'olala.memory-calibration.reviewed.v1';
const format = new Intl.NumberFormat('fr-FR', { maximumFractionDigits: 1 });
const byId = (id) => document.getElementById(id);

function capacity(mib) {
  if (!Number.isFinite(mib)) return '—';
  return mib >= 1024
    ? format.format(mib / 1024) + ' Gio'
    : format.format(mib) + ' Mio';
}

function pair({ ramMiB, gpuMiB }) {
  return (
    capacity(ramMiB) + ' de RAM et ' + capacity(gpuMiB) + ' de mémoire GPU'
  );
}

const reasons = {
  ceiling: 'Le plafond prévu pour cette mesure a été atteint.',
  'previous-limit':
    'Le test s’est arrêté avant le palier qui avait posé problème.',
  'slow-page': 'La page répondait plus lentement au dernier palier testé.',
  'slow-memory':
    'Les lectures ou écritures mémoire ont ralenti au dernier palier testé.',
  allocation: 'Le navigateur n’a pas validé le dernier palier.',
  'gpu-unavailable': 'Le navigateur n’a pas pu effectuer le test WebGPU.',
  timeout: 'Le dernier palier a pris trop de temps.',
  hidden: 'La page a quitté le premier plan.',
  stopped: 'Vous avez arrêté la mesure.',
  'page-not-ready':
    'L’onglet répondait lentement avant la première allocation. Vous pouvez réessayer quand il est plus réactif.',
  interrupted:
    'La dernière mesure est restée inachevée. Cela peut arriver si le navigateur ferme ou recharge l’onglet pendant le test.',
  storage:
    'Le navigateur ne peut pas enregistrer les paliers sur cet appareil.',
  busy: 'Une mesure est déjà en cours dans un autre onglet.',
  prerequisite:
    'Le test conjoint nécessite un palier validé pour chaque mémoire.',
};

const phases = [
  ['ram', 'RAM seule'],
  ['gpu', 'GPU seul'],
  ['combined', 'RAM et GPU ensemble'],
];

const phaseStops = {
  ceiling: 'plafond atteint',
  'previous-limit': 'limite précédente',
  'slow-page': 'page ralentie',
  'slow-memory': 'mémoire ralentie',
  'gpu-unavailable': 'GPU indisponible',
  allocation: 'allocation refusée',
  timeout: 'délai dépassé',
  hidden: 'onglet en arrière-plan',
  stopped: 'arrêt demandé',
  interrupted: 'mesure interrompue',
  prerequisite: 'palier préalable manquant',
  disabled: 'désactivé',
  'page-not-ready': 'page peu réactive',
  storage: 'stockage indisponible',
};

function phaseAmount(phase, sample) {
  if (phase === 'ram') return capacity(sample.ramMiB);
  if (phase === 'gpu') return capacity(sample.gpuMiB);
  return capacity(sample.ramMiB) + ' RAM + ' + capacity(sample.gpuMiB) + ' GPU';
}

function sampleFor(state, phase) {
  if (state.phaseResults) return state.phaseResults[phase];
  if (!state.lastGood) return null;
  const legacyPhase = state.lastGood.gpuMiB > 0 ? 'combined' : 'ram';
  return phase === legacyPhase ? state.lastGood : null;
}

function sameTarget(a, b) {
  return Boolean(
    a &&
    b &&
    ['ramMiB', 'gpuMiB', 'context', 'kvFormat', 'mixed', 'prefixMiB'].every(
      (key) => a[key] === b[key],
    ),
  );
}

function wasReviewed(record) {
  try {
    return localStorage.getItem(reviewedKey) === String(record.updatedAt);
  } catch {
    return false;
  }
}

function markReviewed(record) {
  if (!record) return;
  try {
    localStorage.setItem(reviewedKey, String(record.updatedAt));
  } catch {
    // The choice still applies for this visit.
  }
}

export function memoryOnboarding({
  onApply,
  onBeforeStart,
  canStart,
  getModelTarget = modelMemoryTarget,
} = {}) {
  const dialog = byId('memory-onboarding');
  const body = dialog.querySelector('.calibration-body');
  const opener = byId('memory-open');
  const start = byId('memory-start');
  const stop = byId('memory-stop');
  const apply = byId('memory-apply');
  const skip = byId('memory-skip');
  const extended = byId('memory-extended');
  const ramLimit = byId('memory-ram-limit');
  const gpuLimit = byId('memory-gpu-limit');
  for (const field of [ramLimit, gpuLimit])
    field.max = String(MAX_CALIBRATION_MIB);
  const status = byId('memory-status');
  const welcomeDescription = byId('memory-description').textContent;
  let record = getCalibration();
  let controller;
  let target;
  let outcome;
  let saving = false;
  let busy = false;
  let currentView;

  function inform(message) {
    if (status.textContent !== message) status.textContent = message;
  }

  function updateProfile() {
    const profile = byId('memory-profile');
    const latest = phases.findLast(([id]) => record && sampleFor(record, id));
    profile.hidden = !latest;
    if (latest) {
      const [id, name] = latest;
      profile.textContent =
        name + ' · ' + phaseAmount(id, sampleFor(record, id));
    }
  }

  function planOptions() {
    if (!extended.checked) return { modelTarget: target, extended: false };
    return {
      modelTarget: target,
      extended: true,
      ramLimitMiB: ramLimit.value === '' ? undefined : ramLimit.valueAsNumber,
      gpuLimitMiB: gpuLimit.value === '' ? undefined : gpuLimit.valueAsNumber,
    };
  }

  function showTarget(current, measuredGpu) {
    target = current;
    byId('memory-target').hidden = false;
    byId('memory-target-capacity').textContent = pair(target);
    const details = [
      'Poids ' +
        (target.mixed ? 'Q4/Q8' : 'Q4') +
        ' · ' +
        capacity(target.weightBytes / 1024 ** 2),
      'cache KV ' +
        target.kvFormat.toUpperCase() +
        ' · ' +
        capacity(target.kvBytes / 1024 ** 2) +
        ' pour ' +
        format.format(target.context) +
        ' tokens' +
        (target.requestedContext > target.context
          ? ' sur ' + format.format(target.requestedContext) + ' demandés'
          : ''),
    ];
    const limit =
      measuredGpu?.maxStorageBufferBindingSize > 0 &&
      measuredGpu?.maxBufferSize > 0
        ? modelMemoryTarget({
            ...target,
            maxStorageBufferBindingSize:
              measuredGpu.maxStorageBufferBindingSize,
            maxBufferSize: measuredGpu.maxBufferSize,
          }).engineContextLimit
        : target.engineContextLimit;
    if (limit < target.context)
      details.push(
        'Limite de contexte de cet adaptateur · ' +
          format.format(limit) +
          ' tokens',
      );
    byId('memory-target-details').textContent = details.join(' / ');
  }

  function updateCeiling() {
    byId('memory-limits').hidden = !extended.checked;
    const output = byId('memory-ceiling');
    const valid =
      !extended.checked || (ramLimit.validity.valid && gpuLimit.validity.valid);
    if (!valid) {
      output.hidden = false;
      output.textContent = 'Indiquez des plafonds entiers en Mio.';
      return;
    }
    const requested = calibrationPlan(planOptions()).at(-1);
    const boundaries = limitsFromPrevious(record);
    const ram = effectiveCalibrationCeiling(
      { ramMiB: requested.ramMiB, gpuMiB: 0 },
      boundaries.ram,
    );
    const gpu = effectiveCalibrationCeiling(
      { ramMiB: 0, gpuMiB: requested.gpuMiB },
      boundaries.gpu,
    );
    const independent = { ramMiB: ram.ramMiB, gpuMiB: gpu.gpuMiB };
    const combined = effectiveCalibrationCeiling(
      independent,
      boundaries.combined,
    );
    const hasJointLimit =
      combined.ramMiB < ram.ramMiB || combined.gpuMiB < gpu.gpuMiB;
    const standard =
      !extended.checked &&
      !hasJointLimit &&
      independent.ramMiB === requested.ramMiB &&
      independent.gpuMiB === requested.gpuMiB;
    output.hidden = standard && requested.ramMiB === target.ramMiB;
    output.textContent = standard
      ? 'La RAM seule sera testée jusqu’à ' +
        capacity(requested.ramMiB) +
        ' pour évaluer le cache d’experts à la demande.'
      : 'Plafonds individuels · ' +
        pair(independent) +
        (gpu.gpuMiB > 0 && ram.ramMiB > 0 && hasJointLimit
          ? '. Plafond conjoint · ' + pair(combined)
          : '');
  }

  function view(section) {
    if (section !== currentView) body.scrollTop = 0;
    currentView = section;
    const welcome = section === 'welcome';
    const running = section === 'running';
    byId('memory-plan').hidden = !welcome;
    byId('memory-stage').hidden = !running;
    byId('memory-phases').hidden = welcome;
    byId('memory-values').hidden = true;
    byId('memory-manage').hidden = section !== 'review' || !record?.updatedAt;
    byId('memory-apply-hint').hidden = true;
    byId('memory-measures').hidden = true;
    start.hidden = !welcome;
    stop.hidden = !running;
    apply.hidden = true;
    skip.hidden = running;
    skip.textContent = welcome
      ? 'Continuer avec les réglages actuels'
      : 'Garder mes réglages';
    inform('');
  }

  function welcome() {
    view('welcome');
    showTarget(getModelTarget());
    byId('memory-title').textContent = 'Calibrer la mémoire';
    byId('memory-description').textContent = welcomeDescription;
    byId('memory-session-hint').hidden =
      !document.querySelector('#stream .msg');
    const boundaries = limitsFromPrevious(record);
    const limited = phases.flatMap(([phase, name]) => {
      const limit = boundaries[phase]?.pending;
      return limit ? [name + ' · ' + phaseAmount(phase, limit)] : [];
    });
    if (limited.length)
      inform(
        'Paliers non validés lors de la mesure précédente · ' +
          limited.join(' / ') +
          '.',
      );
    extended.checked = false;
    ramLimit.value = ramLimit.placeholder = String(
      target.ramOnlyMiB ?? target.ramMiB,
    );
    gpuLimit.value = gpuLimit.placeholder = String(target.gpuMiB);
    updateCeiling();
  }

  function values(title, amounts) {
    byId('memory-values-title').textContent = title;
    byId('memory-ram').textContent = capacity(amounts?.ramMiB);
    byId('memory-gpu').textContent = capacity(amounts?.gpuMiB);
  }

  function measured(sample) {
    const output = byId('memory-measures');
    const details = [];
    if (Number.isFinite(sample?.ramMiBPerSecond) && sample.ramMiBPerSecond > 0)
      details.push('RAM ' + format.format(sample.ramMiBPerSecond) + ' Mio/s');
    if (Number.isFinite(sample?.gpuMiBPerSecond) && sample.gpuMiBPerSecond > 0)
      details.push('GPU ' + format.format(sample.gpuMiBPerSecond) + ' Mio/s');
    if (Number.isFinite(sample?.frameMs))
      details.push(
        'intervalle maximal entre images ' +
          format.format(sample.frameMs) +
          ' ms',
      );
    output.hidden = !details.length;
    output.textContent = details.join(' · ');
  }

  function phaseSummary(state, running) {
    for (const [id] of phases) {
      const output = byId('memory-phase-' + id);
      const sample = sampleFor(state, id);
      const active = running && state.phase === id;
      let stop = state.phaseStops?.[id];
      if (state.ceiling?.gpuMiB === 0 && id !== 'ram') stop = 'disabled';
      if (!stop && state.status === 'interrupted' && state.phase === id)
        stop = 'interrupted';
      const details = sample ? [phaseAmount(id, sample)] : [];
      if (stop && phaseStops[stop]) details.push(phaseStops[stop]);
      else if (active) details.push('en cours');
      if (!details.length) details.push(running ? 'À venir' : 'Non mesuré');
      const label = details.join(' · ');
      if (output.textContent !== label) output.textContent = label;
      if (active) output.parentElement.setAttribute('aria-current', 'step');
      else output.parentElement.removeAttribute('aria-current');
    }
  }

  function progress(state) {
    const bar = byId('memory-progress');
    const label = byId('memory-step-label');
    const phaseLabel = byId('memory-phase-label');
    const phaseIndex = phases.findIndex(([id]) => id === state.phase);
    const stage =
      phaseIndex < 0
        ? ''
        : state.ceiling?.gpuMiB === 0
          ? 'RAM seule'
          : 'Étape ' + (phaseIndex + 1) + '/3 · ' + phases[phaseIndex][1];
    if (phaseLabel.textContent !== stage) phaseLabel.textContent = stage;
    const good = sampleFor(state, state.phase);
    if (state.step > 0 && state.steps > 0) {
      bar.max = state.steps;
      bar.value = state.pending ? state.step - 1 : state.step;
      label.textContent =
        'Palier ' +
        state.step +
        ' sur ' +
        state.steps +
        (state.pending ? ' · ' + phaseAmount(state.phase, state.pending) : '');
    } else {
      bar.removeAttribute('value');
      label.textContent = 'Préparation de la mesure';
    }
    phaseSummary(state, true);
    measured(good);
  }

  function review(state) {
    view('review');
    showTarget(
      state.external && state.modelTarget
        ? state.modelTarget
        : getModelTarget(),
      sampleFor(state, 'gpu') ?? sampleFor(state, 'combined'),
    );
    const good = sampleFor(state, 'combined');
    outcome = calibrationOutcome(good, target);
    phaseSummary(state, Boolean(state.external));
    if (state.external || state.reason === 'busy') {
      byId('memory-title').textContent = 'Mesure en cours dans un autre onglet';
      byId('memory-description').textContent =
        'Vous pouvez fermer ce panneau et le rouvrir une fois la mesure terminée.';
      byId('memory-manage').hidden = true;
      skip.textContent = 'Fermer';
      updateProfile();
      return;
    }
    const budgets = outcome.recommendation;
    const resident = outcome.targetReached && budgets?.cacheMode === 'resident';
    const mixedFit =
      outcome.targetReached && target.mixed && budgets?.cacheMode === 'tiered';
    byId('memory-retest').hidden = false;
    byId('memory-title').textContent = resident
      ? 'Résidence complète validée'
      : mixedFit
        ? 'Capacité Q4/Q8 validée'
        : budgets
          ? 'Chargement à la demande'
          : 'Résultat de la mesure';
    byId('memory-description').textContent = outcome.targetReached
      ? 'La paire RAM et GPU validée couvre les poids et le contexte indiqués ci-dessous.'
      : (reasons[state.reason] ?? 'La mesure de la mémoire est terminée.');
    if (budgets) {
      if (!outcome.targetReached) {
        byId('memory-values').hidden = false;
        values('Caches d’experts proposés à la demande', budgets);
      }
      const hint = byId('memory-apply-hint');
      hint.textContent = resident
        ? 'Le chat chargera tous les experts et les projections fixes sur le GPU au prochain message.'
        : mixedFit
          ? 'Le cache GPU pourra conserver tous les experts Q4/Q8 à mesure de leur première utilisation. Les projections fixes resteront sur le GPU.'
          : 'Le chat chargera les experts selon les besoins, avec des caches dimensionnés à partir du palier conjoint. ' +
            (budgets.fixedWeights === 'resident'
              ? 'Les poids fixes resteront sur le GPU.'
              : 'Les poids fixes seront lus couche par couche.') +
            (Number.isFinite(budgets.prefixMiB)
              ? ' Budget maximal du cache de préfixes · ' +
                capacity(budgets.prefixMiB) +
                '.'
              : '');
      hint.hidden = false;
      apply.textContent = resident
        ? 'Appliquer la résidence complète'
        : mixedFit
          ? 'Appliquer le profil Q4/Q8'
          : 'Appliquer le mode à la demande';
      apply.hidden = false;
    }
    const messages = [];
    if (state.modelTarget && !sameTarget(state.modelTarget, target))
      messages.push(
        'Les réglages du modèle ont changé. Le bilan utilise la paire mesurée et la cible actuelle.',
      );
    if (
      !outcome.targetReached &&
      good?.ramMiB >= target.ramMiB &&
      good?.gpuMiB >= target.gpuMiB
    )
      messages.push(
        'Le volume de mémoire suffit. La résidence complète exige aussi de valider les tailles de buffers WebGPU requises pour ce profil.',
      );
    if (state.status === 'interrupted' && state.pending)
      messages.push(
        'Palier interrompu · ' +
          (phases.find(([id]) => id === state.phase)?.[1] ??
            'RAM et GPU ensemble') +
          ' · ' +
          phaseAmount(state.phase, state.pending) +
          '.',
      );
    const anyGood = phases.some(([id]) => sampleFor(state, id));
    if (!anyGood)
      messages.push(
        'Aucun palier validé. Vous pouvez conserver les réglages actuels.',
      );
    else if (!good)
      messages.push(
        'Pour proposer des budgets au chat, Olala doit valider les deux mémoires ensemble.',
      );
    else if (!good.gpuMiB)
      messages.push(
        'Aucun palier conjoint avec le GPU n’a été validé pour le chat.',
      );
    else if (!budgets)
      messages.push(
        'Le palier validé est insuffisant pour proposer des caches avec une marge pour le modèle.',
      );
    const earlier = state.historicalGood;
    if (
      earlier &&
      (!good || earlier.ramMiB > good.ramMiB || earlier.gpuMiB > good.gpuMiB)
    )
      messages.push(
        'Palier conjoint d’une mesure précédente · ' + pair(earlier) + '.',
      );
    inform(messages.join(' '));
    measured(sampleFor(state, state.phase ?? 'combined'));
    updateProfile();
  }

  async function open(onlyUnreviewed = false) {
    if (dialog.open || busy) return;
    const latest = await getCalibrationReview();
    if (dialog.open || busy) return;
    record = latest;
    updateProfile();
    if (
      onlyUnreviewed &&
      record &&
      (record.status === 'skipped' || wasReviewed(record))
    )
      return;
    if (record && record.status !== 'skipped') review(record);
    else welcome();
    dialog.showModal();
    byId('memory-title').focus();
  }

  async function dismiss() {
    if (controller || saving) return;
    saving = true;
    try {
      if (!record) {
        await skipCalibration();
        record = getCalibration();
      }
      if (!record?.external && record?.reason !== 'busy') markReviewed(record);
      dialog.close();
      updateProfile();
    } catch (error) {
      // A visit with blocked storage must still allow continuing to the chat.
      dialog.close();
    } finally {
      saving = false;
    }
  }

  async function measure() {
    if (controller || busy || saving) return;
    if (
      extended.checked &&
      (!ramLimit.reportValidity() || !gpuLimit.reportValidity())
    )
      return;
    const options = planOptions();
    const permission = canStart?.();
    if (permission === false || typeof permission === 'string') {
      inform(
        typeof permission === 'string'
          ? permission
          : 'Attendez la fin de l’opération en cours.',
      );
      return;
    }
    controller = new AbortController();
    view('running');
    byId('memory-title').textContent = 'Mesure en cours';
    byId('memory-description').textContent =
      'Gardez cet onglet visible. Vous pouvez arrêter après chaque palier ou pendant la mesure.';
    stop.disabled = false;
    stop.focus();
    progress({});
    try {
      const current = await getCalibrationReview();
      if (current?.external) {
        record = current;
        review(record);
        return;
      }
      controller.signal.throwIfAborted();
      await onBeforeStart?.();
      controller.signal.throwIfAborted();
      record = await runCalibration({
        ...options,
        signal: controller.signal,
        onProgress: progress,
      });
      if (record.reason === 'busy')
        record = (await getCalibrationReview()) ?? record;
      review(record);
    } catch (error) {
      record = getCalibration();
      if (record && record.status !== 'skipped') review(record);
      else welcome();
      inform(
        error?.name === 'AbortError'
          ? reasons.stopped
          : error?.message || 'La mesure a été interrompue.',
      );
    } finally {
      controller = undefined;
      (apply.hidden ? skip : apply).focus();
    }
  }

  function stopTest() {
    if (!controller) return;
    stop.disabled = true;
    inform('Arrêt de la mesure et libération de la mémoire…');
    controller.abort();
  }

  opener.addEventListener('click', () => open());
  extended.addEventListener('change', updateCeiling);
  ramLimit.addEventListener('input', updateCeiling);
  gpuLimit.addEventListener('input', updateCeiling);
  start.addEventListener('click', measure);
  stop.addEventListener('click', stopTest);
  skip.addEventListener('click', dismiss);
  apply.addEventListener('click', async () => {
    if (controller || saving || record?.external || !outcome?.recommendation)
      return;
    try {
      const current = await getCalibrationReview();
      if (!current && record.reason !== 'storage') {
        record = null;
        welcome();
        return;
      }
      if (
        current?.external ||
        (current && current.updatedAt !== record.updatedAt)
      ) {
        record = current;
        review(record);
        return;
      }
      if (!dialog.open) return;
      if (!sameTarget(target, getModelTarget())) {
        review(record);
        return;
      }
      onApply(outcome.recommendation);
      dismiss();
    } catch (error) {
      inform(error?.message || 'Impossible d’appliquer les budgets.');
    }
  });
  byId('memory-retest').addEventListener('click', () => {
    welcome();
    start.focus();
  });
  byId('memory-reset').addEventListener('click', async () => {
    if (saving || controller) return;
    saving = true;
    try {
      const result = await resetCalibration();
      if (result?.reason) {
        if (result.reason === 'busy') {
          record = (await getCalibrationReview()) ?? result;
          review(record);
        } else
          inform(reasons[result.reason] || 'Impossible d’effacer la mesure.');
        return;
      }
      record = getCalibration();
      welcome();
      updateProfile();
      inform('Mesure effacée de cet appareil.');
      start.focus();
    } catch (error) {
      inform(error?.message || 'Impossible d’effacer la mesure.');
    } finally {
      saving = false;
    }
  });
  dialog.addEventListener('cancel', (event) => {
    event.preventDefault();
    if (controller) stopTest();
    else dismiss();
  });
  window.addEventListener('storage', async (event) => {
    if (event.key !== CALIBRATION_KEY || !dialog.open || controller || saving)
      return;
    const latest = await getCalibrationReview();
    if (!dialog.open || controller || saving) return;
    record = latest;
    if (latest && latest.status !== 'skipped') review(latest);
    else welcome();
  });
  void open(true);
  return {
    open,
    setBusy(value) {
      busy = Boolean(value);
      opener.disabled = busy;
    },
  };
}
