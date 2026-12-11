import { clearHubStorage, weightSourceStatus } from './hf-range.js';

const el = (id) => document.getElementById(id);
const num = new Intl.NumberFormat('fr-FR', { maximumFractionDigits: 2 });
function size(bytes) {
  const units = ['o', 'ko', 'Mo', 'Go'];
  let i = 0;
  while (bytes >= 1000 && i < 3) {
    bytes /= 1000;
    i++;
  }
  return num.format(bytes) + ' ' + units[i];
}

function progress(id, done, total) {
  const percent = total ? Math.max(0, Math.min(100, (100 * done) / total)) : 0;
  const bar = el(id + '-bar');
  bar.max = total || 1;
  bar.value = done;
  const label = (percent >= 100 ? 100 : Math.floor(percent)) + ' %';
  el(id + '-percent').textContent = label;
  const detail = size(done) + ' / ' + size(total);
  el(id + '-detail').textContent = detail;
  bar.setAttribute('aria-valuetext', label + ' · ' + detail);
}

export function modelPanel(model) {
  let stored,
    action,
    stopper,
    chatBusy = false,
    stage = 'idle',
    timer,
    readback = 0;
  let errorMessage = '',
    message = '',
    confirming = false,
    persistenceRequested = false;
  let lastStorageCheck = 0;
  let lastNetworkBytes = -1;
  const channel =
    typeof BroadcastChannel === 'function'
      ? new BroadcastChannel('olala-model-storage')
      : null;

  function render() {
    timer = undefined;
    const io = model.transferInfo();
    const traffic = weightSourceStatus();
    const trafficNode = el('source-traffic');
    trafficNode.hidden =
      !traffic.ovh.bytes &&
      !traffic.hf.bytes &&
      !traffic.ovh.active &&
      !traffic.hf.active;
    if (!trafficNode.hidden) {
      const source = (name, route) => {
        const rate =
          route.bytesPerSecond == null
            ? ''
            : ' · ≈ ' + size(route.bytesPerSecond) + '/s';
        return (
          name +
          ' · ' +
          size(route.bytes) +
          rate +
          (route.active ? ' (en cours)' : '')
        );
      };
      trafficNode.textContent =
        source('OVH', traffic.ovh) + '\n' + source('Hugging Face', traffic.hf);
    }
    el('received-size').textContent = size(io.networkBytes);
    el('disk-read-size').textContent = size(io.diskBytes);
    const bank = stage === 'banks',
      ready = stage === 'resident' || stage === 'tiered';
    el('load-phase').textContent = {
      idle: 'Poids de base',
      base: 'Poids de base',
      banks: 'Experts Q4 vers le GPU',
      resident: model.pagedWeights
        ? 'Experts sur le GPU · couches lues à la demande'
        : 'Modèle prêt sur le GPU',
      tiered: model.pagedWeights
        ? 'Couches et experts à la demande'
        : 'Prêt · experts à la demande',
    }[stage];
    const total = bank
      ? io.bankTotal
      : io.baseTotal + (stage === 'resident' ? io.bankTotal : 0);
    const done = bank
      ? io.bankBytes
      : io.baseBytes + (stage === 'resident' ? io.bankBytes : 0);
    progress('load', done, total);
    if (ready) el('load-detail').textContent += ' chargés';
    if (
      chatBusy &&
      !action &&
      io.networkBytes !== lastNetworkBytes &&
      Date.now() - lastStorageCheck >= 2500
    ) {
      lastNetworkBytes = io.networkBytes;
      void checkStorage();
    }
  }

  function update() {
    if (timer === undefined) timer = setTimeout(render, 100);
  }

  function storageView() {
    const running = Boolean(stopper);
    const bytes = stored?.storedBytes ?? 0;
    const migrate = stored?.backend === 'opfs' && stored.legacyBytes > 0;
    el('storage-label').textContent =
      stored?.backend === 'opfs' && !migrate
        ? 'Stocké dans ce navigateur · OPFS'
        : 'Stocké dans ce navigateur';
    el('stored-size').textContent = stored ? size(bytes) : '—';
    el('preload').disabled =
      chatBusy ||
      Boolean(action && !running) ||
      (stored?.complete && !migrate) ||
      !stored;
    el('preload').textContent = running
      ? 'Mettre en pause'
      : stored?.complete && migrate
        ? 'Optimiser la copie locale'
        : stored?.complete
          ? 'Modèle préchargé'
          : stored?.availableBytes
            ? message.includes('pause')
              ? 'Reprendre le préchargement'
              : 'Compléter le modèle'
            : 'Précharger le modèle';
    el('pin-progress').hidden = !running && !stored?.availableBytes;
    if (stored) progress('pin', stored.availableBytes, stored.totalBytes);
    el('storage-message').textContent =
      errorMessage || stored?.storageWarning || message;
    el('storage-message').classList.toggle(
      'error',
      Boolean(errorMessage || stored?.storageWarning),
    );
    el('storage-hint').textContent =
      stored?.complete && migrate
        ? 'Les poids sont déjà sur cet appareil. La conversion en fichiers OPFS accélère leur lecture.'
        : stored?.complete
          ? 'Modèle Q4 et tokenizer disponibles sur cet appareil.'
          : 'Taille du modèle complet · ' +
            (stored ? size(stored.totalBytes) : '4,88 Go') +
            '. Le streaming conserve aussi les poids reçus.';
    el('delete-weights').disabled = chatBusy || Boolean(action) || !bytes;
    el('delete-weights').hidden = confirming;
    el('delete-confirm').hidden = !confirming;
  }

  async function checkStorage() {
    lastStorageCheck = Date.now();
    const serial = ++readback;
    try {
      const info = await model.storageInfo();
      if (serial !== readback) return;
      stored = info;
    } catch {
      if (serial !== readback) return;
      errorMessage = 'Stockage du navigateur indisponible.';
    }
    storageView();
  }

  async function pin(signal) {
    errorMessage = message = '';
    storageView();
    try {
      requestPersistence();
      const initial = stored;
      if (initial.backend === 'opfs' && initial.legacyBytes) {
        await model.prepareStorage(signal, (done, total) => {
          if (signal.aborted || !total) return;
          message =
            'Optimisation de la copie locale · ' +
            size(done) +
            ' / ' +
            size(total);
          storageView();
        });
        message = '';
      }
      await model.pin(signal, (done, total) => {
        if (!signal.aborted && stored) {
          stored = {
            ...initial,
            availableBytes: done,
            totalBytes: total,
            storedBytes:
              initial.storedBytes + Math.max(0, done - initial.availableBytes),
          };
          storageView();
        }
      });
      message = 'Préchargement terminé.';
    } catch (error) {
      if (signal.aborted) message = 'Préchargement en pause.';
      else errorMessage = error.message || 'Téléchargement interrompu.';
    } finally {
      stopper = undefined;
      await checkStorage();
      action = undefined;
      storageView();
      update();
      channel?.postMessage('changed');
    }
  }

  function requestPersistence() {
    if (persistenceRequested || !navigator.storage?.persist) return;
    persistenceRequested = true;
    void navigator.storage.persist().catch(() => {});
  }

  el('preload').onclick = () => {
    if (stopper) {
      stopper.abort();
      return;
    }
    if (action || chatBusy || !stored || el('preload').disabled) return;
    confirming = false;
    stopper = new AbortController();
    action = pin(stopper.signal);
  };
  el('delete-weights').onclick = () => {
    if (action || chatBusy || !stored) return;
    confirming = true;
    el('delete-prompt').textContent =
      'Supprimer ' +
      size(stored.storedBytes) +
      ' de poids enregistrés dans ce navigateur ?';
    storageView();
    el('cancel-delete').focus();
  };
  el('cancel-delete').onclick = () => {
    confirming = false;
    storageView();
    el('delete-weights').focus();
  };
  el('confirm-delete').onclick = () => {
    if (action || chatBusy || !confirming) return;
    confirming = false;
    errorMessage = message = '';
    action = (async () => {
      try {
        await clearHubStorage();
        message = 'Poids supprimés de ce navigateur.';
      } catch (error) {
        errorMessage = error.message || 'Suppression impossible.';
      } finally {
        await checkStorage();
        action = undefined;
        storageView();
        channel?.postMessage('changed');
      }
    })();
    storageView();
  };
  if (channel)
    channel.onmessage = () => {
      if (!action) void checkStorage();
    };
  document.addEventListener('visibilitychange', () => {
    if (!document.hidden && !action) void checkStorage();
  });
  void checkStorage();
  render();

  return {
    update,
    get storageBusy() {
      return Boolean(action);
    },
    stage(value) {
      stage = value;
      update();
    },
    busy(value) {
      chatBusy = value;
      confirming = false;
      storageView();
      update();
      if (!value) void checkStorage();
    },
    async beforeChat() {
      requestPersistence();
      stopper?.abort();
      await action;
    },
  };
}
