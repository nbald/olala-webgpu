const MIB = 2 ** 20;
const GIB = 2 ** 30;
const number = new Intl.NumberFormat('fr-FR', { maximumFractionDigits: 2 });
const byId = (id) => document.getElementById(id);

function size(bytes) {
  return bytes >= GIB
    ? number.format(bytes / GIB) + ' Gio'
    : number.format(bytes / MIB) + ' Mio';
}

function gauge(id, total, free, freeLabel) {
  const meter = byId(id + '-meter');
  const valid =
    Number.isFinite(total) &&
    total >= 0 &&
    Number.isFinite(free) &&
    free >= 0 &&
    free <= total;
  const used = valid ? total - free : 0;
  const values = valid
    ? total
      ? `${size(used)} utilisés · ${size(free)} ${freeLabel}`
      : 'Cache désactivé'
    : 'Mesure indisponible';
  byId(id + '-values').textContent = values;
  byId(id + '-percent').textContent =
    valid && total ? `${Math.round((100 * used) / total)} %` : '';
  meter.hidden = !valid || !total;
  if (valid && total) {
    meter.max = total;
    meter.value = used;
    meter.setAttribute('aria-valuetext', values);
  }
}

// Report the budgets and allocations owned by this tab. Reading these counters
// never submits GPU commands or queries the host.
export function monitorMemory(
  currentEngine,
  requestedGpuMiB,
  requestedRamMiB,
  embeddingBytes = () => 0,
  model,
) {
  function render() {
    const engine = currentEngine();
    const gpuBudget = engine?.gpuExpertCapacityBytes ?? requestedGpuMiB() * MIB;
    const gpuUsed =
      engine && !engine.deviceLost
        ? engine.residentBytes + engine.cache.gpu.bytes
        : 0;
    gauge('gpu', gpuBudget, gpuBudget - gpuUsed, 'libres dans le cache');
    byId('gpu-allocation').textContent =
      'Total alloué au chat sur le GPU · ' +
      size(engine?.gpuAllocatedBytes ?? 0);
    const kv = byId('kv-allocation');
    if (kv) {
      const allocated = engine?.deviceLost
        ? 0
        : engine?.layers?.reduce(
            (sum, layer) => sum + (layer.state?.kv?.size ?? 0),
            0,
          );
      kv.hidden = !allocated;
      if (!kv.hidden)
        kv.textContent =
          'Dont cache KV (' +
          engine.kvFormat.toUpperCase() +
          ') · ' +
          size(allocated);
    }

    const ram = engine?.cache.ram;
    const ramBudget = ram?.limit ?? requestedRamMiB() * MIB;
    gauge(
      'ram',
      ramBudget,
      ramBudget - (ram?.bytes ?? 0),
      'libres dans le cache',
    );
    const embeddings = byId('embedding-allocation');
    if (embeddings) {
      const bytes = embeddingBytes();
      const stored = model?.storedEmbeddingBytes;
      embeddings.hidden = !bytes && !stored;
      if (!embeddings.hidden)
        embeddings.textContent = stored
          ? 'Table des tokens sur le stockage local · ' + size(stored)
          : 'Table des embeddings en RAM · ' + size(bytes);
    }
    const packing = byId('packing-allocation');
    if (packing && model) {
      packing.hidden = !model.peakPackingBytes;
      if (!packing.hidden)
        packing.textContent =
          'Assemblage des poids en RAM · ' +
          size(model.packingBytes) +
          ' · pic ' +
          size(model.peakPackingBytes);
    }
  }
  // Cache fills and GPU allocations also change during long inference passes.
  let timer;
  function stop() {
    clearInterval(timer);
  }
  function start() {
    stop();
    if (!document.hidden) {
      render();
      timer = setInterval(render, 1000);
    }
  }
  document.addEventListener('visibilitychange', start);
  window.addEventListener('pagehide', stop);
  window.addEventListener('pageshow', start);
  start();
  return render;
}
