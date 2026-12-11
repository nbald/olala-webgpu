const $ = id => document.getElementById(id);
const labels = ['Réseau','RAM','GPU'];
const ms = n => n === null ? 'Indisponible' : n.toLocaleString('fr-FR',{maximumFractionDigits:2})+' ms';
const mib = n => (n/1048576).toLocaleString('fr-FR',{maximumFractionDigits:2})+' Mio';
let lastReport;
function status(message, failed = false) {
  $('status').textContent = message;
  $('status').className = failed ? 'error' : '';
}
function rows(results = []) {
  $('rows').replaceChildren(...labels.map((label,i) => {
    const tr = document.createElement('tr'), r = results[i];
    const cells = r ? [label,ms(r.wallMs),ms(r.gpuMs),ms(r.networkMs),mib(r.hits.bytes)] : [label,'—','—','—','—'];
    for (const text of cells) tr.insertCell().textContent = text;
    return tr;
  }));
}
function detail(key,text) {
  const dt = document.createElement('dt'), dd = document.createElement('dd');
  dt.textContent = key; dd.textContent = text;
  $('details').append(dt,dd);
}
rows();

$('controls').addEventListener('submit',async event => {
  event.preventDefault();
  if ($('run').disabled) return;
  const layer = $('layer').valueAsNumber, seed = $('seed').valueAsNumber;
  const published = $('profile').value === 'mlx';
  for (const id of ['run','layer','seed','profile','quality']) $(id).disabled = true;
  $('save').hidden = true;
  $('details').replaceChildren();
  $('check').textContent = 'En attente des sorties CPU et GPU.';
  lastReport = null;
  rows();
  let gpu, cache;
  try {
    status('Initialisation de WebGPU…');
    gpu = await BlockGPU.open();
    gpu.device.pushErrorScope('validation');
    detail('Adaptateur', gpu.name);
    status('Lecture des en-têtes safetensors…');
    const [base,mlx] = await benchmarkCatalogs(published);
    const specs = fixedSpecs(base,layer);
    const experts = published ? expertSpecs(mlx,layer) : sourceExpertSpecs(base,layer);
    status(`Chargement des projections fixes de la couche ${layer}…`);
    const fixed = Object.fromEntries(await Promise.all(Object.entries(specs).map(async ([key,t]) =>
      [key,floats(await tensorPart(t),t.dtype)])));
    gpu.prepare(fixed);
    await gpu.device.queue.onSubmittedWorkDone();
    const input = makeInput(seed,dims.hidden);
    const expectedRoute = chooseExperts(denseCPU(fixed.gate,input),fixed.bias);
    const load = published ? fetchExpert : quantizeExpert;
    const referenceWeights = new Map();
    cache = new ExpertCache(gpu,async id => {
      const result = await load(experts,id);
      referenceWeights.set(id,result.packed);
      return result;
    },512*1048576,1024*1048576);
    const runs = [];
    let expected, quality = null;
    for (let i=0; i<labels.length; i++) {
      status(`Passage ${i+1}/3 · ${labels[i]}…`);
      const result = await gpu.run(input, cache);
      if (result.hits[['net','ram','gpu'][i]] !== dims.k) throw Error('Le chemin de cache observé diffère du chemin demandé.');
      if (result.route.ids.join(',') !== expectedRoute.ids.join(',')) {
        throw Error(`Routages divergents · CPU ${expectedRoute.ids.join(', ')} · GPU ${result.route.ids.join(', ')}`);
      }
      if (i===0) {
        // Demotion, reference and validation are outside the measured passes.
        expected = referenceBlock(fixed,input,id => referenceWeights.get(id));
        if ($('quality').checked) {
          status('Comparaison des six experts avec les poids BF16…');
          quality = await compareBF16(sourceExpertSpecs(base,layer),fixed,input,expectedRoute,
            id => referenceWeights.get(id),expected);
        }
        referenceWeights.clear();
        for (const id of result.route.ids) await cache.demote(id);
      }
      const error = relativeError(result.output,expected);
      const {output, route, ...timings} = result;
      runs.push({...timings,source:labels[i],relativeL2:error});
      rows(runs);
      if (!Number.isFinite(error) || error>1e-3) throw Error(`Sortie GPU hors tolérance au passage ${labels[i]} (erreur L2 ${error}).`);
    }
    const validation = await gpu.device.popErrorScope();
    if (validation) throw Error(validation.message);
    const maxError = Math.max(...runs.map(r => r.relativeL2));
    $('check').textContent = `Routage identique sur les trois passages. Erreur L2 relative maximale : ${maxError.toExponential(2)} (seuil 10⁻³).`;
    detail('Experts sélectionnés',expectedRoute.ids.join(' · '));
    detail('Cache GPU occupé',mib(cache.hotBytes));
    if (quality) {
      const percent = n => (n*100).toLocaleString('fr-FR',{maximumFractionDigits:2})+' %';
      detail('Écart Q4 / BF16 du bloc',percent(quality.blockRelativeL2));
      detail('Écart par expert',quality.experts.map(r => '#'+r.id+' · '+percent(r.relativeL2)).join('　'));
    }
    detail('Révisions',`BF16 ${base.revision.slice(0,8)}` + (mlx ? ' · q4e8 '+mlx.revision.slice(0,8) : ''));
    lastReport = {model:BASE,layer,seed,adapter:gpu.name,baseRevision:base.revision,mlxRevision:mlx?.revision ?? null,
      fixedPrecision:'source BF16/F32, calcul FP32',routedPrecision:published ? 'MLX q4e8, groupe 32' : 'Q4 affine local, groupe 32',
      expertIds:expectedRoute.ids,routeWeights:[...expectedRoute.weights],hotBytes:cache.hotBytes,quality,
      fixedTransferBytes:Object.values(specs).reduce((sum,t) => sum+t.size,0),runs};
    $('save').hidden = false;
    status('Trois passages terminés et vérifiés.');
  } catch (e) {
    const reason = e.message || String(e);
    const hint = published && reason.includes('Format Olala inattendu') ? ' Le profil « Quantifier depuis BF16 » utilise le format source.' : '';
    status('Test interrompu · '+reason+hint,true);
    $('check').textContent = 'Vérification incomplète.';
  } finally {
    cache?.clear();
    gpu?.device.destroy();
    for (const id of ['run','layer','seed','profile','quality']) $(id).disabled = false;
  }
});

$('save').addEventListener('click',() => {
  if (!lastReport) return;
  const url = URL.createObjectURL(new Blob([JSON.stringify(lastReport,null,2)],{type:'application/json'}));
  const a = document.createElement('a');
  a.href = url; a.download = `olala-moe-L${lastReport.layer}-seed${lastReport.seed}.json`; a.click();
  setTimeout(() => URL.revokeObjectURL(url),1000);
});
