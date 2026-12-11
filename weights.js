// Safetensors range reader. Keep binary transfers bounded, including when a CDN
// ignores Range. Both benchmark catalogs pin an immutable file and header.
const HF = 'https://huggingface.co';
const BASE = 'OVHaiLLM/Olala-v1.0-mini-7A1B';
const BF16_CHECKPOINT = {
  repo: BASE, path: 'model.safetensors',
  revision: 'b40f8165ee2254c18601220e19842600c6d91794',
  total: 13579677592, headerSize: 103280,
  headerHash: '04687c843b30119e2aba0fd698079e7de5da3f0d610d6c8f5231555713290385',
};
const Q4_CHECKPOINT = {
  repo: BASE + '-MLX', path: 'q4e8/model.safetensors',
  revision: '9878ae6397873e31547cde7e6daef5e7e3eb381b',
  total: 4868688892, headerSize: 128756,
  headerHash: '29ae123da8bdd409c589f2e0abaea74738558dea94d6e4f564d9b338e3e460dd',
};
const BYTE_SIZE = {BF16: 2, F16: 2, F32: 4, U32: 4};
const dims = {hidden: 1536, latent: 384, inner: 768, shared: 1536, experts: 256, k: 6};

async function checkedFetch(url, options) {
  let response;
  try {
    for (let attempt=0; attempt<4; attempt++) {
      response = await fetch(url, {...options, signal: AbortSignal.timeout(90000)});
      if (![502,503,504].includes(response.status) || attempt === 3) break;
      await response.body?.cancel();
      await new Promise(resolve => setTimeout(resolve, 500 * 2**attempt));
    }
  } catch (e) {
    throw Error(`Lecture impossible · ${new URL(url).pathname} · ${e.message}.`);
  }
  if (!response.ok) throw Error(`HTTP ${response.status} · ${new URL(url).pathname}`);
  return response;
}

async function readRange(url, start, size, total) {
  if (!Number.isSafeInteger(start) || start < 0 || !Number.isSafeInteger(size) ||
      size <= 0 || size > 32 * 1024 ** 2 || (total !== undefined && start > total - size)) throw Error('Plage de poids invalide.');
  const end = start + size - 1;
  const request = new URL(url);
  const hub = request.origin === HF;
  if (hub) request.searchParams.set('slice', `${start}-${end}`);
  const response = await checkedFetch(request, {
    headers: {Range: `bytes=${start}-${end}`}, cache: 'no-store',
    mode: 'cors', credentials: 'omit', redirect: hub ? 'follow' : 'error',
  });
  const span = response.headers.get('content-range');
  // Some cross-origin servers expose Content-Length but hide Content-Range.
  if (response.status !== 206 || (span && !span.startsWith(`bytes ${start}-${end}/`)) ||
      (span && total !== undefined && span !== `bytes ${start}-${end}/${total}`) ||
      (response.headers.has('content-length') && Number(response.headers.get('content-length')) !== size)) {
    await response.body?.cancel();
    throw Error('Le serveur ne fournit pas la plage demandée. Téléchargement arrêté.');
  }
  const reader = response.body.getReader();
  const result = new Uint8Array(size);
  let offset = 0;
  while (true) {
    const {done, value} = await reader.read();
    if (done) break;
    if (offset + value.length > size) {
      await reader.cancel();
      throw Error('Réponse HTTP trop longue.');
    }
    result.set(value, offset);
    offset += value.length;
  }
  if (offset !== size) throw Error('Tranche safetensors incomplète.');
  return result.buffer;
}

function checkpointPath(checkpoint) {
  return `/${checkpoint.repo}/resolve/${checkpoint.revision}/${checkpoint.path}`;
}

async function benchmarkCatalogs(published) {
  const { modelObjectURL, BENCH_BF16_BASE, publicBase } = await import('./model-origin.js');
  const bf16 = publicBase(BENCH_BF16_BASE) + checkpointPath(BF16_CHECKPOINT);
  const q4 = HF + checkpointPath(Q4_CHECKPOINT);
  return Promise.all([
    readCatalog(BF16_CHECKPOINT, bf16),
    published ? readCatalog(Q4_CHECKPOINT, modelObjectURL(q4) ?? q4) : null,
  ]);
}

async function readCatalog({revision, total, headerSize, headerHash}, url) {
  const base = 8 + headerSize;
  const bytes = await readRange(url, 0, base, total);
  if (new DataView(bytes).getBigUint64(0, true) !== BigInt(headerSize))
    throw Error('Taille d’en-tête safetensors inattendue.');
  const header = new Uint8Array(bytes, 8);
  const hash = new Uint8Array(await crypto.subtle.digest('SHA-256', header));
  if (Array.from(hash, b => b.toString(16).padStart(2, '0')).join('') !== headerHash)
    throw Error('Empreinte de l’en-tête safetensors incorrecte.');
  const tensors = new Map();
  for (const [name, spec] of Object.entries(JSON.parse(new TextDecoder().decode(header)))) {
    if (name === '__metadata__') continue;
    const [a,b] = spec.data_offsets;
    tensors.set(name, {name, url, total, start: base + a, size: b-a, shape: spec.shape, dtype: spec.dtype});
  }
  return {tensors, revision};
}

function tensorPart(spec, expert) {
  const expected = spec.shape.reduce((a,b) => a*b, 1) * BYTE_SIZE[spec.dtype];
  if (expected !== spec.size) throw Error(`Taille ou type inattendu · ${spec.name}`);
  if (expert === undefined) return readRange(spec.url, spec.start, expected, spec.total);
  if (!Number.isInteger(expert) || expert < 0 || expert >= spec.shape[0]) throw Error('Expert hors limites.');
  const per = expected / spec.shape[0];
  return readRange(spec.url, spec.start + expert * per, per, spec.total);
}

function floats(buffer, dtype) {
  if (dtype === 'F32') return new Float32Array(buffer);
  const src = new Uint16Array(buffer);
  const out = new Float32Array(src.length);
  if (dtype === 'BF16') {
    const bits = new Uint32Array(out.buffer);
    src.forEach((word,i) => { bits[i] = word << 16; });
  } else if (dtype === 'F16') {
    for (let i=0; i<out.length; i++) {
      const word = src[i], exp = (word >>> 10) & 31, frac = word & 1023;
      const magnitude = exp === 31 ? (frac ? NaN : Infinity) :
        exp === 0 ? frac * 2**-24 : (1+frac/1024) * 2**(exp-15);
      out[i] = (word & 32768) ? -magnitude : magnitude;
    }
  } else throw Error(`Type flottant non pris en charge · ${dtype}`);
  return out;
}

function inLayer(tensor, layer) {
  return new RegExp(`(?:^|\\.)(?:layers|blocks|h)\\.${layer}\\.`).test(tensor.name);
}

function unique(list, label) {
  if (list.length !== 1) throw Error(`Format Olala inattendu · ${label} (${list.length} tenseurs compatibles).`);
  return list[0];
}

function fixedSpecs(catalog, layer) {
  const {hidden:h, latent:l, shared:s, experts:e} = dims;
  const tensors = [...catalog.tensors.values()].filter(t => inLayer(t, layer));
  const roles = {
    gate: ['mlp.moe_gate.weight', [e,h]], bias: ['mlp.expert_bias', [e]],
    latentIn: ['mlp.down_proj.weight', [l,h]], latentOut: ['mlp.up_proj.weight', [h,l]],
    sharedIn: ['mlp.shared_experts.fc_1.weight', [s,h]], sharedOut: ['mlp.shared_experts.fc_2.weight', [h,s]]
  };
  return Object.fromEntries(Object.entries(roles).map(([role,[suffix,shape]]) => {
    const spec = unique(tensors.filter(t => t.name.endsWith(suffix) && String(t.shape) === String(shape)), suffix);
    return [role,spec];
  }));
}

function expertSpecs(catalog, layer) {
  const tensors = [...catalog.tensors.values()].filter(t => inLayer(t, layer));
  function matrix(rows, cols) {
    // Normalize adjacent expert/row dimensions without changing byte order.
    function matches(t,width) {
      return String(t.shape) === String([dims.experts,rows,width]) ||
        String(t.shape) === String([dims.experts*rows,width]);
    }
    const weight = unique(tensors.filter(t => t.dtype === 'U32' && matches(t,cols/8)), `Q4 ${rows} × ${cols}`);
    const prefix = weight.name.replace(/(?:[._]weight)$/, '');
    function sidecar(suffix) {
      const candidates = tensors.filter(t => ['F32','F16','BF16'].includes(t.dtype) && matches(t,cols/32));
      const named = candidates.filter(t => [prefix+'.'+suffix, prefix+'_'+suffix, weight.name+'_'+suffix].includes(t.name));
      const role = suffix === 'scales' ? /(?:^|[._])scale(?:s)?(?:[._]|$)/i : /(?:^|[._])bias(?:es)?(?:[._]|$)/i;
      const spec = unique(named.length ? named : candidates.filter(t => role.test(t.name)),prefix+'.'+suffix);
      return {...spec,shape:[dims.experts,rows,cols/32]};
    }
    return {weight:{...weight,shape:[dims.experts,rows,cols/8]}, scales:sidecar('scales'), biases:sidecar('biases')};
  }
  return [matrix(dims.inner, dims.latent), matrix(dims.latent, dims.inner)];
}

async function fetchExpert(specs, id) {
  const matrices = await Promise.all(specs.map(async ({weight, scales, biases}) => {
    const [w,s,b] = await Promise.all([weight,scales,biases].map(t => tensorPart(t,id)));
    const words = new Uint32Array(w);
    const scale = floats(s,scales.dtype), bias = floats(b,biases.dtype);
    const packed = new Uint32Array(scale.length * 6);
    const affine = new Float32Array(packed.buffer);
    for (let g=0; g<scale.length; g++) {
      packed.set(words.subarray(g*4,g*4+4), g*6);
      affine[g*6+4] = scale[g];
      affine[g*6+5] = bias[g];
    }
    return {packed, bytes:w.byteLength+s.byteLength+b.byteLength};
  }));
  const first = matrices[0].packed;
  const packed = new Uint32Array(first.length + matrices[1].packed.length);
  packed.set(first);
  packed.set(matrices[1].packed,first.length);
  return {packed, bytes:matrices[0].bytes + matrices[1].bytes};
}

function sourceExpertSpecs(catalog, layer) {
  const tensors = [...catalog.tensors.values()].filter(t => inLayer(t,layer));
  return ['experts.experts.weight','experts.output_experts.weight'].map((suffix,i) => {
    const shape = [dims.experts, i ? dims.latent : dims.inner, i ? dims.inner : dims.latent];
    return unique(tensors.filter(t => t.name.endsWith(suffix) && String(t.shape) === String(shape)),suffix);
  });
}

// Affine min/max quantization fitted independently on each 32-value row group.
// This is a separate experimental profile from OVH's published MLX conversion.
function quantizeGroups(values) {
  if (values.length % 32) throw Error('Groupe Q4 incomplet.');
  const words = new Uint32Array(values.length / 32 * 6);
  const affine = new Float32Array(words.buffer);
  for (let start=0, g=0; start<values.length; start+=32, g+=6) {
    let lo=Infinity, hi=-Infinity;
    for (let i=0; i<32; i++) {
      lo=Math.min(lo,values[start+i]);
      hi=Math.max(hi,values[start+i]);
    }
    const scale=(hi-lo)/15;
    affine[g+4]=scale;
    affine[g+5]=lo;
    for (let i=0; i<32; i++) {
      const q=scale ? Math.min(15,Math.max(0,Math.round((values[start+i]-lo)/scale))) : 0;
      words[g+(i>>>3)] |= q << (4*(i%8));
    }
  }
  return words;
}

async function quantizeExpert(specs, id) {
  const segments = await Promise.all(specs.map(async t => {
    const buf = await tensorPart(t,id);
    return {packed:quantizeGroups(floats(buf,t.dtype)),bytes:buf.byteLength};
  }));
  const packed = new Uint32Array(segments[0].packed.length+segments[1].packed.length);
  packed.set(segments[0].packed);
  packed.set(segments[1].packed,segments[0].packed.length);
  return {packed,bytes:segments[0].bytes+segments[1].bytes};
}
