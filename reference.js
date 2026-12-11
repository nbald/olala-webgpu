// CPU reference for the output of OlalaMoE.forward (before residual update).
function makeInput(seed, size) {
  let state = seed >>> 0;
  return Float32Array.from({length:size}, () => {
    state = (Math.imul(1664525,state) + 1013904223) >>> 0;
    return (state / 4294967296 * 2 - 1) * Math.sqrt(3);
  });
}

function chooseExperts(logits, bias, k = dims.k) {
  const scores = Array.from(logits, x => 1 / (1 + Math.exp(-x)));
  const ids = scores.map((_,i) => i)
    .sort((a,b) => (scores[b]+bias[b]) - (scores[a]+bias[a]) || a-b).slice(0,k);
  const total = ids.reduce((sum,i) => sum + scores[i],0);
  return {ids, weights:Float32Array.from(ids, i => 2.45 * scores[i] / (total + 1e-20))};
}

function denseCPU(matrix, x, reluSquare = false) {
  const out = new Float32Array(matrix.length / x.length);
  for (let r=0; r<out.length; r++) {
    let sum = 0;
    for (let c=0; c<x.length; c++) sum += matrix[r*x.length+c] * x[c];
    out[r] = reluSquare ? Math.max(0,sum) ** 2 : sum;
  }
  return out;
}

function quantCPU(packed, start, rows, x, reluSquare) {
  const values = new Float32Array(packed.buffer, packed.byteOffset, packed.length);
  const out = new Float32Array(rows);
  let group = start;
  for (let r=0; r<rows; r++) {
    let sum = 0;
    for (let c=0; c<x.length; c+=32, group+=6) {
      const scale = values[group+4], bias = values[group+5];
      for (let j=0; j<32; j++) {
        const q = (packed[group + (j >>> 3)] >>> (4 * (j % 8))) & 15;
        sum += (scale * q + bias) * x[c+j];
      }
    }
    out[r] = reluSquare ? Math.max(0,sum) ** 2 : sum;
  }
  return out;
}

function expertCPU(packed, latent) {
  const second = dims.inner * dims.latent / 32 * 6;
  const h = quantCPU(packed,0,dims.inner,latent,true);
  return quantCPU(packed,second,dims.latent,h,false);
}

function combineCPU(fixed,x,outputs,weights) {
  const mix = new Float32Array(dims.latent);
  outputs.forEach((y,slot) => {
    for (let i=0; i<mix.length; i++) mix[i] += weights[slot] * y[i];
  });
  const out = denseCPU(fixed.latentOut,mix);
  const shared = denseCPU(fixed.sharedOut,denseCPU(fixed.sharedIn,x,true));
  shared.forEach((v,i) => { out[i] += v; });
  return out;
}

function referenceBlock(fixed, x, getExpert) {
  const route = chooseExperts(denseCPU(fixed.gate,x), fixed.bias);
  const latent = denseCPU(fixed.latentIn,x);
  return combineCPU(fixed,x,route.ids.map(id => expertCPU(getExpert(id),latent)),route.weights);
}

async function compareBF16(specs,fixed,x,route,getPacked,quantizedOutput) {
  const latent = denseCPU(fixed.latentIn,x);
  const jobs = route.ids.map(async id => {
    const [w1,w2] = await Promise.all(specs.map(async t => floats(await tensorPart(t,id),t.dtype)));
    const out = denseCPU(w2,denseCPU(w1,latent,true));
    return {out,id,relativeL2:relativeError(expertCPU(getPacked(id),latent),out)};
  });
  const results = await Promise.all(jobs);
  const out = combineCPU(fixed,x,results.map(r => r.out),route.weights);
  return {blockRelativeL2:relativeError(quantizedOutput,out),
    experts:results.map(({id,relativeL2}) => ({id,relativeL2}))};
}

function relativeError(actual, expected) {
  let error = 0, norm = 0;
  for (let i=0; i<expected.length; i++) {
    error += (actual[i]-expected[i]) ** 2;
    norm += expected[i] ** 2;
  }
  return Math.sqrt(error / Math.max(norm, 1e-30));
}
