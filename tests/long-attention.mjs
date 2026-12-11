// Hardware regression. In the local chat's browser console run
// await (await import('./tests/long-attention.mjs')).checkLongAttention()
import { kernels } from '../shaders.js';

export async function checkLongAttention(count = 32768) {
  if (!Number.isInteger(count) || count < 513 || count > 32768)
    throw Error('Choisir entre 513 et 32 768 positions.');
  const adapter = await navigator.gpu.requestAdapter();
  const wide =
    adapter.features.has('subgroups') &&
    navigator.gpu.wgslLanguageFeatures.has('subgroup_id');
  const bytes = count * 3072 * 4;
  const device = await adapter.requestDevice({
    requiredFeatures: wide ? ['subgroups'] : [],
    requiredLimits: {
      maxStorageBufferBindingSize: Math.max(bytes, 128 * 2 ** 20),
      maxBufferSize: Math.max(bytes, 256 * 2 ** 20),
    },
  });
  try {
    function buffer(n) {
      return device.createBuffer({
        size: n,
        usage:
          GPUBufferUsage.STORAGE |
          GPUBufferUsage.COPY_SRC |
          GPUBufferUsage.COPY_DST,
      });
    }
    function upload(values) {
      const b = buffer(values.byteLength);
      device.queue.writeBuffer(b, 0, values);
      return b;
    }
    const pos = upload(new Uint32Array([count - 1]));
    const projection = new Float32Array(11776);
    for (let h = 0; h < 48; h++)
      projection.fill((h % 4) + 1, h * 128, (h + 1) * 128);
    const big = upload(projection),
      small = upload(new Float32Array(132));
    const params = upload(new Uint32Array([0, 0, 64]));
    const fixed = new Float32Array(112);
    for (let h = 0; h < 48; h++) fixed[64 + h] = 0.02 * (1 + (h % 4));
    const bank = upload(fixed),
      kv = buffer(bytes),
      query = buffer(48 * 128 * 4),
      scores = buffer(count * 48 * 4);
    const parts = buffer(4608 * 4 * Math.ceil(count / 128)),
      output = buffer(4608 * 4);
    const init = `
      @group(0) @binding(0) var<storage,read_write> kv:array<f32>;
      @group(0) @binding(1) var<storage,read> pos:array<u32>;
      @compute @workgroup_size(64) fn main(@builtin(global_invocation_id) g:vec3u){
        let t=g.y;let j=g.x;let dst=t*3072u+j;
        if(j<1536u){kv[dst]=select(-1.0,1.0,(t&1u)==1u);}
        else {let n=(j-1536u)%128u;
          kv[dst]=f32(t%7u)-3.0+f32(n%11u)/7.0+select(0.0,2000.0,t==pos[0]);}
      }`;
    const encoder = device.createCommandEncoder(),
      pass = encoder.beginComputePass();
    async function dispatch(source, bindings, nx, ny = 1) {
      const pipeline = await device.createComputePipelineAsync({
        layout: 'auto',
        compute: {
          module: device.createShaderModule({ code: source }),
          entryPoint: 'main',
        },
      });
      const group = device.createBindGroup({
        layout: pipeline.getBindGroupLayout(0),
        entries: bindings.map((buffer, binding) => ({
          binding,
          resource: { buffer },
        })),
      });
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, group);
      pass.dispatchWorkgroups(nx, ny);
    }
    await dispatch(init, [kv, pos], 48, count);
    if (wide) {
      await dispatch(kernels.aQuery.source, [big, bank, params, query], 48);
      await dispatch(
        kernels.aScoreWide.source,
        [query, kv, bank, params, pos, scores],
        48,
        Math.ceil(count / 8),
      );
    } else {
      await dispatch(
        kernels.aScore.source,
        [big, kv, bank, params, pos, scores],
        48,
        count,
      );
    }
    await dispatch(kernels.aSoftmaxLong.source, [scores, pos], 48);
    await dispatch(
      kernels.aOutPart.source,
      [scores, kv, small, pos, parts],
      72,
      Math.ceil(count / 128),
    );
    await dispatch(kernels.aOutFinal.source, [parts, big, pos, output], 72);
    pass.end();
    const read = device.createBuffer({
      size: 4608 * 4,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    encoder.copyBufferToBuffer(output, 0, read, 0, read.size);
    device.queue.submit([encoder.finish()]);
    await read.mapAsync(GPUMapMode.READ);
    const actual = new Float32Array(read.getMappedRange());
    // Double-precision oracle for the positive and negative key rows. The
    // large value in the very last row makes missing that row observable.
    const mean = Array.from({ length: 4 }, (_, h) => {
      const q = h + 1,
        scale = (q / Math.sqrt(q * q + 1e-6)) * fixed[64 + h] * Math.log(count);
      const logit = 150 * Math.tanh(scale / 150);
      let sum = 0,
        denom = 0;
      for (let t = 0; t < count; t++) {
        const weight = Math.exp((t % 2 ? 1 : -1) * logit);
        sum += weight * ((t % 7) - 3 + (t === count - 1 ? 2000 : 0));
        denom += weight;
      }
      return sum / denom;
    });
    const gate = 1.15 / (1 + Math.exp(-1.15));
    let maxAbsoluteError = 0;
    for (let i = 0; i < actual.length; i++) {
      const n = i % 128,
        h = Math.floor(i / 128) % 3;
      const expected = gate * (mean[h] - 0.5 * mean[3] + (0.5 * (n % 11)) / 7);
      maxAbsoluteError = Math.max(
        maxAbsoluteError,
        Math.abs(expected - actual[i]),
      );
    }
    if (!(maxAbsoluteError < 2e-4))
      throw Error('Attention longue incorrecte, écart ' + maxAbsoluteError);
    return {
      positions: count,
      outputChannels: actual.length,
      maxAbsoluteError,
      wide,
    };
  } finally {
    device.destroy();
  }
}
