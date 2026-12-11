// Run from a browser on the demo origin. GPU timestamps exclude pipeline
// compilation, CPU submission time, and weight transfer.
import { kernels } from '../shaders.js';
import { matSubgroupSource } from '../gpu-matvec.js';

export async function benchmarkMatvec() {
  const adapter = await navigator.gpu.requestAdapter();
  const device = await adapter.requestDevice({
    requiredFeatures: ['subgroups', 'timestamp-query'],
  });
  const rows = 8192,
    cols = 1536,
    repetitions = 8;
  const store =
    GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC;
  function upload(array) {
    const buffer = device.createBuffer({
      size: array.byteLength,
      usage: store,
    });
    device.queue.writeBuffer(buffer, 0, array);
    return buffer;
  }
  try {
    const response = await fetch('/model/head/0');
    if (!response.ok) throw Error('Projection du vocabulaire indisponible');
    const weights = upload(await response.arrayBuffer());
    const x = upload(
      Float32Array.from({ length: cols }, (_, i) => Math.sin(i / 19)),
    );
    const params = upload(
      new Uint32Array([8, cols, 0, rows * 384, rows * (384 + 12), 0, 0, 0]),
    );
    const timings = device.createQuerySet({ type: 'timestamp', count: 2 });
    const resolved = device.createBuffer({
      size: 16,
      usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC,
    });
    const read = device.createBuffer({
      size: rows * 4,
      usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    });
    const cases = [];
    for (const [name, code, groups] of [
      ['baseline', kernels.mat.source, rows],
      ['subgroups', matSubgroupSource, rows / 4],
    ]) {
      const module = device.createShaderModule({ code });
      const warnings = (await module.getCompilationInfo()).messages.filter(
        (m) => m.type === 'error',
      );
      if (warnings.length)
        throw Error(
          warnings.map((m) => m.lineNum + ' ' + m.message).join('\n'),
        );
      const pipeline = await device.createComputePipelineAsync({
        layout: 'auto',
        compute: { module, entryPoint: 'main' },
      });
      const output = device.createBuffer({ size: rows * 4, usage: store });
      const bindGroup = device.createBindGroup({
        layout: pipeline.getBindGroupLayout(0),
        entries: [weights, x, output, params].map((buffer, binding) => ({
          resource: { buffer },
          binding,
        })),
      });
      cases.push({ name, pipeline, output, bindGroup, groups, ms: [] });
    }
    for (let trial = 0; trial < 7; trial++)
      for (const c of trial % 2 ? cases.toReversed() : cases) {
        const e = device.createCommandEncoder(),
          p = e.beginComputePass({
            timestampWrites: {
              querySet: timings,
              beginningOfPassWriteIndex: 0,
              endOfPassWriteIndex: 1,
            },
          });
        p.setPipeline(c.pipeline);
        p.setBindGroup(0, c.bindGroup);
        for (let i = 0; i < repetitions; i++) p.dispatchWorkgroups(c.groups);
        p.end();
        e.resolveQuerySet(timings, 0, 2, resolved, 0);
        e.copyBufferToBuffer(resolved, 0, read, 0, 16);
        device.queue.submit([e.finish()]);
        await read.mapAsync(GPUMapMode.READ, 0, 16);
        const ts = new BigUint64Array(read.getMappedRange(0, 16));
        if (trial) c.ms.push(Number(ts[1] - ts[0]) / 1e6 / repetitions);
        read.unmap();
      }
    const vectors = [];
    for (const c of cases) {
      const e = device.createCommandEncoder();
      e.copyBufferToBuffer(c.output, 0, read, 0, rows * 4);
      device.queue.submit([e.finish()]);
      await read.mapAsync(GPUMapMode.READ);
      vectors.push(new Float32Array(read.getMappedRange().slice(0)));
      read.unmap();
    }
    let error = 0,
      norm = 0;
    vectors[0].forEach((v, i) => {
      error += (v - vectors[1][i]) ** 2;
      norm += v * v;
    });
    const relativeL2 = Math.sqrt(error / norm);
    if (!(relativeL2 < 1e-4)) throw Error('Divergence GEMV ' + relativeL2);
    return {
      rows,
      cols,
      relativeL2,
      gpuMilliseconds: Object.fromEntries(
        cases.map((c) => [c.name, c.ms.toSorted((a, b) => a - b)]),
      ),
    };
  } finally {
    device.destroy();
  }
}
