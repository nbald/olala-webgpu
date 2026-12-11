// From the project directory: xvfb-run -a node tests/kv-fp8.mjs [--gles]
// The fixture runs the real shader sources without downloading model weights.
import { kernels, kvShaderSource } from '../shaders.js';

const WIDTH = 128,
  HEADS = 12,
  QUERIES = 48;
const ROW = 2 * WIDTH * HEADS,
  PACKED_ROW = ROW + 4 * HEADS,
  OUTPUT = 36 * WIDTH;

// Enumerate E4M3FN's finite magnitudes mathematically. Searching this table is
// intentionally independent of the shader's FP32 bit manipulation.
const positive = Array.from({ length: 127 }, (_, i) =>
  i < 8 ? i / 512 : (1 + (i % 8) / 8) * 2 ** ((i >> 3) - 7),
);
function encode(value) {
  if (Number.isNaN(value)) return 127;
  const sign = value < 0 || Object.is(value, -0) ? 128 : 0,
    x = Math.abs(value);
  if (x >= 448) return sign | 126;
  let lo = 0,
    hi = 126;
  while (lo + 1 < hi) {
    const mid = (lo + hi) >> 1;
    if (positive[mid] <= x) lo = mid;
    else hi = mid;
  }
  const a = x - positive[lo],
    b = positive[hi] - x;
  return sign | (a < b || (a === b && lo % 2 === 0) ? lo : hi);
}
function decode(code) {
  return (code & 128 ? -1 : 1) * positive[code & 127];
}

function quantizeRow(row) {
  const packed = new Uint8Array(PACKED_ROW),
    scales = new DataView(packed.buffer);
  const decoded = new Float32Array(ROW);
  for (let h = 0; h < HEADS; h++) {
    const start = h * WIDTH,
      vStart = HEADS * WIDTH + start;
    let peak = 0;
    for (let n = 0; n < WIDTH; n++)
      peak = Math.max(peak, Math.abs(row[vStart + n]));
    const scale = peak === 0 ? 1 : Math.fround(peak / 448);
    scales.setFloat32(ROW + 4 * h, scale, true);
    for (let n = 0; n < WIDTH; n++) {
      const k = start + n,
        v = vStart + n;
      packed[k] = encode(row[k]);
      packed[v] = encode(Math.fround(row[v] / scale));
      decoded[k] = decode(packed[k]);
      decoded[v] = Math.fround(decode(packed[v]) * scale);
    }
  }
  return { packed, decoded };
}

function compare(actual, expected, name, limit) {
  let max = 0,
    index = -1,
    squared = 0,
    norm = 0;
  for (let i = 0; i < actual.length; i++) {
    const err = Math.abs(actual[i] - expected[i]);
    if (!Number.isFinite(err)) throw Error(name + ' non-finite at ' + i);
    if (err > max) {
      max = err;
      index = i;
    }
    squared += err * err;
    norm += expected[i] * expected[i];
  }
  if (max > limit)
    throw Error(
      name +
        ' max error ' +
        max +
        ' at ' +
        index +
        ' (GPU ' +
        actual[index] +
        ', expected ' +
        expected[index] +
        ')',
    );
  return {
    maxAbs: max,
    relativeL2: Math.sqrt(squared / Math.max(norm, 1e-30)),
  };
}

async function gpuTools(device) {
  const pipelines = new Map();
  function buffer(bytes) {
    return device.createBuffer({
      size: bytes,
      usage:
        GPUBufferUsage.STORAGE |
        GPUBufferUsage.COPY_SRC |
        GPUBufferUsage.COPY_DST,
    });
  }
  function upload(values) {
    const result = buffer(values.byteLength);
    device.queue.writeBuffer(result, 0, values);
    return result;
  }
  async function dispatch(name, format, args, x, y = 1) {
    const key = name + format;
    let p = pipelines.get(key);
    if (!p) {
      const source = kvShaderSource(name, kernels[name].source, format);
      const module = device.createShaderModule({ label: key, code: source });
      const errors = (await module.getCompilationInfo()).messages.filter(
        (e) => e.type === 'error',
      );
      if (errors.length)
        throw Error(
          key +
            ': ' +
            errors.map((e) => e.lineNum + ' ' + e.message).join('\n'),
        );
      const smallGroups =
        Math.min(
          device.limits.maxComputeInvocationsPerWorkgroup,
          device.limits.maxComputeWorkgroupSizeX,
        ) < 256;
      p = await device.createComputePipelineAsync({
        label: key,
        layout: 'auto',
        compute: {
          module,
          entryPoint: 'main',
          ...(name === 'aSoftmaxLong' && smallGroups
            ? { constants: { lanes: 128 } }
            : {}),
        },
      });
      pipelines.set(key, p);
    }
    const group = device.createBindGroup({
      layout: p.getBindGroupLayout(0),
      entries: args.map((b, binding) => ({ binding, resource: { buffer: b } })),
    });
    const cmd = device.createCommandEncoder(),
      pass = cmd.beginComputePass();
    pass.setPipeline(p);
    pass.setBindGroup(0, group);
    pass.dispatchWorkgroups(x, y);
    pass.end();
    device.queue.submit([cmd.finish()]);
  }
  async function read(buf, Type = Float32Array) {
    const output = device.createBuffer({
      size: buf.size,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    try {
      const cmd = device.createCommandEncoder();
      cmd.copyBufferToBuffer(buf, 0, output, 0, buf.size);
      device.queue.submit([cmd.finish()]);
      await output.mapAsync(GPUMapMode.READ);
      return new Type(output.getMappedRange().slice(0));
    } finally {
      output.destroy();
    }
  }
  return { buffer, upload, dispatch, read };
}

async function checkPacking(gpu) {
  // A peak of 448 fixes the first four V scales at one, so each even/odd
  // midpoint is exercised exactly. Other heads stress very small amplitudes,
  // non-power-of-two scales and an all-zero V head sharing the same KV row.
  const edges = [0, 1 / 2048, -1 / 2048, 448, -448, 447, -447];
  for (let i = 0; i < 126; i++) {
    const mid = (positive[i] + positive[i + 1]) / 2;
    edges.push(mid, -mid);
    if (i % 2 === 0) edges.push(positive[i], -positive[i]);
  }
  const projection = new Float32Array(11776);
  for (let j = 0; j < 512; j++) {
    const rank = Math.floor(j / WIDTH),
      n = j % WIDTH;
    projection[6144 + j] = (((j * 17) % 53) - 26) / 19;
    projection[6656 + j] =
      n === 127
        ? rank % 2
          ? -448
          : 448
        : edges[(rank * 127 + n) % edges.length];
  }
  const gains = [
    1,
    1,
    1,
    1,
    2 ** -22,
    2 ** -16,
    0.19,
    3.25,
    9,
    2 ** -20,
    1.375,
    0,
  ].map(Math.fround);
  const small = new Float32Array(132),
    prev = new Float32Array(ROW);
  const bank = new Uint32Array(64),
    kFactors = new Float32Array(WIDTH).fill(1);
  // Leave K in direct E4M3FN and exceed its finite range in a few lanes.
  const bwords = new Uint16Array(bank.buffer);
  for (let n = 0; n < 4; n++) {
    bwords[n] = 0x4400;
    kFactors[n] = 513;
  }
  for (let h = 0; h < HEADS; h++) {
    small[h * 4 + (h % 4)] = 4;
    small[48 + h * 4 + (h % 4)] = 4 * gains[h];
    for (let j = 0; j < WIDTH; j++) {
      prev[h * WIDTH + j] = ((j % 11) - 5) / 13;
      prev[1536 + h * WIDTH + j] = (((j % 19) - 9) / 13) * gains[h];
    }
  }
  const common = [
    gpu.upload(projection),
    gpu.upload(small),
    gpu.upload(bank),
    gpu.upload(new Uint32Array([0, 0])),
  ];
  let nbytes = 0,
    tinyValuesPreserved = 0,
    saturatedKeys = 0;
  for (const pos of [0, 1]) {
    const posBuffer = gpu.upload(new Uint32Array([pos]));
    const previous = gpu.upload(prev);
    const fp32 = gpu.buffer(ROW * 3 * 4);
    await gpu.dispatch(
      'aKV',
      'fp32',
      [...common, posBuffer, previous, fp32],
      HEADS,
    );
    const floats = (await gpu.read(fp32)).subarray(pos * ROW, (pos + 1) * ROW);
    const oracle = new Float32Array(ROW);
    for (let h = 0; h < HEADS; h++) {
      let norm = 0;
      for (let j = 0; j < WIDTH; j++) {
        const i = h * WIDTH + j,
          rank = (h % 4) * WIDTH + j;
        const k = projection[6144 + rank],
          v = Math.fround(projection[6656 + rank] * gains[h]);
        oracle[i] = pos ? (k + prev[i]) / 2 : k;
        oracle[1536 + i] = pos ? (v + prev[1536 + i]) / 2 : v;
        norm += oracle[i] ** 2;
      }
      const inv = 1 / Math.sqrt(norm / WIDTH + 1e-6);
      for (let j = 0; j < WIDTH; j++)
        oracle[h * WIDTH + j] *= inv * kFactors[j];
    }
    compare(floats, oracle, 'aKV FP32', 3e-4);
    const reference = quantizeRow(floats).packed;
    for (let i = 0; i < HEADS * WIDTH; i++) {
      if (Math.abs(floats[i]) > 448 && (reference[i] & 127) === 126)
        saturatedKeys++;
      if (
        floats[1536 + i] !== 0 &&
        (encode(floats[1536 + i]) & 127) === 0 &&
        (reference[1536 + i] & 127) !== 0
      )
        tinyValuesPreserved++;
    }
    const packed = gpu.buffer(PACKED_ROW * 3);
    // Independent dispatches start with varying sentinels. Neighbouring bytes
    // and the untouched guard rows detect both missing writes and bad offsets.
    for (const sentinel of [0x55, 0xaa, 0xcc]) {
      const seed = gpu.upload(prev);
      const initial = new Uint8Array(PACKED_ROW * 3).fill(sentinel);
      const src = gpu.upload(initial);
      const cmd = gpu.device.createCommandEncoder();
      cmd.copyBufferToBuffer(src, 0, packed, 0, packed.size);
      gpu.device.queue.submit([cmd.finish()]);
      src.destroy();
      await gpu.dispatch(
        'aKV',
        'fp8',
        [...common, posBuffer, seed, packed],
        HEADS,
      );
      const raw = await gpu.read(packed, Uint8Array);
      const gpuScales = new Float32Array(
        raw.buffer,
        pos * PACKED_ROW + ROW,
        HEADS,
      );
      const referenceScales = new Float32Array(reference.buffer, ROW, HEADS);
      // Shader division can round scale one ULP away from CPU division. Check
      // the scale numerically, then compare codes using the actual stored scale.
      const gpuScaleBits = new Uint32Array(
        raw.buffer,
        pos * PACKED_ROW + ROW,
        HEADS,
      );
      const referenceScaleBits = new Uint32Array(reference.buffer, ROW, HEADS);
      for (let h = 0; h < HEADS; h++) {
        if (
          !Number.isFinite(gpuScales[h]) ||
          gpuScales[h] <= 0 ||
          Math.abs(gpuScaleBits[h] - referenceScaleBits[h]) > 2 ||
          (gains[h] === 0 && gpuScales[h] !== 1)
        )
          throw Error(
            'aKV scale head ' +
              h +
              ' GPU ' +
              gpuScales[h] +
              ' expected ' +
              referenceScales[h],
          );
      }
      for (let i = 0; i < raw.length; i++) {
        const idx = i - pos * PACKED_ROW;
        if (idx >= ROW && idx < PACKED_ROW) continue;
        let expected = sentinel;
        if (idx >= 0 && idx < HEADS * WIDTH) expected = reference[idx];
        if (idx >= HEADS * WIDTH && idx < ROW) {
          const h = Math.floor((idx - HEADS * WIDTH) / WIDTH);
          const scale = gpuScales[h];
          const normalized = Math.fround(floats[idx] / scale);
          expected = encode(normalized);
          if (raw[i] !== expected && !Number.isInteger(Math.log2(scale))) {
            // A second non-power-of-two WGSL division can straddle a midpoint.
            // Only accept a neighbouring code at such a midpoint, within the
            // division tolerance. Binary-scale fixtures still require exact ties.
            const adjacent =
              Math.abs(raw[i] - expected) === 1 &&
              raw[i] >> 7 === expected >> 7;
            const boundary = (decode(raw[i]) + decode(expected)) / 2;
            if (
              adjacent &&
              Math.abs(normalized - boundary) <=
                Math.max(2 ** -126, Math.abs(normalized)) * 3 * 2 ** -23
            )
              continue;
          }
        }
        if (raw[i] !== expected)
          throw Error(
            'aKV FP8 position ' +
              pos +
              ' byte ' +
              i +
              ': ' +
              raw[i] +
              ' expected ' +
              expected,
          );
      }
      nbytes += PACKED_ROW;
      seed.destroy();
    }
    for (const b of [packed, previous, fp32, posBuffer]) b.destroy();
  }
  for (const b of common) b.destroy();
  if (!tinyValuesPreserved || !saturatedKeys)
    throw Error('KV fixture missed a scale or saturation edge.');
  return {
    bytesCompared: nbytes,
    edgeInputs: edges.length,
    tinyValuesPreserved,
    saturatedKeys,
  };
}

function attentionFixture(count) {
  const big = new Float32Array(11776),
    small = new Float32Array(132),
    bank = new Float32Array(112);
  for (let h = 0; h < QUERIES; h++) {
    bank[64 + h] = 0.22 + (h % 6) * 0.04;
    for (let n = 0; n < WIDTH; n++)
      big[h * WIDTH + n] = (((h * 13 + n * 7) % 23) - 11) / 9;
  }
  for (let i = 0; i < OUTPUT; i++) big[7168 + i] = ((i % 17) - 8) / 15;
  for (let h = 0; h < HEADS; h++) small[120 + h] = ((h % 7) - 3) / 6;
  const shapes = 8,
    pattern = (t) => (t === count - 1 ? 7 : t % 7);
  const rows = Array.from({ length: shapes }, (_, pat) =>
    Float32Array.from({ length: ROW }, (_, i) => {
      const val =
        ((((pat + 5) * ((i % 13) + 1) + Math.floor(i / 128) * 7) % 37) - 18) /
        7.7;
      return val + (pat === 7 ? (i < 1536 ? 0.75 : 8) : 0);
    }),
  );
  return { big, small, bank, rows, pattern };
}

function oracle(count, fixture, rows) {
  const { big, small, bank, pattern } = fixture;
  const byPattern = rows.map(() => new Float64Array(QUERIES));
  const weights = rows.map(() => new Float64Array(QUERIES));
  const counts = rows.map(() => 0);
  for (let t = 0; t < count; t++) counts[pattern(t)]++;
  for (let h = 0; h < QUERIES; h++) {
    let norm = 0;
    for (let n = 0; n < WIDTH; n++) norm += big[h * WIDTH + n] ** 2;
    const scale =
      (bank[64 + h] * Math.log(count)) /
      (WIDTH * Math.sqrt(norm / WIDTH + 1e-6));
    let sum = 0;
    for (let p = 0; p < rows.length; p++) {
      let dot = 0;
      for (let n = 0; n < WIDTH; n++)
        dot += big[h * WIDTH + n] * rows[p][(h >> 2) * WIDTH + n];
      const score = 150 * Math.tanh((dot * scale) / 150);
      byPattern[p][h] = score;
      weights[p][h] = Math.exp(score);
      sum += counts[p] * weights[p][h];
    }
    for (const w of weights) w[h] /= sum;
  }
  const scores = new Float32Array(count * QUERIES);
  for (let t = 0; t < count; t++)
    scores.set(byPattern[pattern(t)], t * QUERIES);
  const tiles = Math.ceil(count / 128),
    parts = new Float32Array(tiles * OUTPUT),
    output = new Float32Array(OUTPUT);
  for (let tile = 0; tile < tiles; tile++) {
    const local = rows.map(() => 0);
    for (let t = tile * 128; t < Math.min(count, (tile + 1) * 128); t++)
      local[pattern(t)]++;
    for (let i = 0; i < OUTPUT; i++) {
      const sig = Math.floor(i / WIDTH),
        head = Math.floor(sig / 3),
        q = head * 4 + (sig % 3);
      const lambda = 1 / (1 + Math.exp(-small[120 + head]));
      let sum = 0;
      for (let p = 0; p < rows.length; p++)
        sum +=
          local[p] *
          (weights[p][q] - lambda * weights[p][head * 4 + 3]) *
          rows[p][1536 + head * WIDTH + (i % WIDTH)];
      parts[tile * OUTPUT + i] = sum;
      const gate = big[7168 + i] + 1.15;
      output[i] += (sum * gate) / (1 + Math.exp(-gate));
    }
  }
  return { scores, parts, output };
}

async function checkAttention(gpu, count, wide) {
  const fixture = attentionFixture(count);
  const big = gpu.upload(fixture.big),
    small = gpu.upload(fixture.small),
    bank = gpu.upload(fixture.bank),
    params = gpu.upload(new Uint32Array([0, 0, 64])),
    pos = gpu.upload(new Uint32Array([count - 1]));
  let fp32Output;
  const results = { positions: count };
  for (const format of ['fp32', 'fp8']) {
    const packed = format === 'fp8';
    const quantized = packed ? fixture.rows.map(quantizeRow) : null;
    const stride = packed ? PACKED_ROW : ROW;
    const array = packed
      ? new Uint8Array(stride * count)
      : new Float32Array(stride * count);
    for (let t = 0; t < count; t++) {
      const p = fixture.pattern(t);
      array.set(packed ? quantized[p].packed : fixture.rows[p], t * stride);
    }
    const expected = oracle(
      count,
      fixture,
      packed ? quantized.map((x) => x.decoded) : fixture.rows,
    );
    const kv = gpu.upload(array),
      scores = gpu.buffer(count * QUERIES * 4),
      query = gpu.buffer(QUERIES * WIDTH * 4),
      parts = gpu.buffer(Math.ceil(count / 128) * OUTPUT * 4),
      output = gpu.buffer(OUTPUT * 4);
    const result = (results[format] = {});
    await gpu.dispatch(
      'aScore',
      format,
      [big, kv, bank, params, pos, scores],
      QUERIES,
      count,
    );
    result.score = compare(
      await gpu.read(scores),
      expected.scores,
      format + ' score',
      3e-5,
    );
    if (wide) {
      await gpu.dispatch('aQuery', format, [big, bank, params, query], QUERIES);
      await gpu.dispatch(
        'aScoreWide',
        format,
        [query, kv, bank, params, pos, scores],
        QUERIES,
        Math.ceil(count / 8),
      );
      result.scoreWide = compare(
        await gpu.read(scores),
        expected.scores,
        format + ' scoreWide',
        3e-5,
      );
    }
    if (count > 512)
      await gpu.dispatch('aSoftmaxLong', format, [scores, pos], QUERIES);
    else await gpu.dispatch('aSoftmax', format, [scores, pos], 1);
    await gpu.dispatch(
      'aOutPart',
      format,
      [scores, kv, small, pos, parts],
      72,
      Math.ceil(count / 128),
    );
    result.partial = compare(
      await gpu.read(parts),
      expected.parts,
      format + ' outputPart',
      4e-5,
    );
    await gpu.dispatch('aOutFinal', format, [parts, big, pos, output], 72);
    result.tiled = compare(
      await gpu.read(output),
      expected.output,
      format + ' outputFinal',
      5e-5,
    );
    await gpu.dispatch(
      'aOut',
      format,
      [scores, kv, big, small, pos, output],
      72,
    );
    const actual = await gpu.read(output);
    result.direct = compare(actual, expected.output, format + ' output', 5e-5);
    if (packed)
      results.fp8VsFp32 = compare(
        actual,
        fp32Output,
        'quantization delta',
        Infinity,
      );
    else fp32Output = actual;
    for (const b of [kv, scores, query, parts, output]) b.destroy();
  }
  for (const b of [big, small, bank, params, pos]) b.destroy();
  return results;
}

export async function checkKVFP8(compat = false) {
  const adapter = await navigator.gpu.requestAdapter(
    compat ? { featureLevel: 'compatibility' } : {},
  );
  if (!adapter || adapter.info?.isFallbackAdapter)
    throw Error('Hardware adapter unavailable');
  const wide =
    adapter.features.has('subgroups') &&
    navigator.gpu.wgslLanguageFeatures.has('subgroup_id');
  const device = await adapter.requestDevice({
    requiredFeatures: wide ? ['subgroups'] : [],
  });
  try {
    const gpu = await gpuTools(device);
    gpu.device = device;
    device.pushErrorScope('validation');
    const packing = await checkPacking(gpu);
    const attention = [];
    for (const count of [11, 1027])
      attention.push(await checkAttention(gpu, count, wide));
    const err = await device.popErrorScope();
    if (err) throw Error(err.message);
    return {
      adapter: [
        adapter.info?.vendor,
        adapter.info?.architecture,
        adapter.info?.description,
      ],
      wide,
      packing,
      attention,
    };
  } finally {
    device.destroy();
  }
}

if (
  typeof process !== 'undefined' &&
  process.versions?.node &&
  process.argv[1] &&
  (await import('node:url')).pathToFileURL(process.argv[1]).href ===
    import.meta.url
) {
  const { createServer } = await import('node:http'),
    { once } = await import('node:events');
  const { mkdtemp, readFile, rm } = await import('node:fs/promises'),
    { spawn } = await import('node:child_process');
  const { tmpdir } = await import('node:os'),
    { join } = await import('node:path');
  const compat = process.argv.includes('--gles'),
    done = Promise.withResolvers();
  const root = new URL('../', import.meta.url);
  const server = createServer(async (req, res) => {
    if (req.url === '/done') {
      const chunks = [];
      for await (const chunk of req) chunks.push(chunk);
      res.end();
      done.resolve(JSON.parse(Buffer.concat(chunks)));
      return;
    }
    if (req.url === '/tests/kv-fp8.mjs' || req.url === '/shaders.js') {
      res.writeHead(200, { 'Content-Type': 'text/javascript' });
      res.end(await readFile(new URL(req.url.slice(1), root)));
      return;
    }
    res.writeHead(200, { 'Content-Type': 'text/html' });
    res.end(
      `<script type="module">try {const {checkKVFP8}=await import('/tests/kv-fp8.mjs');await fetch('/done',{method:'POST',body:JSON.stringify(await checkKVFP8(${compat}))})}catch(e){await fetch('/done',{method:'POST',body:JSON.stringify({error:e.stack||String(e)})})}</script>`,
    );
  });
  server.listen(0, '127.0.0.1');
  await once(server, 'listening');
  const profile = await mkdtemp(join(tmpdir(), 'olala-fp8-test-'));
  const args = [
    '--user-data-dir=' + profile,
    '--ozone-platform=x11',
    ...(compat
      ? ['--use-webgpu-adapter=opengles']
      : ['--enable-features=Vulkan', '--use-angle=vulkan']),
    '--no-first-run',
    '--no-default-browser-check',
    '--disable-background-networking',
    'http://127.0.0.1:' + server.address().port + '/',
  ];
  const chromium = spawn(process.env.CHROMIUM ?? 'chromium', args, {
      stdio: 'ignore',
    }),
    exit = once(chromium, 'exit');
  const timeout = setTimeout(
    () => done.reject(Error('GPU test timed out')),
    60000,
  );
  try {
    const result = await Promise.race([
      done.promise,
      exit.then(() => {
        throw Error('Chromium closed');
      }),
    ]);
    if (result.error) throw Error(result.error);
    console.log(JSON.stringify(result, null, 2));
  } finally {
    clearTimeout(timeout);
    chromium.kill('SIGTERM');
    await exit;
    server.closeAllConnections();
    server.close();
    await rm(profile, { recursive: true, force: true, maxRetries: 3 });
  }
}
