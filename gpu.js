const MATVEC = `
struct Params { cols:u32, packed:u32, offset:u32, activate:u32, dest:u32 }
@group(0) @binding(0) var<storage,read> words:array<u32>;
@group(0) @binding(1) var<storage,read> x:array<f32>;
@group(0) @binding(2) var<storage,read_write> y:array<f32>;
@group(0) @binding(3) var<storage,read> p:Params;
var<workgroup> sums:array<f32,64>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) row:vec3<u32>, @builtin(local_invocation_index) lane:u32) {
  var acc = 0.0;
  for (var c=lane; c<p.cols; c+=64u) {
    let i = row.x * p.cols + c;
    var w:f32;
    if (p.packed == 1u) {
      let g = p.offset + (i / 32u) * 6u;
      let q = (words[g + (i % 32u)/8u] >> ((i%8u)*4u)) & 15u;
      w = f32(q) * bitcast<f32>(words[g+4u]) + bitcast<f32>(words[g+5u]);
    } else {
      w = bitcast<f32>(words[i]);
    }
    acc += w * x[c];
  }
  sums[lane] = acc;
  workgroupBarrier();
  for (var stride=32u; stride>0u; stride/=2u) {
    if (lane<stride) { sums[lane] += sums[lane+stride]; }
    workgroupBarrier();
  }
  if (lane==0u) {
    let v = sums[0];
    y[p.dest+row.x] = select(v, max(0.0,v)*max(0.0,v), p.activate==1u);
  }
}`;

const MIX = `
@group(0) @binding(0) var<storage,read> outputs:array<f32>;
@group(0) @binding(1) var<storage,read> weights:array<f32>;
@group(0) @binding(2) var<storage,read_write> mix:array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id:vec3<u32>) {
  let n=arrayLength(&mix);
  if (id.x>=n) { return; }
  var sum=0.0;
  for (var j=0u; j<arrayLength(&weights); j++) { sum+=weights[j]*outputs[j*n+id.x]; }
  mix[id.x]=sum;
}`;
const ADD = `
@group(0) @binding(0) var<storage,read> routed:array<f32>;
@group(0) @binding(1) var<storage,read> sharedOut:array<f32>;
@group(0) @binding(2) var<storage,read_write> output:array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id:vec3<u32>) {
  if (id.x<arrayLength(&output)) { output[id.x]=routed[id.x]+sharedOut[id.x]; }
}`;

class BlockGPU {
  static async open() {
    const { openHardwareGPU } = await import('./adapter.js');
    const { device, info } = await openHardwareGPU(adapter => ({
      requiredFeatures: adapter.features.has('timestamp-query') ? ['timestamp-query'] : [],
      requiredLimits: { maxStorageBuffersPerShaderStage: 4 },
    }));
    const stamps = device.features.has('timestamp-query');
    try {
      const gpu = new BlockGPU(device);
      gpu.name = info.description || info.vendor || 'WebGPU';
      [gpu.mat,gpu.mix,gpu.add] = await Promise.all([MATVEC,MIX,ADD].map(async (code,i) => {
        const label = ['Projection','Mélange des experts','Addition'][i];
        const module = device.createShaderModule({label,code});
        const info = await module.getCompilationInfo();
        const error = info.messages.find(m => m.type === 'error');
        if (error) throw Error(`${label} WGSL · ligne ${error.lineNum} · ${error.message}`);
        return device.createComputePipelineAsync({label,layout:'auto',compute:{module,entryPoint:'main'}});
      }));
      if (stamps) {
        gpu.query = device.createQuerySet({type:'timestamp',count:4});
        gpu.times = device.createBuffer({size:32,usage:GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC});
      }
      return gpu;
    } catch (e) { device.destroy(); throw e; }
  }
  constructor(device) {
    this.device = device;
    this.params = new Map();
  }
  buffer(size) {
    return this.device.createBuffer({size,usage:GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST});
  }
  upload(data) {
    const b = this.buffer(data.byteLength);
    this.device.queue.writeBuffer(b,0,data);
    return b;
  }
  async read(buffer) {
    const copy = this.device.createBuffer({size:buffer.size,usage:GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ});
    try {
      const encoder = this.device.createCommandEncoder();
      encoder.copyBufferToBuffer(buffer,0,copy,0,buffer.size);
      this.device.queue.submit([encoder.finish()]);
      await copy.mapAsync(GPUMapMode.READ);
      return copy.getMappedRange().slice(0);
    } finally { copy.destroy(); }
  }
  prepare(fixed) {
    this.fixed = {};
    for (const key of ['gate','latentIn','latentOut','sharedIn','sharedOut']) this.fixed[key] = this.upload(fixed[key]);
    this.bias = fixed.bias;
    const {hidden:h,latent:l,inner:n,shared:s,experts:e,k} = dims;
    const lengths = {x:h,logits:e,latent:l,sharedH:s,sharedY:h,expertH:n,expertY:k*l,weights:k,mix:l,routed:h,out:h};
    this.scratch = Object.fromEntries(Object.entries(lengths).map(([key,size]) => [key,this.buffer(size*4)]));
  }
  dispatch(pass, pipeline, buffers, groups) {
    pass.setPipeline(pipeline);
    pass.setBindGroup(0,this.device.createBindGroup({
      layout:pipeline.getBindGroupLayout(0),
      entries:buffers.map((buffer,binding) => ({binding,resource:{buffer}}))
    }));
    pass.dispatchWorkgroups(groups);
  }
  mv(pass, matrix, input, output, rows, {packed=0, offset=0, act=0, dest=0} = {}) {
    const args = [input.size/4,packed,offset,act,dest];
    const key = args.join('/');
    if (!this.params.has(key)) this.params.set(key,this.upload(new Uint32Array(args)));
    this.dispatch(pass,this.mat,[matrix,input,output,this.params.get(key)],rows);
  }
  pass(encoder, index) {
    return encoder.beginComputePass(this.query ? {timestampWrites:{querySet:this.query,
      beginningOfPassWriteIndex:index, endOfPassWriteIndex:index+1}} : {});
  }
  async run(input, cache) {
    const begun = performance.now();
    const d = this.device, s = this.scratch, f = this.fixed;
    d.queue.writeBuffer(s.x,0,input);
    let encoder = d.createCommandEncoder();
    let pass = this.pass(encoder,0);
    this.mv(pass,f.gate,s.x,s.logits,dims.experts);
    this.mv(pass,f.latentIn,s.x,s.latent,dims.latent);
    this.mv(pass,f.sharedIn,s.x,s.sharedH,dims.shared,{act:1});
    this.mv(pass,f.sharedOut,s.sharedH,s.sharedY,dims.hidden);
    pass.end();
    d.queue.submit([encoder.finish()]);
    const route = chooseExperts(new Float32Array(await this.read(s.logits)),this.bias);
    const {buffers,hits,networkMs} = await cache.getMany(route.ids);
    d.queue.writeBuffer(s.weights,0,route.weights);
    encoder = d.createCommandEncoder();
    pass = this.pass(encoder,2);
    const second = dims.inner * dims.latent / 32 * 6;
    buffers.forEach((b,i) => {
      this.mv(pass,b,s.latent,s.expertH,dims.inner,{packed:1,act:1});
      this.mv(pass,b,s.expertH,s.expertY,dims.latent,{packed:1,offset:second,dest:i*dims.latent});
    });
    this.dispatch(pass,this.mix,[s.expertY,s.weights,s.mix],Math.ceil(dims.latent/64));
    this.mv(pass,f.latentOut,s.mix,s.routed,dims.hidden);
    this.dispatch(pass,this.add,[s.routed,s.sharedY,s.out],Math.ceil(dims.hidden/64));
    pass.end();
    if (this.query) encoder.resolveQuerySet(this.query,0,4,this.times,0);
    d.queue.submit([encoder.finish()]);
    const output = new Float32Array(await this.read(s.out));
    const wallMs = performance.now()-begun;
    let gpuMs = null;
    if (this.query) {
      const t = new BigUint64Array(await this.read(this.times));
      gpuMs = Number((t[1]-t[0])+(t[3]-t[2])) / 1e6;
    }
    return {output,route,hits,networkMs,wallMs,gpuMs};
  }
}
