// All offsets are in 32-bit words. Quantized weights stay packed through GEMV.
const reduction = `
var<workgroup> work:array<f32,64>;
fn total64(v:f32, lane:u32)->f32 {
  work[lane]=v; workgroupBarrier();
  for(var stride=32u; stride>0u; stride/=2u){
    if(lane<stride){work[lane]+=work[lane+stride];}
    workgroupBarrier();
  }
  let answer=work[0]; workgroupBarrier(); return answer;
}`;
const common = `
fn bf(w:u32,i:u32)->f32{return bitcast<f32>(((w>>((i%2u)*16u))&65535u)<<16u);}
fn sigmoid(x:f32)->f32{return 1.0/(1.0+exp(-x));}
fn softplus(x:f32)->f32{return max(x,0.0)+log(1.0+exp(-abs(x)));}
fn silu(x:f32)->f32{return x*sigmoid(x);}
`;

// E4M3FN storage uses four bytes per u32. Arithmetic and reductions stay in f32.
const fp8Decode = `
fn fromE4M3(code:u32)->f32 {
  let magnitude=code&127u;
  let sign=(code&128u)<<24u;
  let mantissa=magnitude&7u;
  let exponent=magnitude>>3u;
  if(exponent==0u){
    return bitcast<f32>(sign|bitcast<u32>(f32(mantissa)*(1.0/512.0)));
  }
  if(magnitude==127u){return bitcast<f32>(sign|0x7f800000u|(mantissa<<20u));}
  return bitcast<f32>(sign|((exponent+120u)<<23u)|(mantissa<<20u));
}`;

// Round to nearest even, preserving signed zero and saturating overflow at 448.
const fp8Encode = `
fn toE4M3(value:f32)->u32 {
  let bits=bitcast<u32>(value);
  let sign=(bits>>24u)&128u;
  let magnitude=bits&0x7fffffffu;
  if(magnitude>0x7f800000u){return sign|127u;}
  if(magnitude>=0x43e00000u){return sign|126u;}
  if(magnitude<0x3c800000u){
    let scaled=abs(value)*512.0;
    let floorValue=u32(scaled);
    let fraction=scaled-f32(floorValue);
    let up=fraction>0.5 || (fraction==0.5 && (floorValue&1u)!=0u);
    return sign|(floorValue+select(0u,1u,up));
  }
  let base=(magnitude>>20u)-960u;
  let tail=magnitude&0xfffffu;
  let up=tail>0x80000u || (tail==0x80000u && (base&1u)!=0u);
  return sign|(base+select(0u,1u,up));
}`;

export const kernels = {};
const packedKV = new Map();

export function kvShaderSource(label, source, format) {
  return format === 'fp8' ? (packedKV.get(label) ?? source) : source;
}

function shader(name, layout, body) {
  const kv = layout.find(([id]) => id === 'kv');
  function source(fp8) {
    const bindings = layout
      .map(
        ([id, type, write], i) =>
          `@group(0) @binding(${i}) var<storage,${write ? 'read_write' : 'read'}> ${id}:array<${fp8 && id === 'kv' ? 'u32' : type}>;`,
      )
      .join('\n');
    let read = '';
    if (kv && !kv[2]) {
      read = fp8
        ? fp8Decode +
          `fn kvAt(i:u32)->f32{
 let base=(i/3072u)*780u;let slot=i%3072u;
 let x=fromE4M3((kv[base+slot/4u]>>((slot%4u)*8u))&255u);
 ${name === 'aScore' ? 'return x;' : 'return x*bitcast<f32>(kv[base+768u+(slot-1536u)/128u]);'}
}`
        : 'fn kvAt(i:u32)->f32{return kv[i];}';
    }
    return (
      bindings + common + read + (typeof body === 'function' ? body(fp8) : body)
    );
  }
  kernels[name] = {
    types: layout.map((x) => (x[2] ? 'storage' : 'read-only-storage')),
    source: source(false),
  };
  if (kv) packedKV.set(name, source(true));
}
const U = (n) => [n, 'u32'],
  F = (n) => [n, 'f32'],
  W = (n) => [n, 'f32', true];

// p: weight format (32=f32,16=bf16,8/4=MLX affine), columns, offsets
// of weights/scales/biases, input offset, output offset, squared-ReLU flag.
shader(
  'mat',
  [U('bank'), F('x'), W('y'), U('p')],
  reduction +
    `
@compute @workgroup_size(64) fn main(@builtin(workgroup_id) row:vec3u,@builtin(local_invocation_index) lane:u32){
 let fmt=p[0];let cols=p[1];let base=row.x*cols;var acc=0.0;
 if(fmt==32u || fmt==16u){
  for(var c=lane;c<cols;c+=64u){
   let i=base+c; var w:f32;
   if(fmt==32u){w=bitcast<f32>(bank[p[2]+i]);}else{w=bf(bank[p[2]+i/2u],i);}
   acc+=w*x[p[5]+c];
  }
 }else{
  let per=32u/fmt;let mask=(1u<<fmt)-1u;let gs=select(32u,64u,fmt==8u);
  for(var j=lane;j<cols/per;j+=64u){
   let i=base+j*per;let group=i/gs;
   let a=bf(bank[p[3]+group/2u],group);let b=bf(bank[p[4]+group/2u],group);
   let word=bank[p[2]+i/per];
   for(var k=0u;k<per;k++){acc+=(a*f32((word>>(k*fmt))&mask)+b)*x[p[5]+j*per+k];}
  }
 }
 let v=total64(acc,lane);
 if(lane==0u){y[p[6]+row.x]=select(v,max(v,0.0)*max(v,0.0),p[7]!=0u);}
}`,
);

shader(
  'geo',
  [F('x'), F('g'), W('y'), U('bank'), U('p')],
  reduction +
    `
@compute @workgroup_size(64) fn main(@builtin(local_invocation_index) lane:u32,@builtin(workgroup_id) gid:vec3u){
 let base=gid.x*1536u;
 var xx=0.0;var xg=0.0;
 for(var i=lane;i<1536u;i+=64u){xx+=x[base+i]*x[base+i];xg+=x[base+i]*g[base+i];}
 let norm2=max(total64(xx,lane),1e-12);let proj=total64(xg,lane)/norm2;
 var ss=0.0;
 for(var i=lane;i<1536u;i+=64u){let v=g[base+i]-proj*x[base+i];ss+=v*v;}
 let tn=max(sqrt(total64(ss,lane)),1e-8);let r=sqrt(norm2);
 let theta=min((min(tn/r,0.7853981634)*bitcast<f32>(bank[p[0]])+bitcast<f32>(bank[p[1]]))/f32(p[2]+1u),0.7853981634);
 for(var i=lane;i<1536u;i+=64u){y[base+i]=x[base+i]*cos(theta)+(g[base+i]-proj*x[base+i])*(r/tn)*sin(theta);}
}`,
);

shader(
  'moeMix',
  [F('outs'), F('probs'), F('h'), W('merged')],
  `
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id:vec3u){
 let i=id.x;
 if(i<384u){var a=0.0;for(var k=0u;k<6u;k++){a+=probs[k]*outs[k*384u+i];} merged[i]=a;}
 else if(i<1920u){let v=max(h[i],0.0);merged[i]=v*v;}
}`,
);

// Mamba-3. For each head keep FP32 S[64,128], the previous rotated keys,
// previous x and rotary phase. The k/q buffers alternate between tokens.
shader(
  'mNorm',
  [F('proj'), U('bank'), U('p'), W('bc')],
  reduction +
    `
@compute @workgroup_size(64) fn main(@builtin(workgroup_id) rank:vec3u,@builtin(local_invocation_index) lane:u32){
 let off=rank.x*128u;let a=proj[6288u+off+lane];let b=proj[6288u+off+lane+64u];
 let inv=inverseSqrt(total64(a*a+b*b,lane)/128.0+1e-6);
 let w=select(p[0],p[1],rank.x>=4u);
 bc[off+lane]=a*inv*(1.0+bf(bank[w+lane/2u],lane));
 let j=lane+64u;bc[off+j]=b*inv*(1.0+bf(bank[w+j/2u],j));
}`,
);
shader(
  'mAngles',
  [F('proj'), U('bank'), U('p'), W('phase')],
  `
@compute @workgroup_size(32) fn main(@builtin(workgroup_id) head:vec3u,@builtin(local_invocation_index) a:u32){
 let h=head.x;let dt=softplus(proj[h*131u+128u]+bitcast<f32>(bank[p[2]+h]));
 let i=h*32u+a;let th=phase[i]+3.141592654*tanh(proj[7312u+a])*dt;
 phase[i]=th-6.283185307*round(th/6.283185307);
}`,
);
shader(
  'mKeys',
  [F('bc'), F('phase'), U('bank'), U('p'), W('kq')],
  `
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) gid:vec3u){
 let i=gid.x;let n=i%128u;let r=(i/128u)%4u;let h=(i/512u)%48u;let kind=i/24576u;
 let off=select(p[3],p[4],kind==1u)+h*512u+r*128u;let b=(kind*4u+r)*128u;
 var v=bc[b+n]+bitcast<f32>(bank[off+n]);
 if((n/32u)%2u==0u){
   let th=phase[h*32u+n%32u];let other=n^64u;
   let paired=bc[b+other]+bitcast<f32>(bank[off+other]);
   v=v*cos(th)+select(-1.0,1.0,n>=64u)*paired*sin(th);
 }
 kq[i]=v;
}`,
);
shader(
  'mStep',
  [
    F('proj'),
    F('oldProj'),
    F('kq'),
    F('oldKQ'),
    W('state'),
    U('bank'),
    U('p'),
    W('y'),
  ],
  reduction +
    `
@compute @workgroup_size(64) fn main(@builtin(workgroup_id) gid:vec3u,@builtin(local_invocation_index) lane:u32){
 let hp=gid.x;let h=hp/64u;let j=hp%64u;let ph=h*131u;
 let x=proj[ph+64u+j];let oldX=oldProj[ph+64u+j];let z=proj[ph+j];
 let dt=softplus(proj[ph+128u]+bitcast<f32>(bank[p[2]+h]));
 let alpha=exp(-max(softplus(proj[ph+129u]),0.0001)*dt);
 let trap=sigmoid(proj[ph+130u]);let gamma=trap*dt;let beta=(1.0-trap)*dt*alpha;
 var zsum=0.0;var sum=0.0;
 for(var part=0u;part<2u;part++){
   let n=lane+part*64u;var u=0.0;var oldU=0.0;var q=0.0;
   for(var r=0u;r<4u;r++){
     let idx=h*256u+r*64u+j;let k=h*512u+r*128u+n;
     let a=bitcast<f32>(bank[p[5]+idx]);
     let w=silu(z*bitcast<f32>(bank[p[6]+idx]))*bitcast<f32>(bank[p[7]+idx]);
     u+=a*kq[k];oldU+=a*oldKQ[k];q+=w*kq[24576u+k];
     if(part==0u){zsum+=w*a;}
   }
   let i=hp*128u+n;let s=alpha*state[i]+beta*oldX*oldU+gamma*x*u;state[i]=s;sum+=s*q;
 }
 let out=total64(sum,lane);
 if(lane==0u){y[hp]=out+bitcast<f32>(bank[p[8]+h])*x*zsum;}
}`,
);

// Differential tensor-product attention with rank four, 12 KV heads and
// three signal queries plus one noise query for each KV head.
shader(
  'aKV',
  [F('big'), F('small'), U('bank'), U('p'), U('pos'), W('prev'), W('kv')],
  (fp8) =>
    reduction +
    (fp8
      ? fp8Encode +
        `
var<workgroup> keys8:array<u32,128>;
var<workgroup> values:array<f32,128>;
var<workgroup> valuePeak:atomic<u32>;`
      : '') +
    `
@compute @workgroup_size(64) fn main(@builtin(workgroup_id) gid:vec3u,@builtin(local_invocation_index) lane:u32){
 let h=gid.x;let sk=select(sigmoid(small[96u+h]),0.0,pos[0]==0u);
 let sv=select(sigmoid(small[108u+h]),0.0,pos[0]==0u);
 var k:array<f32,2>;var norm=0.0;
 for(var t=0u;t<2u;t++){
  let j=lane+t*64u;var rk=0.0;var rv=0.0;
  for(var r=0u;r<4u;r++){rk+=small[h*4u+r]*big[6144u+r*128u+j];rv+=small[48u+h*4u+r]*big[6656u+r*128u+j];}
  rk*=0.25;rv*=0.25;let i=h*128u+j;k[t]=sk*prev[i]+(1.0-sk)*rk;
  let value=sv*prev[1536u+i]+(1.0-sv)*rv;
  ${fp8 ? 'values[j]=value;' : 'kv[pos[0]*3072u+1536u+i]=value;'}
  prev[i]=rk;prev[1536u+i]=rv;norm+=k[t]*k[t];
 }
 ${fp8 ? 'atomicMax(&valuePeak,bitcast<u32>(max(abs(values[lane]),abs(values[lane+64u]))));' : ''}
 let inv=inverseSqrt(total64(norm,lane)/128.0+1e-6);
 for(var t=0u;t<2u;t++){
   let j=lane+t*64u;let key=k[t]*inv*(1.0+bf(bank[p[1]+j/2u],j));
   ${fp8 ? 'keys8[j]=toE4M3(key);' : 'kv[pos[0]*3072u+h*128u+j]=key;'}
 }
 ${
   fp8
     ? `workgroupBarrier();
 if(lane<32u){
   let peak=bitcast<f32>(atomicLoad(&valuePeak));
   let scale=select(1.0,max(peak/448.0,1.17549435e-38),peak>0.0);
   let base=pos[0]*780u;let i=lane*4u;let word=base+h*32u+lane;
   if(lane==0u){kv[base+768u+h]=bitcast<u32>(scale);}
   kv[word]=keys8[i]|(keys8[i+1u]<<8u)|(keys8[i+2u]<<16u)|(keys8[i+3u]<<24u);
   kv[word+384u]=toE4M3(values[i]/scale)|(toE4M3(values[i+1u]/scale)<<8u)
    |(toE4M3(values[i+2u]/scale)<<16u)|(toE4M3(values[i+3u]/scale)<<24u);
 }`
     : ''
 }
}`,
);
shader(
  'aScore',
  [F('big'), F('kv'), U('bank'), U('p'), U('pos'), W('scores')],
  reduction +
    `
@compute @workgroup_size(64) fn main(@builtin(workgroup_id) gid:vec3u,@builtin(local_invocation_index) lane:u32){
 let h=gid.x;let t=gid.y;var norm=0.0;var dot=0.0;
 for(var n=lane;n<128u;n+=64u){
   let q=big[h*128u+n];norm+=q*q;
   dot+=q*(1.0+bf(bank[p[0]+n/2u],n))*kvAt(t*3072u+(h/4u)*128u+n);
 }
 let inv=inverseSqrt(total64(norm,lane)/128.0+1e-6);let v=total64(dot,lane);
 if(lane==0u){let scale=bitcast<f32>(bank[p[2]+h])*log(f32(pos[0]+1u))/128.0;scores[t*48u+h]=150.0*tanh(v*inv*scale/150.0);}
}`,
);
shader(
  'aSoftmax',
  [W('scores'), U('pos')],
  `
@compute @workgroup_size(48) fn main(@builtin(local_invocation_index) h:u32){
 var largest=-1e30;for(var t=0u;t<=pos[0];t++){largest=max(largest,scores[t*48u+h]);}
 var sum=0.0;for(var t=0u;t<=pos[0];t++){let i=t*48u+h;let v=exp(scores[i]-largest);scores[i]=v;sum+=v;}
 for(var t=0u;t<=pos[0];t++){scores[t*48u+h]/=sum;}
}`,
);
shader(
  'aOut',
  [F('scores'), F('kv'), F('big'), F('small'), U('pos'), W('y')],
  `
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) gid:vec3u){
 let i=gid.x;let sig=i/128u;let n=i%128u;let h=sig/3u;let q=h*4u+sig%3u;
 let lam=sigmoid(small[120u+h]);var v=0.0;
 for(var t=0u;t<=pos[0];t++){
  v+=(scores[t*48u+q]-lam*scores[t*48u+h*4u+3u])*kvAt(t*3072u+1536u+h*128u+n);
 }
 y[i]=v*silu(big[7168u+i]+1.15);
}`,
);

// Route all six experts in one workgroup. The bias affects selection only.
// Resolve equal scores by the lowest expert index, as in the CPU reference.
shader(
  'route',
  [F('logits'), U('bank'), U('p'), ['ids', 'u32', true], W('probs')],
  `
var<workgroup> raw:array<f32,256>;
var<workgroup> ranking:array<f32,256>;
var<workgroup> winners:array<u32,64>;
fn better(a:u32,b:u32)->u32 {
 return select(b,a,ranking[a]>ranking[b] || (ranking[a]==ranking[b] && a<b));
}
@compute @workgroup_size(64) fn main(@builtin(local_invocation_index) lane:u32){
 for(var i=lane;i<256u;i+=64u){
   raw[i]=sigmoid(logits[i]); ranking[i]=raw[i]+bitcast<f32>(bank[p[0]+i]);
 }
 workgroupBarrier();
 var sum=0.0;
 for(var slot=0u;slot<6u;slot++){
   var best=lane;
   for(var i=lane+64u;i<256u;i+=64u){best=better(best,i);}
   winners[lane]=best;
   workgroupBarrier();
   for(var stride=32u;stride>0u;stride/=2u){
     if(lane<stride){winners[lane]=better(winners[lane],winners[lane+stride]);}
     workgroupBarrier();
   }
   if(lane==0u){
     let id=winners[0];ids[slot]=id;sum+=raw[id];
     ranking[id]=-3.402823e38;
   }
   workgroupBarrier();
 }
 if(lane==0u){ for(var k=0u;k<6u;k++){probs[k]=raw[ids[k]]*2.45/sum;} }
}`,
);

// Each GPU bank concatenates six MLX tensors. Each tensor is expert-major
// internally. The two projections have the same number of weights per expert.
for (const [name, columns, rows, second] of [
  ['expertUp', 384, 768, false],
  ['expertDown', 768, 384, true],
]) {
  const weights = (384 * 768) / 8,
    affines = (384 * 768) / 64;
  const start = second ? 256 * (weights + 2 * affines) : 0;
  shader(
    name,
    [U('bank'), U('ids'), F('x'), W('y')],
    reduction +
      `
@compute @workgroup_size(64) fn main(@builtin(workgroup_id) gid:vec3u,@builtin(local_invocation_index) lane:u32){
 let id=ids[gid.y];let base=gid.x*${columns / 8}u;
 let w=${start}u+id*${weights}u;
 let sc=${start + weights * 256}u+id*${affines}u;
 let bias=sc+${256 * affines}u;
 let inputBase=${second ? 'gid.y*768u' : '0u'};
 var acc=0.0;
 for(var j=lane;j<${columns / 8}u;j+=64u){
   let i=base+j;let group=i/4u;let word=bank[w+i];
   let a=bf(bank[sc+group/2u],group);let b=bf(bank[bias+group/2u],group);
   for(var k=0u;k<8u;k++){
     acc+=(a*f32((word>>(k*4u))&15u)+b)*x[inputBase+j*8u+k];
   }
 }
 let v=total64(acc,lane);
 if(lane==0u){y[gid.y*${rows}u+gid.x]=${second ? 'v' : 'max(v,0.0)*max(v,0.0)'};}
}`,
  );
}

// Index/value pairs keep the greedy choice on-device and detect a non-finite
// score anywhere in the output, even when the bad value would lose argmax.
const argmaxReduce = `
var<workgroup> pairs:array<vec2u,64>;
fn bestPair(a:vec2u,b:vec2u)->vec2u{
 if(a.y==0xffffffffu){return a;} if(b.y==0xffffffffu){return b;}
 let x=bitcast<f32>(a.x);let y=bitcast<f32>(b.x);
 return select(b,a,x>y || (x==y && a.y<b.y));
}
fn reducePair(v:vec2u,lane:u32)->vec2u{
 pairs[lane]=v;workgroupBarrier();
 for(var step=32u;step>0u;step/=2u){
   if(lane<step){pairs[lane]=bestPair(pairs[lane],pairs[lane+step]);}
   workgroupBarrier();
 }
 return pairs[0];
}`;
shader(
  'argmaxTile',
  [U('logits'), ['out', 'u32', true]],
  argmaxReduce +
    `
@compute @workgroup_size(64) fn main(@builtin(workgroup_id) tile:vec3u,@builtin(local_invocation_index) lane:u32){
 var best=vec2u(0xff7fffffu,0xfffffffeu);
 let end=min((tile.x+1u)*1024u,151936u);
 for(var i=tile.x*1024u+lane;i<end;i+=64u){
   let bits=logits[i];let id=select(i,0xffffffffu,(bits&0x7f800000u)==0x7f800000u);
   best=bestPair(best,vec2u(bits,id));
 }
 let pair=reducePair(best,lane);
 if(lane==0u){out[tile.x*2u]=pair.x;out[tile.x*2u+1u]=pair.y;}
}`,
);
shader(
  'argmaxFinal',
  [U('tiles'), W('token')],
  argmaxReduce +
    `
@compute @workgroup_size(64) fn main(@builtin(local_invocation_index) lane:u32){
 var best=vec2u(0xff7fffffu,0xfffffffeu);
 for(var i=lane;i<149u;i+=64u){best=bestPair(best,vec2u(tiles[2u*i],tiles[2u*i+1u]));}
 let pair=reducePair(best,lane);
 if(lane==0u){token[0]=select(f32(pair.y),-1.0,pair.y==0xffffffffu);}
}`,
);

// Tiled prompt GEMM. A subgroup reuses four dequantized weights for four
// consecutive input tokens. The caller allocates padded rows in multiples of
// four; causal mixer state updates still run in strict token order.
kernels.matTile = {
  types: [
    'read-only-storage',
    'read-only-storage',
    'storage',
    'read-only-storage',
  ],
  requiresSubgroups: true,
  source: `
enable subgroups;
requires subgroup_id;
@group(0) @binding(0) var<storage,read> bank:array<u32>;
@group(0) @binding(1) var<storage,read> inputs:array<vec4f>;
@group(0) @binding(2) var<storage,read_write> outputs:array<f32>;
@group(0) @binding(3) var<storage,read> p:array<u32>;
fn bf16(w:u32,i:u32)->f32 {return bitcast<f32>(((w>>((i&1u)*16u))&65535u)<<16u);}
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) gid:vec3u,@builtin(subgroup_id) sg:u32,
 @builtin(num_subgroups) groups:u32,@builtin(subgroup_size) width:u32,
 @builtin(subgroup_invocation_id) lane:u32){
 let fmt=p[0];let cols=p[1];let rows=p[5];let stride=cols/4u;
 let t0=4u*gid.y;let inputBase=t0*stride;
 for(var r=sg;r<4u;r+=groups){
   let row=gid.x*4u+r;let base=row*cols;
   var acc=vec4f(0.0);
   for(var j=lane;j<stride;j+=width){
     var w:vec4f;
     if(fmt==8u){
       let word=bank[p[2]+base/4u+j];let group=base/64u+j/16u;
       let scale=bf16(bank[p[3]+group/2u],group);let bias=bf16(bank[p[4]+group/2u],group);
       w=scale*vec4f((vec4u(word)>>vec4u(0,8,16,24))&vec4u(255u))+vec4f(bias);
     }else if(fmt==32u){
       let k=p[2]+base+j*4u;
       w=bitcast<vec4f>(vec4u(bank[k],bank[k+1u],bank[k+2u],bank[k+3u]));
     }else{
       let k=p[2]+base/2u+j*2u;let a=bank[k];let b=bank[k+1u];
       w=vec4f(bf16(a,0u),bf16(a,1u),bf16(b,0u),bf16(b,1u));
     }
     let off=inputBase+j;
     acc+=vec4f(dot(w,inputs[off]),dot(w,inputs[off+stride]),
                dot(w,inputs[off+2u*stride]),dot(w,inputs[off+3u*stride]));
   }
   let v=subgroupAdd(acc);
   if(subgroupElect()){
     let dst=t0*rows+row;
     outputs[dst]=v.x;outputs[dst+rows]=v.y;
     outputs[dst+2u*rows]=v.z;outputs[dst+3u*rows]=v.w;
   }
 }
}`,
};

// At long context the normalized query is independent of the history index.
// Compute it once, then score eight KV positions per workgroup.
shader(
  'aQuery',
  [F('big'), U('bank'), U('p'), W('query')],
  reduction +
    `
@compute @workgroup_size(64) fn main(@builtin(workgroup_id) group:vec3u,@builtin(local_invocation_index) lane:u32){
 let start=group.x*128u;let a=big[start+lane];let b=big[start+lane+64u];
 let inv=inverseSqrt(total64(a*a+b*b,lane)/128.0+1e-6);
 query[start+lane]=a*inv*(1.0+bf(bank[p[0]+lane/2u],lane));
 let j=lane+64u;
 query[start+j]=b*inv*(1.0+bf(bank[p[0]+j/2u],j));
}`,
);
function wideScoreSource(fp8) {
  return `
enable subgroups;
requires subgroup_id;
@group(0) @binding(0) var<storage,read> query:array<vec4f>;
@group(0) @binding(1) var<storage,read> kv:array<${fp8 ? 'u32' : 'vec4f'}>;
@group(0) @binding(2) var<storage,read> bank:array<u32>;
@group(0) @binding(3) var<storage,read> p:array<u32>;
@group(0) @binding(4) var<storage,read> pos:array<u32>;
@group(0) @binding(5) var<storage,read_write> scores:array<f32>;
${
  fp8
    ? fp8Decode +
      `fn kvFour(i:u32)->vec4f{
 let w=kv[(i/768u)*780u+i%768u];return vec4f(fromE4M3(w&255u),fromE4M3((w>>8u)&255u),fromE4M3((w>>16u)&255u),fromE4M3(w>>24u));
}`
    : 'fn kvFour(i:u32)->vec4f{return kv[i];}'
}
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) gid:vec3u,@builtin(subgroup_id) sg:u32,
 @builtin(num_subgroups) groups:u32,@builtin(subgroup_size) width:u32,@builtin(subgroup_invocation_id) lane:u32){
 let h=gid.x;let scale=bitcast<f32>(bank[p[2]+h])*log(f32(pos[0]+1u))/128.0;
 for(var slot=sg;slot<8u;slot+=groups){
   let t=gid.y*8u+slot;
   if(t<=pos[0]){
     var acc=0.0;
     for(var j=lane;j<32u;j+=width){acc+=dot(query[h*32u+j],kvFour(t*768u+(h/4u)*32u+j));}
     let v=subgroupAdd(acc);
     if(subgroupElect()){scores[t*48u+h]=150.0*tanh(v*scale/150.0);}
   }
 }
}`;
}
kernels.aScoreWide = {
  requiresSubgroups: true,
  types: [
    'read-only-storage',
    'read-only-storage',
    'read-only-storage',
    'read-only-storage',
    'read-only-storage',
    'storage',
  ],
  source: wideScoreSource(false),
};
packedKV.set('aScoreWide', wideScoreSource(true));
shader(
  'aSoftmaxLong',
  [W('scores'), U('pos')],
  `
var<workgroup> parts:array<f32,256>;
override lanes:u32=256u;
@compute @workgroup_size(lanes) fn main(@builtin(workgroup_id) gid:vec3u,@builtin(local_invocation_index) lane:u32){
 let h=gid.x;let count=pos[0]+1u;
 var largest=-3.402823e38;
 for(var t=lane;t<count;t+=lanes){largest=max(largest,scores[t*48u+h]);}
 parts[lane]=largest;workgroupBarrier();
 for(var stride=lanes/2u;stride>0u;stride/=2u){
   if(lane<stride){parts[lane]=max(parts[lane],parts[lane+stride]);}
   workgroupBarrier();
 }
 largest=parts[0];workgroupBarrier();
 var sum=0.0;
 for(var t=lane;t<count;t+=lanes){
   let i=t*48u+h;let w=exp(scores[i]-largest);scores[i]=w;sum+=w;
 }
 parts[lane]=sum;workgroupBarrier();
 for(var stride=lanes/2u;stride>0u;stride/=2u){
   if(lane<stride){parts[lane]+=parts[lane+stride];}
   workgroupBarrier();
 }
 sum=parts[0];
 for(var t=lane;t<count;t+=lanes){scores[t*48u+h]/=sum;}
}`,
);
shader(
  'aOutPart',
  [F('scores'), F('kv'), F('small'), U('pos'), W('parts')],
  `
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) gid:vec3u){
 let i=gid.x;let sig=i/128u;let h=sig/3u;let q=h*4u+sig%3u;
 let lam=sigmoid(small[120u+h]);let end=min((gid.y+1u)*128u,pos[0]+1u);
 var sum=0.0;
 for(var t=gid.y*128u;t<end;t++){
   let w=scores[t*48u+q]-lam*scores[t*48u+h*4u+3u];
   sum+=w*kvAt(t*3072u+1536u+h*128u+i%128u);
 }
 parts[gid.y*4608u+i]=sum;
}`,
);
shader(
  'aOutFinal',
  [F('parts'), F('big'), U('pos'), W('y')],
  `
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) gid:vec3u){
 let i=gid.x;var sum=0.0;
 for(var tile=0u;tile<=pos[0]/128u;tile++){sum+=parts[tile*4608u+i];}
 y[i]=sum*silu(big[7168u+i]+1.15);
}`,
);
