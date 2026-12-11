const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
global.location = new URL('https://test.invalid/');
for (const file of ['weights.js','reference.js','cache.js']) {
  vm.runInThisContext(fs.readFileSync(path.join(__dirname,'..',file),'utf8'),{filename:file});
}

test('route by biased sigmoid, blend by unbiased scores and factor 2.45', () => {
  const {ids,weights} = chooseExperts([0,Math.log(3),-Math.log(3)], [0,-2,1], 2);
  assert.deepEqual(ids,[2,0]);
  assert.ok(Math.abs(weights[0]-2.45/3)<1e-6);
  assert.ok(Math.abs(weights[1]-4.9/3)<1e-6);
});

test('Q4 nibble order, affine coefficients and second matrix offset', () => {
  const packed = new Uint32Array(12);
  const ab = new Float32Array(packed.buffer);
  packed.set([0x76543210,0xfedcba98,0x76543210,0xfedcba98],6);
  ab[10] = 0.5; ab[11] = -3;
  for (let i=0; i<32; i++) {
    const x = new Float32Array(32); x[i]=1;
    assert.equal(quantCPU(packed,6,1,x,false)[0],(i%16)*0.5-3);
  }
  assert.deepEqual([...floats(new Uint16Array([0x3c00,0xc000,1]).buffer,'F16')],[1,-2,2**-24]);
  assert.deepEqual([...floats(new Uint16Array([0x3f80,0xbf00]).buffer,'BF16')],[1,-0.5]);
});

test('full-size MoE reference matches analytic block with six distinct expert outputs', () => {
  const {hidden:h, shared:s, inner:n, latent:l, experts:e} = dims;
  const diag = (rows,cols,scale=1) => {
    const a = new Float32Array(rows*cols);
    for (let i=0; i<Math.min(rows,cols); i++) a[i*cols+i]=scale;
    return a;
  };
  const bias = new Float32Array(e); bias.set([6,5,4,3,2,1]);
  const fixed = {gate:new Float32Array(h*e),bias,latentIn:diag(l,h),latentOut:diag(h,l),
    sharedIn:diag(s,h),sharedOut:diag(h,s)};
  const w1=quantizeGroups(diag(n,l)), x=makeInput(42,h);
  const actual = referenceBlock(fixed,x,id => {
    const w2=quantizeGroups(diag(l,n,id+1)), packed=new Uint32Array(w1.length+w2.length);
    packed.set(w1); packed.set(w2,w1.length); return packed;
  });
  const expected = x.map((v,i) => Math.max(v,0)**2 * (1 + (i<l ? 2.45*3.5 : 0)));
  assert.ok(relativeError(actual,expected)<1e-6);
});

test('exclusive cache, eviction, and an in-flight warm working set', async () => {
  const gpu = {
    upload(data) {return {data, size:data.byteLength, destroy() {this.data=null;}};},
    async read(b) {return b.data.buffer.slice(0);}
  };
  const cache = new ExpertCache(gpu,async id => ({packed:new Uint32Array([id]),bytes:4}),8,4);
  const hit = async ids => (await cache.getMany(ids)).hits;
  assert.equal((await hit([1,2])).net,2);
  assert.equal((await hit([1,2])).gpu,2);
  await cache.demote(2);
  assert.equal((await hit([2])).ram,1);
  await hit([3]); // hot 2,3 and warm 1
  const result=await hit([4,1]); // admitting 4 would evict the reserved warm 1
  assert.equal(result.net,1);
  assert.equal(result.ram,1);
  assert.deepEqual([...cache.hot.keys()],[4,1]);
  assert.ok(cache.hotBytes<=8 && cache.warmBytes<=4);
  assert.equal([...cache.hot.keys()].some(k => cache.warm.has(k)),false);
  cache.clear();
});

test('checkpoint metadata + HTTP 206 + layer/expert slicing above 4 GiB', async t => {
  const e=256,offset=2**32+128,header={};
  let cursor=offset;
  for (const [name,rows,cols] of [['w1',768,384],['w2',384,768]]) {
    for (const [suffix,dtype,last,bytes] of [['weight','U32',cols/8,4],['scales','BF16',cols/32,2],['biases','BF16',cols/32,2]]) {
      const size=e*rows*last*bytes;
      header['model.layers.2.mlp.'+name+'.'+suffix]={shape:[e,rows,last],dtype,data_offsets:[cursor,cursor+size]};
      cursor+=size;
    }
  }
  const json=new TextEncoder().encode(JSON.stringify(header));
  const ranges=[];
  t.mock.method(global,'fetch',async (url,opt) => {
    assert.equal(String(url), 'https://bucket.example.org/q4e8/model.safetensors');
    assert.equal(opt.credentials, 'omit');
    assert.equal(opt.redirect, 'error');
    const [,a,b]=opt.headers.Range.match(/(\d+)-(\d+)/).map(Number);
    ranges.push([a,b]);
    const bytes=new Uint8Array(b-a+1);
    if (a===0) {
      new DataView(bytes.buffer).setBigUint64(0,BigInt(json.length),true);
      bytes.set(json,8);
    } else {
      const entry=Object.entries(header).find(([,s]) => {
        const sub=s.data_offsets[0]+8+json.length, per=(s.data_offsets[1]-s.data_offsets[0])/e;
        return a===sub+255*per && bytes.length===per;
      });
      assert.ok(entry,'request exactly one matrix slice of expert 255');
      if (entry[0].endsWith('.scales')) new Uint16Array(bytes.buffer).fill(0x3f80);
      if (entry[0].endsWith('.weight')) new Uint32Array(bytes.buffer).fill(0x11111111);
    }
    return new Response(bytes,{status:206,headers:{'Content-Range':`bytes ${a}-${b}/${cursor+8+json.length}`}});
  });
  const headerHash = require('node:crypto').createHash('sha256').update(json).digest('hex');
  const cat=await readCatalog({revision:'f'.repeat(40),total:cursor+8+json.length,headerSize:json.length,headerHash},
    'https://bucket.example.org/q4e8/model.safetensors');
  const specs=expertSpecs(cat,2);
  const {packed,bytes}=await fetchExpert(specs,255);
  assert.equal(bytes,368640);
  assert.equal(packed.byteLength,442368);
  assert.equal(quantCPU(packed,0,1,new Float32Array(384).fill(1),false)[0],384);
  assert.equal(ranges.length,7);
  assert.ok(ranges[1][0]>2**32);
});

test('refuse a whole shard, wrong offsets and a truncated transfer', async t => {
  const fetch=t.mock.method(global,'fetch',async () => new Response('whole file'));
  await assert.rejects(readRange('https://test.invalid/file',20,2),/plage/);
  fetch.mock.mockImplementation(async () => new Response('aa',{status:206,headers:{'Content-Range':'bytes 0-1/80'}}));
  await assert.rejects(readRange('https://test.invalid/file',20,2),/plage/);
  fetch.mock.mockImplementation(async () => new Response('a',{status:206}));
  await assert.rejects(readRange('https://test.invalid/file',20,2),/incomplète/);
});

test('a transient gateway failure retries the same byte range', async t => {
  const ranges = [];
  t.mock.method(global,'fetch',async (url,options) => {
    ranges.push(options.headers.Range);
    if (ranges.length === 1) return new Response(null,{status:502});
    return new Response(new Uint8Array([9,8]),{status:206,headers:{'Content-Range':'bytes 10-11/30'}});
  });
  assert.deepEqual([...new Uint8Array(await readRange('https://test.invalid/file',10,2))],[9,8]);
  assert.deepEqual(ranges,['bytes=10-11','bytes=10-11']);
});

test('local Q4 and BF16 quality on source weights without loading all experts', async t => {
  const entries = new Map();
  function spec(suffix,shape) {
    const name='model.layers.3.mlp.'+suffix, size=shape.reduce((a,b) => a*b,1)*2;
    entries.set(name,{name,size,start:0,url:'https://test.invalid/'+suffix,dtype:'BF16',shape});
  }
  spec('experts.experts.weight',[256,768,384]);
  spec('experts.output_experts.weight',[256,384,768]);
  spec('moe_gate.weight',[256,1536]); spec('expert_bias',[256]);
  spec('down_proj.weight',[384,1536]); spec('up_proj.weight',[1536,384]);
  spec('shared_experts.fc_1.weight',[1536,1536]); spec('shared_experts.fc_2.weight',[1536,1536]);
  const catalog={tensors:entries}, fixed=fixedSpecs(catalog,3), src=sourceExpertSpecs(catalog,3);
  assert.equal(fixed.gate.shape[0],256);
  t.mock.method(global,'fetch',async (url,opt) => {
    const data=new Uint16Array(768*384);
    for (let i=0; i<data.length; i++) data[i]=i%2 ? 0xc100 : 0x40e0;
    const range=opt.headers.Range.slice(6);
    assert.equal(range,`${5*data.byteLength}-${6*data.byteLength-1}`);
    return new Response(data.buffer,{status:206,headers:{'Content-Range':'bytes '+range+'/'+data.byteLength*256}});
  });
  const {packed,bytes}=await quantizeExpert(src,5);
  const x=new Float32Array(384); x[0]=1; x[1]=-2;
  assert.equal(bytes,1179648);
  assert.equal(quantCPU(packed,0,1,x,false)[0],23);
  const zero=new Float32Array(32).fill(-3.5), ones=new Float32Array(32).fill(1);
  assert.equal(quantCPU(quantizeGroups(zero),0,1,ones,false)[0],-112);
  const input=new Float32Array(dims.hidden); input[0]=1;
  const projections={
    latentIn:new Float32Array(dims.latent*dims.hidden),
    latentOut:new Float32Array(dims.hidden*dims.latent),
    sharedIn:new Float32Array(dims.shared*dims.hidden),
    sharedOut:new Float32Array(dims.hidden*dims.shared)
  };
  projections.latentIn[0]=1; projections.latentOut[0]=1;
  // Each 7, -8 pair contributes -49 after the first ReLU-square.
  const analytic = new Float32Array(dims.hidden); analytic[0] = -384*49;
  const quality=await compareBF16(src,projections,input,{ids:[5],weights:[1]},
    () => packed,analytic);
  assert.equal(quality.blockRelativeL2,0);
  assert.ok(quality.experts[0].relativeL2 < 1e-6);
});
