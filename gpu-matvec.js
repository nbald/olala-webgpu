// Four output rows share a workgroup. Each subgroup reduces its own row entirely
// in registers. The hardware subgroup width can differ between GPU drivers.
export const matSubgroupSource = `
enable subgroups;
requires subgroup_id;
@group(0) @binding(0) var<storage,read> bank: array<u32>;
@group(0) @binding(1) var<storage,read> input: array<vec4f>;
@group(0) @binding(2) var<storage,read_write> output: array<f32>;
@group(0) @binding(3) var<storage,read> p: array<u32>;

fn bf16(word:u32, index:u32) -> f32 {
  return bitcast<f32>(((word >> ((index & 1u) * 16u)) & 65535u) << 16u);
}
fn affine(group:u32) -> vec2f {
  return vec2f(bf16(bank[p[3]+group/2u],group),bf16(bank[p[4]+group/2u],group));
}
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg:vec3u, @builtin(subgroup_id) sg:u32,
        @builtin(num_subgroups) groups:u32, @builtin(subgroup_size) width:u32,
        @builtin(subgroup_invocation_id) lane:u32) {
  let fmt=p[0]; let cols=p[1]; let src=p[5]/4u;
  for(var r=sg;r<4u;r+=groups){
    let row=4u*wg.x+r;
    let base=row*cols;
    var acc=0.0;
    if(fmt==8u){
      for(var j=lane;j<cols/4u;j+=width){
        let word=bank[p[2]+base/4u+j];
        let q=vec4f((vec4u(word)>>vec4u(0,8,16,24)) & vec4u(255u));
        let ab=affine(base/64u+j/16u);
        acc+=dot(ab.x*q+vec4f(ab.y),input[src+j]);
      }
    }else if(fmt==4u){
      for(var j=lane;j<cols/8u;j+=width){
        let word=bank[p[2]+base/8u+j]; let ab=affine(base/32u+j/4u);
        let low=vec4f((vec4u(word)>>vec4u(0,4,8,12)) & vec4u(15u));
        let high=vec4f((vec4u(word)>>vec4u(16,20,24,28)) & vec4u(15u));
        acc+=dot(ab.x*low+vec4f(ab.y),input[src+j*2u]);
        acc+=dot(ab.x*high+vec4f(ab.y),input[src+j*2u+1u]);
      }
    }else{
      for(var j=lane;j<cols/4u;j+=width){
        let i=base+4u*j; var weights:vec4f;
        if(fmt==32u){
          let k=p[2]+i;
          weights=bitcast<vec4f>(vec4u(bank[k],bank[k+1u],bank[k+2u],bank[k+3u]));
        }else{
          let k=p[2]+i/2u; let lo=bank[k]; let hi=bank[k+1u];
          weights=vec4f(bf16(lo,0u),bf16(lo,1u),bf16(hi,0u),bf16(hi,1u));
        }
        acc+=dot(weights,input[src+j]);
      }
    }
    let result=subgroupAdd(acc);
    if(subgroupElect()){
      output[p[6]+row]=select(result,max(result,0.0)*max(result,0.0),p[7]!=0u);
    }
  }
}`;
