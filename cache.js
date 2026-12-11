// The cache owns each expert in one tier. A GPU eviction reads the packed
// buffer back into RAM. The caller holds the current top-k until submission ends.
class ExpertCache {
  constructor(gpu, load, gpuLimit, ramLimit) {
    this.gpu = gpu;
    this.load = load;
    this.gpuLimit = gpuLimit;
    this.ramLimit = ramLimit;
    this.hot = new Map();
    this.warm = new Map();
    this.hotBytes = 0;
    this.warmBytes = 0;
  }
  async demote(id) {
    const buffer = this.hot.get(id);
    if (buffer.size <= this.ramLimit) {
      const data = new Uint32Array(await this.gpu.read(buffer));
      while (this.warmBytes + data.byteLength > this.ramLimit) {
        const oldest = this.warm.keys().next().value;
        this.warmBytes -= this.warm.get(oldest).byteLength;
        this.warm.delete(oldest);
      }
      this.warm.set(id,data);
      this.warmBytes += data.byteLength;
    }
    this.hot.delete(id);
    this.hotBytes -= buffer.size;
    buffer.destroy();
  }
  async getMany(ids) {
    const hits = {gpu:0, ram:0, net:0, bytes:0};
    const resident = new Set(ids);
    // A later RAM hit may be evicted while an earlier expert is admitted.
    // Keep the active batch alive up to the end of admission.
    const warmBatch = new Map(ids.filter(id => this.warm.has(id)).map(id => [id,this.warm.get(id)]));
    const missing = ids.filter(id => !this.hot.has(id) && !this.warm.has(id));
    const started = performance.now();
    const downloaded = new Map(await Promise.all(missing.map(async id => [id,await this.load(id)])));
    const networkMs = missing.length ? performance.now()-started : 0;
    const buffers = [];
    for (const id of ids) {
      let buffer = this.hot.get(id);
      if (buffer) {
        this.hot.delete(id);
        hits.gpu++;
      } else {
        let packed = warmBatch.get(id);
        if (packed) {
          hits.ram++;
        } else {
          const received = downloaded.get(id);
          packed = received.packed;
          hits.bytes += received.bytes;
          hits.net++;
        }
        while (this.hotBytes + packed.byteLength > this.gpuLimit) {
          const old = [...this.hot.keys()].find(key => !resident.has(key));
          if (old === undefined) throw Error('Le budget GPU doit contenir les six experts du routage.');
          await this.demote(old);
        }
        buffer = this.gpu.upload(packed);
        this.hotBytes += buffer.size;
        if (this.warm.delete(id)) this.warmBytes -= packed.byteLength;
      }
      this.hot.set(id,buffer);
      buffers.push(buffer);
    }
    return {buffers, hits, networkMs};
  }
  clear() {
    for (const buffer of this.hot.values()) buffer.destroy();
    this.hot.clear();
    this.warm.clear();
    this.hotBytes = this.warmBytes = 0;
  }
}
