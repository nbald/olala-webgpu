// Each retained allocation contains distinct nonzero page contents. This makes
// lazy zero pages and duplicate pages poor substitutes for real model weights.
const MIB = 1024 ** 2;
const CHUNK = 16 * MIB;
const blocks = [];
let retained = 0,
  sequence = 0,
  round = 0;

function word(index, seed) {
  const x = (index + seed) >>> 0;
  const mixed = Math.imul(x ^ (x >>> 16), 0x85ebca6b);
  return (mixed ^ (mixed >>> 13)) >>> 0;
}

function exercise(block) {
  const data = block.data;
  const seed = Math.imul(++sequence, 0x9e3779b1) >>> 0;
  for (let i = 0; i < data.length; i++) data[i] = word(i, seed);
  for (let i = 0; i < data.length; i++) {
    if (data[i] !== word(i, seed))
      throw Error('La vérification de la RAM a échoué.');
  }
  block.seed = seed;
}

self.onmessage = ({ data: request }) => {
  try {
    if (request.type === 'grow') {
      const target = request.target;
      if (!Number.isSafeInteger(target) || target < retained || target % 4)
        throw RangeError('Palier RAM invalide.');
      while (retained < target) {
        const size = Math.min(CHUNK, target - retained);
        const block = { data: new Uint32Array(size / 4), seed: 0 };
        exercise(block);
        blocks.push(block);
        retained += size;
        self.postMessage({ progress: true });
      }
      self.postMessage({ result: retained });
    } else if (request.type === 'sample') {
      if (!blocks.length) throw Error('Aucun bloc RAM à vérifier.');
      // Revisit earlier allocations after the GPU has also reached its target.
      for (const { data, seed } of blocks) {
        const offset = (round * 257) % Math.min(16384, data.length);
        for (let i = offset; i < data.length; i += 16384) {
          if (data[i] !== word(i, seed))
            throw Error('Le contenu de la RAM a changé.');
        }
      }
      const block = blocks[round++ % blocks.length];
      const started = performance.now();
      exercise(block);
      self.postMessage({
        result: {
          bytes: block.data.byteLength,
          ms: Math.max(0.01, performance.now() - started),
        },
      });
    } else throw Error('Opération de calibration inconnue.');
  } catch (error) {
    self.postMessage({ error: error.message || 'Échec du test RAM.' });
  }
};
