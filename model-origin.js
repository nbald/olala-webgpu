// Public HTTPS bucket/CDN base, optionally including a bucket or path prefix.
// Q4 and tokenizer mirror the pinned MLX revision. The optional Q8 expert
// packets below are derived from the pinned original BF16 revision.
export const MODEL_STORAGE_BASE = 'https://olala-demo.s3.gra.io.cloud.ovh.net';
export const BENCH_BF16_BASE = 'https://huggingface.co';

const Q4_DIRECTORY =
  '/OVHaiLLM/Olala-v1.0-mini-7A1B-MLX/resolve/9878ae6397873e31547cde7e6daef5e7e3eb381b/q4e8/';
const Q8_DIRECTORY =
  '/OVHaiLLM/Olala-v1.0-mini-7A1B/resolve/b40f8165ee2254c18601220e19842600c6d91794/q8-g64-v1/';
const Q8_HASHES = new Map([
  [3, 'b6b962e77d8a9a5cc1e9793369906942406c490834b242e7d5b4269df4cfb750'],
  [66, 'c848baa97c754145d0657deb037f2e6735b16345413c0710c14443b3b9aa3098'],
  [107, 'ae86d6547e68a678558c1063a666c811129389c11382c645492c46fd1eb06f84'],
  [184, '555abd49046326a1765d11d6fa9aa83e6d0c111399c12539f558d0d71221274c'],
]);
const MIRRORED = new Set([
  Q4_DIRECTORY + 'model.safetensors',
  Q4_DIRECTORY + 'tokenizer.json',
]);
const OBJECTS = new Set([
  ...MIRRORED,
  ...Array.from(Q8_HASHES.keys(), (id) => Q8_DIRECTORY + '0-' + id + '.pack'),
]);

export function publicBase(value) {
  if (value === '') return '';
  const message =
    'Base OVHcloud S3 invalide : utilisez une URL HTTPS publique sans identifiants, paramètres ni fragment.';
  if (
    typeof value !== 'string' ||
    !value.startsWith('https://') ||
    /[?#\\\s]/.test(value)
  )
    throw Error(message);
  let url;
  try {
    url = new URL(value);
  } catch {
    throw Error(message);
  }
  const hostname = url.hostname.toLowerCase();
  const labels = hostname.split('.');
  const dnsLabel = /^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?$/;
  if (
    url.username ||
    url.password ||
    value.slice(8).split('/')[0].includes('@') ||
    labels.length < 2 ||
    !labels.every((label) => dnsLabel.test(label)) ||
    !/[a-z]/.test(labels.at(-1)) ||
    [
      'local',
      'localhost',
      'internal',
      'intranet',
      'lan',
      'home',
      'arpa',
      'invalid',
      'test',
      'onion',
    ].includes(labels.at(-1))
  )
    throw Error(message);
  return url.href.replace(/\/+$/, '');
}

const configuredBase = publicBase(MODEL_STORAGE_BASE);
export const MODEL_SOURCE_LABEL = configuredBase
  ? 'Hugging Face / OVHcloud S3'
  : 'Hugging Face';

export function hasHubCopy(canonicalURL) {
  const path = new URL(canonicalURL).pathname;
  return !OBJECTS.has(path) || MIRRORED.has(path);
}

export function publishedQ8Pack(layer, id) {
  const sha256 = Q8_HASHES.get(id);
  if (!configuredBase || layer !== 0 || !sha256) return null;
  return {
    url: 'https://huggingface.co' + Q8_DIRECTORY + '0-' + id + '.pack',
    sha256,
  };
}

export function modelObjectURL(canonicalURL, base = configuredBase) {
  const root = publicBase(base);
  if (!root) return null;
  const url = new URL(canonicalURL);
  if (url.origin !== 'https://huggingface.co' || !OBJECTS.has(url.pathname))
    return null;
  return root + url.pathname;
}
