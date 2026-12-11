import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { existsSync } from 'node:fs';
import { readFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { DirectQuant } from '../hf-quant.js';
import { HubFile } from '../hf-range.js';
import {
  MODEL_STORAGE_BASE,
  publishedQ8Pack,
  modelObjectURL,
} from '../model-origin.js';

const revision = 'b40f8165ee2254c18601220e19842600c6d91794';
const root =
  'https://huggingface.co/OVHaiLLM/Olala-v1.0-mini-7A1B/resolve/' + revision;
const directory = join(
  process.env.OLALA_MODEL_DIR ||
    join(tmpdir(), 'olala-q4e8-' + process.getuid?.()),
  'q8-g64-v1-' + revision,
);

test('le profil livré charge les paquets Q8 depuis le bucket et vérifie leur empreinte', async (t) => {
  const calls = [];
  const mock = t.mock.method(globalThis, 'fetch', async (target, init) => {
    assert.equal(new URL(target).origin, MODEL_STORAGE_BASE);
    assert.equal(init.headers.Range, 'bytes=0-626687');
    assert.equal(init.method ?? 'GET', 'GET');
    calls.push(target);
    return new Response(new Uint8Array(626688), { status: 206 });
  });
  const source = new DirectQuant();
  await assert.rejects(source.expert(0, 184), /SHA-256/);
  assert.deepEqual(calls, [
    MODEL_STORAGE_BASE + new URL(root + '/q8-g64-v1/0-184.pack').pathname,
  ]);
  assert.equal(source.recent.size, 0);
  assert.equal(publishedQ8Pack(0, 185), null);
  assert.equal(publishedQ8Pack(1, 184), null);
  assert.equal(modelObjectURL(root + '/model.safetensors'), null);
  assert.equal(mock.mock.callCount(), 1);
});

test(
  'les quatre paquets Q8 du profil reproduisent la référence Python et restent réutilisables',
  {
    skip: ![3, 66, 107, 184].every((id) =>
      existsSync(join(directory, '0-' + id + '.pack')),
    ),
  },
  async (t) => {
    let reads = 0;
    t.mock.method(globalThis, 'fetch', async (target, init) => {
      assert.equal(new URL(target).origin, MODEL_STORAGE_BASE);
      assert.equal(init.headers.Range, 'bytes=0-626687');
      const key = new URL(target).pathname.split('/').pop();
      reads++;
      return new Response(await readFile(join(directory, key)), {
        status: 206,
      });
    });
    const source = new DirectQuant();
    for (const id of [3, 66, 107, 184]) {
      const actual = await source.expert(0, id);
      const expected = await readFile(join(directory, '0-' + id + '.pack'));
      assert.deepEqual(new Uint8Array(actual), new Uint8Array(expected));
      assert.equal(await source.expert(0, id), actual);
    }
    assert.equal(reads, 4);
  },
);

test('le paquet place les deux matrices, leurs échelles et leurs biais comme precision.py', async () => {
  const values = 768 * 384,
    rawBytes = values * 2,
    bank = 256 * rawBytes;
  const spec = (rows, cols, start) => ({
    shape: [256, rows, cols],
    dtype: 'BF16',
    data_offsets: [start, start + bank],
  });
  const header = new TextEncoder().encode(
    JSON.stringify({
      'model.layers.0.mlp.experts.experts.weight': spec(768, 384, 0),
      'model.layers.0.mlp.experts.output_experts.weight': spec(384, 768, bank),
    }),
  );
  const prefix = new ArrayBuffer(8);
  new DataView(prefix).setBigUint64(0, BigInt(header.length), true);
  // Span 255, scale 1. Values .5, 1.5 and 2.5 exercise ties in both directions.
  const input = new Uint16Array(values);
  input.set([0, 0x437f, 0x3f00, 0x3fc0, 0x4020]);
  const output = new Uint16Array(values).fill(0xbf80); // constant -1
  const parts = new Map([
    [0, prefix],
    [8, header.buffer],
    [8 + header.length + rawBytes * 3, input.buffer],
    [8 + header.length + bank + rawBytes * 3, output.buffer],
  ]);
  let reads = 0;
  const reader = {
    async read(start, size) {
      reads++;
      const part = parts.get(start);
      assert.equal(part?.byteLength, size);
      return part;
    },
  };
  const source = new DirectQuant(reader);
  const packet = await source.expert(0, 3);
  const view = new DataView(packet);
  const matrixBytes = values + 4 * (values / 64);
  assert.equal(packet.byteLength, matrixBytes * 2);
  assert.deepEqual([...new Uint8Array(packet, 0, 5)], [0, 255, 0, 2, 2]);
  assert.equal(view.getUint16(values, true), 0x3f80);
  assert.equal(view.getUint16(matrixBytes + values, true), 0);
  assert.equal(
    view.getUint16(matrixBytes + values + 2 * (values / 64), true),
    0xbf80,
  );
  assert.equal(await source.expert(0, 3), packet);
  assert.equal(reads, 4);
});

test(
  'l’expert 0/184 du Hub est identique à precision.q8_expert(0, 184)',
  {
    skip: process.env.OLALA_HF_INTEGRATION !== '1',
  },
  async () => {
    const bf16File = new HubFile(
      root + '/model.safetensors',
      13579677592,
      undefined,
      '',
    );
    const packet = await new DirectQuant(bf16File).expert(0, 184);
    assert.equal(
      createHash('sha256').update(new Uint8Array(packet)).digest('hex'),
      '555abd49046326a1765d11d6fa9aa83e6d0c111399c12539f558d0d71221274c',
    );
  },
);
