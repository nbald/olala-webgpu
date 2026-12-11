import { test } from 'node:test';
import assert from 'node:assert/strict';
import { ChatEngine } from '../chat-engine.js';

test('mobile pages share one buffer and respect pending work, abort and allocation failure', async () => {
  const events = [];
  const engine = Object.create(ChatEngine.prototype);
  const sizes = { 'fixed/0': 2048, 'fixed/1': 4096, 'head/0': 1024 };
  let settled = Promise.resolve();
  let allocationError;
  engine.readModel = async (route) => {
    events.push(['read', route]);
    return new ArrayBuffer(sizes[route]);
  };
  engine.d = {
    queue: {
      onSubmittedWorkDone: () => settled,
      writeBuffer: (page, offset, bytes) =>
        events.push(['write', page.size, offset, bytes.byteLength]),
    },
    pushErrorScope() {},
    popErrorScope: async () => allocationError,
  };
  engine.groups = new Map();
  engine.buffer = (size) => ({ size });
  engine.releaseBuffer = (page) => events.push(['release', page.size]);
  const signal = new AbortController().signal;
  const layer = { layout: { 'mlp.expert_bias': 0 } };
  const first = await engine.loadWeightPage('fixed/0', {}, signal, layer);
  assert.equal(layer.bias.byteLength, 1024);
  assert.equal(layer.bias.buffer.byteLength, 1024);
  assert.equal(await engine.loadWeightPage('head/0', {}, signal), first);
  const expected = [
    ['read', 'fixed/0'], ['write', 2048, 0, 2048],
    ['read', 'head/0'], ['write', 2048, 0, 1024],
  ];
  assert.deepEqual(events, expected);

  const controller = new AbortController();
  let finish;
  settled = new Promise((resolve) => { finish = resolve; });
  const pending = engine.loadWeightPage('fixed/1', {}, controller.signal);
  controller.abort();
  finish();
  await assert.rejects(pending, { name: 'AbortError' });
  expected.push(['read', 'fixed/1']);
  assert.deepEqual(events, expected);
  assert.equal(engine.weightPage, first);

  engine.groups.set('layout', {});
  allocationError = { message: 'out of memory' };
  await assert.rejects(engine.loadWeightPage('fixed/1', {}, signal), /Mémoire GPU/);
  expected.push(['read', 'fixed/1'], ['release', 2048], ['release', 4096]);
  assert.deepEqual(events, expected);
  assert.equal(engine.weightPage, null);
  assert.equal(engine.groups.size, 0);
  allocationError = null;
  const next = await engine.loadWeightPage('fixed/1', {}, signal);
  assert.equal(next.size, 4096);
  assert.equal(await engine.loadWeightPage('head/0', {}, signal), next);
});
