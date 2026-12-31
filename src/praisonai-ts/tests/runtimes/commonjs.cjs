const assert = require('node:assert/strict');
const { test } = require('node:test');
const praisonai = require('praisonai');

require('./cases.cjs')(praisonai, require('praisonai/testing'), () => import('praisonai'));

test('a test can replace what require() gives', (t) => {
  for (const [name, entry] of [['Agent', praisonai], ['Agent', require('praisonai/core')]]) {
    const { Agent } = entry;
    const { mock } = t.mock.getter(entry, name, () => 'fake');
    assert.equal(entry.Agent, 'fake');
    mock.restore();
    assert.equal(entry.Agent, Agent);
  }
});
