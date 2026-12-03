#!/usr/bin/env node
const chain = require('./bot-pr-review-chain.js');

// Isolate default-off assertions from any ambient ENABLE_QODO_REVIEW env var.
const prevEnableQodo = process.env.ENABLE_QODO_REVIEW;
delete process.env.ENABLE_QODO_REVIEW;

let failed = 0;
function assert(name, cond) {
  if (!cond) {
    console.error('FAIL:', name);
    failed++;
  } else {
    console.log('ok:', name);
  }
}

assert('chainKickPosted satisfied by coderabbit alone by default (Qodo paused)', chain.chainKickPosted([
  { user: { login: 'MervinPraison' }, body: '@coderabbitai review' },
]));
assert('chainKickPosted requires both markers when Qodo enabled', chain.chainKickPosted([
  { user: { login: 'MervinPraison' }, body: '@coderabbitai review' },
  { user: { login: 'MervinPraison' }, body: '/review' },
], { enableQodo: true }));
assert('chainKickPosted false with only coderabbit when Qodo enabled', !chain.chainKickPosted([
  { user: { login: 'MervinPraison' }, body: '@coderabbitai review' },
], { enableQodo: true }));
assert('coderabbitKickPosted detects coderabbit', chain.coderabbitKickPosted([
  { user: { login: 'MervinPraison' }, body: '@coderabbitai review' },
]));
assert('qodoKickPosted detects qodo', chain.qodoKickPosted([
  { user: { login: 'github-actions[bot]' }, body: '/review' },
]));
assert('ignores coderabbit bot comment', !chain.coderabbitKickPosted([
  { user: { login: 'coderabbitai[bot]' }, body: '@coderabbitai review' },
]));
assert('bot PR author match', chain.isBotOpenedPr({ user: { login: 'praisonai-triage-agent[bot]' } }));
assert('generic bot type match', chain.isBotOpenedPr({ user: { login: 'my-bot', type: 'Bot' } }));
assert('human author excluded', !chain.isBotOpenedPr({ user: { login: 'MervinPraison', type: 'User' } }));

(async () => {
  const posted = [];
  const fakeGh = {
    rest: {
      issues: {
        createComment: async ({ body }) => { posted.push(body); },
      },
    },
  };
  const res = await chain.kickReviewChain(fakeGh, 'MervinPraison', 'PraisonAI', 1, null, []);
  assert('kickReviewChain posts only coderabbit by default', res.kicked && res.coderabbit && !res.qodo && posted.length === 1 && posted[0] === '@coderabbitai review');
  const res2 = await chain.kickReviewChain(fakeGh, 'MervinPraison', 'PraisonAI', 1, null, [{ user: { login: 'MervinPraison' }, body: '@coderabbitai review' }]);
  assert('kickReviewChain skips when coderabbit already posted', !res2.kicked && res2.reason === 'already_kicked');
  posted.length = 0;
  const enabled = await chain.kickReviewChain(fakeGh, 'MervinPraison', 'PraisonAI', 1, null, [], { enableQodo: true });
  assert('kickReviewChain posts both markers when Qodo is enabled', enabled.kicked && enabled.coderabbit && enabled.qodo && posted.join('|') === '@coderabbitai review|/review');
  if (prevEnableQodo === undefined) delete process.env.ENABLE_QODO_REVIEW;
  else process.env.ENABLE_QODO_REVIEW = prevEnableQodo;
  process.exit(failed ? 1 : 0);
})();
