// Benchmark worker for Node.js targets: runs ONE workload for ONE adapter.
//
// The Node twin of ../worker.py: same workloads, same parameters and the same
// JSON shapes, so bench.py derives the 21 metrics for npm packages with the
// exact code it uses for Python frameworks.
//
//   node --expose-gc worker.cjs --adapter adapters/praisonai.cjs --workload single \
//        --base-url http://127.0.0.1:18080/v1 --out result.json [--param k=v ...]
//
// Packages resolve through NODE_PATH (set by bench.py to the install's
// node_modules). Framework output is silenced; the result is written to --out.
'use strict';
const { performance } = require('node:perf_hooks');
const fs = require('node:fs');
const path = require('node:path');

const MODULES_AT_START = Object.keys(require.cache).length;
const INSTRUCTIONS = 'You are a concise assistant.';
const PROMPT = 'What is the capital of France?';
const TOOL_PROMPT = 'What is the weather in Paris?';

// ------------------------------------------------------------- helpers
function stats(values) {
  const v = [...values].sort((a, b) => a - b);
  if (!v.length) return { n: 0 };
  const pct = (p) => {
    const k = (v.length - 1) * p, lo = Math.floor(k), hi = Math.min(lo + 1, v.length - 1);
    return v[lo] + (v[hi] - v[lo]) * (k - lo);
  };
  const mean = v.reduce((a, b) => a + b, 0) / v.length;
  const sd = v.length > 1 ? Math.sqrt(v.reduce((a, b) => a + (b - mean) ** 2, 0) / (v.length - 1)) : 0;
  return { n: v.length, median: pct(0.5), mean, p95: pct(0.95), p99: pct(0.99), min: v[0], max: v[v.length - 1],
           stdev: sd, iqr: pct(0.75) - pct(0.25), samples: sample(values) };
}

// Raw samples (capped) so `bench.py compare` can run significance tests.
function sample(values, cap = 2000) {
  if (values.length <= cap) return values.map((x) => +x.toFixed(4));
  const step = values.length / cap;
  return Array.from({ length: cap }, (_, i) => +values[Math.floor(i * step)].toFixed(4));
}

async function mock(baseUrl, p, method = 'GET') {
  const root = baseUrl.replace(/\/v1$/, '');
  const r = await fetch(root + p, { method });
  return r.json();
}
const requestsSoFar = async (baseUrl) => (await mock(baseUrl, '/stats')).requests;

const mib = (bytes) => bytes / 2 ** 20;
const mem = {
  full() {
    const out = { rss_mib: mib(process.memoryUsage().rss) };
    try { // Linux: USS = private pages, PSS = proportional share
      const t = fs.readFileSync('/proc/self/smaps_rollup', 'utf8');
      const kb = (k) => { const m = t.match(new RegExp(`^${k}:\\s+(\\d+)`, 'm')); return m ? +m[1] : 0; };
      out.uss_mib = (kb('Private_Clean') + kb('Private_Dirty')) / 1024;
      out.pss_mib = kb('Pss') / 1024;
    } catch { /* not Linux: RSS only */ }
    return out;
  },
  peakSelf: () => process.resourceUsage().maxRSS / 1024, // KB -> MiB
  cpu: () => { const c = process.cpuUsage(); return (c.user + c.system) / 1e6; },
};
const gc = () => { if (global.gc) global.gc(); };
const ok = (text) => typeof text === 'string' && text.includes('Hello world');
const now = () => performance.now();

// --------------------------------------------------------------- workloads
const W = {};

W.import = async (ad) => {
  const before = Object.keys(require.cache).length;
  const t = now();
  ad.doImport();
  return { import_ms: now() - t, modules_added_by_import: Object.keys(require.cache).length - before,
           modules_total: Object.keys(require.cache).length };
};

W.cold = async (ad) => {
  ad.doImport();
  ad.makeAgent(INSTRUCTIONS);
  process.exit(0); // timed externally by pyperf, like helpers/cold.py
};

W.first_task = async (ad) => {
  ad.doImport();
  const agent = ad.makeAgent(INSTRUCTIONS);
  const t = now();
  const out = await ad.task(agent, PROMPT);
  return { first_task_ms: now() - t, ready_to_done_ms_since_interpreter_start: now(),
           modules_total_after_first_task: Object.keys(require.cache).length, success: ok(out) };
};

W.init = async (ad, a, p) => {
  const n = +(p.n ?? 200);
  ad.doImport();
  const before = Object.keys(require.cache).length;
  let t = now();
  const keep = [ad.makeAgent(INSTRUCTIONS)];
  const cold = now() - t;
  const after = Object.keys(require.cache).length;
  const warm = [];
  for (let i = 0; i < n; i++) { t = now(); keep.push(ad.makeAgent(INSTRUCTIONS)); warm.push(now() - t); }
  return { cold_init_ms: cold, warm_init_ms: stats(warm), modules_added_by_first_init: after - before,
           modules_total: after };
};

async function runTasks(ad, a, p, kind) {
  const warm = +(p.warmup ?? 10), n = +(p.n ?? 100);
  ad.doImport();
  let run;
  if (kind === 'single') { const ag = ad.makeAgent(INSTRUCTIONS); run = () => ad.task(ag, PROMPT); }
  else if (kind === 'tool') { const ag = ad.makeAgent(INSTRUCTIONS, true); run = () => ad.task(ag, TOOL_PROMPT); }
  else if (kind === 'multistep') run = () => ad.multistep(INSTRUCTIONS, PROMPT);
  else run = () => ad.multiagent(INSTRUCTIONS, PROMPT);
  for (let i = 0; i < warm; i++) await run();
  gc();
  const memAfterWarmup = mem.full();
  const lat = []; let succ = 0, fails = 0, peak = memAfterWarmup.rss_mib;
  const r0 = await requestsSoFar(a.baseUrl);
  const c0 = mem.cpu(), w0 = now();
  for (let i = 0; i < n; i++) {
    const t = now();
    try { (ok(await run()) ? succ++ : fails++); } catch { fails++; }
    lat.push(now() - t);
    if (i % 20 === 0) peak = Math.max(peak, mib(process.memoryUsage().rss));
  }
  const wall = (now() - w0) / 1e3, cpu = mem.cpu() - c0;
  const reqs = (await requestsSoFar(a.baseUrl)) - r0;
  return { task_ms: stats(lat), tasks: n, success: succ, failures: fails,
           cpu_s_per_task: cpu / n, cpu_util_pct_of_one_core: wall ? (100 * cpu) / wall : null,
           requests_per_task: reqs / n, requests_per_successful_task: succ ? reqs / succ : null,
           memory_after_warmup: memAfterWarmup, peak_rss_sampled_mib: peak, peak_rss_kernel_mib: mem.peakSelf() };
}
for (const k of ['single', 'tool', 'multistep', 'multiagent']) W[k] = (ad, a, p) => runTasks(ad, a, p, k);

W.history = async (ad, a, p) => {
  const turns = +(p.turns ?? 200), bucket = +(p.bucket ?? 40);
  ad.doImport();
  const agent = ad.makeAgent(INSTRUCTIONS);
  let state = await ad.newConversation(agent);
  const lat = [];
  for (let i = 0; i < turns; i++) {
    const t = now();
    state = await ad.chat(agent, state, `Message ${i}: ${PROMPT}`);
    lat.push(now() - t);
  }
  const buckets = [];
  for (let s = 0; s < turns; s += bucket) {
    const chunk = lat.slice(s, s + bucket);
    buckets.push({ turns: `${s}-${s + chunk.length - 1}`, history_messages_at_start: 2 * s,
                   median_ms: stats(chunk).median });
  }
  return { buckets, turns };
};

// One agent per slot; slots pull from a shared counter until the batch is done.
W.concurrent = async (ad, a, p) => {
  const levels = String(p.levels ?? '1,4,16,32').split(',').map(Number);
  const perSlot = +(p.per_slot ?? 25), minTasks = +(p.min_tasks ?? 100);
  ad.doImport();
  const results = [];
  for (const c of levels) {
    const agents = Array.from({ length: c }, () => ad.makeAgent(INSTRUCTIONS));
    await Promise.all(agents.map((ag) => ad.task(ag, PROMPT))); // warm each slot
    const total = Math.max(minTasks, c * perSlot);
    let next = 0, fails = 0;
    const lat = [], errors = [];
    const slot = async (ag) => {
      while (next < total) {
        next++;
        const t = now();
        try { if (!ok(await ad.task(ag, PROMPT))) fails++; }
        catch (e) { fails++; errors.push(String(e).slice(0, 200)); }
        lat.push(now() - t);
      }
    };
    const c0 = mem.cpu(), w0 = now();
    await Promise.all(agents.map(slot));
    const wall = (now() - w0) / 1e3, cpu = mem.cpu() - c0;
    results.push({ concurrency: c, tasks: total, failures: fails, tasks_per_s: (total - fails) / wall,
                   latency_ms: stats(lat), cpu_s_per_task: cpu / total, cpu_util_pct_of_one_core: (100 * cpu) / wall,
                   first_errors: errors.slice(0, 3) });
  }
  return { mode: 'event-loop', levels: results, peak_rss_kernel_mib: mem.peakSelf() };
};

W.soak = async (ad, a, p) => {
  const warm = +(p.warmup ?? 200), n = +(p.n ?? 3000), every = +(p.every ?? 250);
  ad.doImport();
  const agent = ad.makeAgent(INSTRUCTIONS);
  for (let i = 0; i < warm; i++) await ad.task(agent, PROMPT);
  const samples = [];
  for (let i = 1; i <= n; i++) {
    await ad.task(agent, PROMPT);
    if (i % every === 0) { gc(); samples.push({ tasks: i, ...mem.full() }); }
  }
  const slope = (key) => {
    const pts = samples.filter((s) => key in s);
    if (pts.length < 3) return null;
    const mx = pts.reduce((x, s) => x + s.tasks, 0) / pts.length;
    const my = pts.reduce((x, s) => x + s[key], 0) / pts.length;
    const den = pts.reduce((x, s) => x + (s.tasks - mx) ** 2, 0);
    return (1000 * pts.reduce((x, s) => x + (s.tasks - mx) * (s[key] - my), 0)) / den;
  };
  return { samples, rss_mib_per_1000_tasks: slope('rss_mib'), uss_mib_per_1000_tasks: slope('uss_mib'), tasks: n,
           gc_exposed: Boolean(global.gc) };
};

W.tokens = async (ad, a) => {
  ad.doImport();
  const out = {};
  for (const [name, withTools, prompt] of [['single', false, PROMPT], ['tool', true, TOOL_PROMPT]]) {
    const agent = ad.makeAgent(INSTRUCTIONS, withTools);
    await mock(a.baseUrl, '/reset', 'POST');
    const res = await ad.task(agent, prompt);
    out[name] = { requests: await mock(a.baseUrl, '/captured'), success: ok(res) };
  }
  Object.assign(out, { instructions: INSTRUCTIONS, prompt: PROMPT, tool_prompt: TOOL_PROMPT });
  return out;
};

const NEEDS = { tool: 'makeAgent', multistep: 'multistep', multiagent: 'multiagent', history: 'chat' };

// ------------------------------------------------------------------ main
function parseArgs(argv) {
  const a = { params: {} };
  for (let i = 2; i < argv.length; i += 2) {
    const k = argv[i].replace(/^--/, ''), v = argv[i + 1];
    if (k === 'param') { const j = v.indexOf('='); a.params[v.slice(0, j)] = v.slice(j + 1); }
    else a[k.replace(/-(\w)/g, (_, c) => c.toUpperCase())] = v;
  }
  return a;
}

async function main() {
  const a = parseArgs(process.argv);
  process.env.OPENAI_BASE_URL = a.baseUrl;
  process.env.OPENAI_API_KEY = process.env.OPENAI_API_KEY || 'sk-bench';
  // Silence framework output: results go to --out only.
  const sink = a.log ? fs.createWriteStream(a.log, { flags: 'a' }) : null;
  const quiet = (chunk, enc, cb) => { if (sink) sink.write(chunk); if (typeof enc === 'function') enc(); else if (cb) cb(); return true; };
  process.stdout.write = quiet; process.stderr.write = quiet;
  for (const k of ['log', 'info', 'warn', 'error', 'debug']) console[k] = () => {};
  const ad = require(path.resolve(a.adapter));
  const t0 = now();
  let res;
  try {
    const unsupported = (ad.UNSUPPORTED || {})[a.workload];
    if (unsupported) res = { status: 'not_applicable', reason: unsupported };
    else if (NEEDS[a.workload] && !ad[NEEDS[a.workload]]) res = { status: 'not_applicable', reason: `adapter has no ${NEEDS[a.workload]}` };
    else res = { status: 'ok', ...(await W[a.workload](ad, a, a.params)) };
  } catch (e) {
    res = { status: 'error', error: String((e && e.stack) || e).slice(0, 2000) };
  }
  Object.assign(res, { workload: a.workload, node: process.version, workload_wall_s: (now() - t0) / 1e3,
                       modules_at_start: MODULES_AT_START });
  fs.writeFileSync(a.out, JSON.stringify(res));
  // Non-zero on error so an externally timed run (pyperf cold start) fails instead of timing an error.
  process.exit(res.status === 'error' ? 1 : 0);
}

main();
