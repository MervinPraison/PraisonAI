/**
 * What the live tests print: jest's usual lines without keys, and at the end a
 * table of what was tested and what it cost. In GitHub Actions the table is the
 * summary of the job. Plain JavaScript, because jest does not compile reporters.
 */
const fs = require('node:fs');
const { DefaultReporter } = require('@jest/reporters');
const { openai, anthropic, google } = require('./providers.json');

const PROVIDERS = { openai, anthropic, google };
const standIn = process.env.LIVE_TEST_STAND_IN === '1';
const inWorkflow = process.env.GITHUB_ACTIONS === 'true';

/** The values of every key in the environment, longest first. */
const secrets = Object.entries(process.env)
  // Clients trim a key as well: one that was pasted with a line break is printed without it.
  .map(([name, value = '']) => [name, value.trim()])
  .filter(([name, value]) => /(_KEY|_TOKEN|_SECRET)$/.test(name) && value.length >= 8)
  .map(([, value]) => value).sort((a, b) => b.length - a.length);
const withoutKeys = (text) => secrets.reduce((clean, secret) => clean.split(secret).join('[key]'), String(text))
  .replace(/\b(sk-[\w-]{8}|AIza|AQ\.)[\w-]{10,}/g, '[key]')
  // Providers name the account in their errors, Google as `projects/123` or `project 123`.
  .replace(/\b(org-|proj_)[A-Za-z0-9]{8,}/g, '$1[hidden]')
  .replace(/\b(projects?[/ =:]|project_number[:= ])\d{4,}/gi, '$1[hidden]');

for (const stream of [process.stdout, process.stderr]) {
  const write = stream.write.bind(stream);
  stream.write = (chunk, ...rest) => write(typeof chunk === 'string' ? withoutKeys(chunk) : chunk, ...rest);
}

/**
 * Why a case failed. After the limit is reached the other cases only say so, and so does
 * the second try of the case that reached it. What the checks after such a try say means
 * nothing. jest keeps the errors of the first try in `retryReasons`.
 */
const failuresOf = ({ failureMessages, retryReasons }) => [failureMessages ?? [], retryReasons ?? []]
  .filter((messages) => !messages.some((message) => /^(Error: )?Not run: /.test(message))).flat();
const wasRun = (result) => result.status !== 'failed' || failuresOf(result).length > 0;

const dollars = (value) => `$${value.toFixed(value < 0.01 ? 5 : 4)}`;
const cell = (text) => withoutKeys(text).replace(/\x1b\[[\d;]*m/g, '').replace(/[\r\n|<>`]+/g, ' ').trim();

class LiveReporter extends DefaultReporter {
  constructor(globalConfig, ...rest) {
    super(globalConfig, ...rest);
    this.started = Date.now();
    /** Results of the cases by their full name; the last try counts. */
    this.cases = new Map();
    this.before = process.env.GITHUB_STEP_SUMMARY && fs.existsSync(process.env.GITHUB_STEP_SUMMARY)
      ? fs.readFileSync(process.env.GITHUB_STEP_SUMMARY, 'utf8') : '';
  }

  onTestCaseResult(test, result) {
    super.onTestCaseResult(test, result);
    this.cases.set(result.fullName, result);
    // Written again after each case, so that a run that is stopped from outside leaves one too.
    this.writeSummary(false);
  }

  onTestResult(test, result, all) {
    super.onTestResult(test, result, all);
    for (const each of result.testResults) this.cases.set(each.fullName, each);
    if (result.testExecError) this.broken = `${cell(test.path.split(/[\\/]/).pop())} did not start: ${cell(result.testExecError.message ?? '').slice(0, 300)}`;
  }

  onRunComplete(contexts, all) {
    super.onRunComplete(contexts, all);
    process.stdout.write(`\n${this.writeSummary(true)}\n`);
    const missing = this.missingKeys();
    if (inWorkflow) for (const line of missing) process.stdout.write(`::error title=Not tested::${line}\n`);
    // A run that tested less than it was asked for must not look like one that passed.
    if (missing.length && process.env.LIVE_TEST_REQUIRE_KEYS === '1') this.failure = new Error(missing.join(' '));
  }

  getLastError() {
    return this.failure;
  }

  chosen(id) {
    return ['', 'all', id].includes(process.env.LIVE_TEST_PROVIDER ?? '');
  }

  /** Why nothing was asked of this provider. */
  whyNot(id) {
    if (!this.chosen(id)) return 'not chosen for this run';
    const { keys } = PROVIDERS[id];
    return standIn || keys.some((name) => process.env[name]) ? undefined : `${keys[0]} is missing`;
  }

  missingKeys() {
    return Object.keys(PROVIDERS).filter((id) => this.chosen(id)).flatMap((id) => (this.whyNot(id) ? [`${PROVIDERS[id].label} was not tested: ${this.whyNot(id)}.`] : []));
  }

  ledger() {
    const file = process.env.LIVE_TEST_LEDGER;
    const lines = file && fs.existsSync(file) ? fs.readFileSync(file, 'utf8').split('\n').filter(Boolean).map((line) => JSON.parse(line)) : [];
    const paid = new Map(lines.filter(({ type }) => type === 'paid').map((line) => [line.id, line.usd]));
    const costs = lines.filter(({ type }) => type === 'asked' || type === 'more')
      .map((line) => ({ ...line, usd: line.type === 'more' ? line.usd : paid.get(line.id) ?? line.most, assumed: line.type === 'asked' && !paid.has(line.id) }));
    return { costs, stopped: lines.filter(({ type }) => type === 'stopped').map(({ reason }) => reason) };
  }

  summary(finished) {
    const { costs, stopped } = this.ledger();
    const sum = (list) => list.reduce((total, { usd }) => total + usd, 0);
    const results = [...this.cases.values()].filter(({ status }) => status === 'passed' || status === 'failed');
    const budget = Math.min(Number(process.env.LIVE_TEST_BUDGET) || 0.25, 0.25);
    const assumed = costs.filter((each) => each.assumed);
    const lines = [
      `## Live tests of the JavaScript SDK${standIn ? ' against stand-ins (no provider was asked, no money was spent)' : ''}`, '',
      ...(finished ? [] : ['**This run did not come to its end.**', '']),
      ...stopped.flatMap((reason) => [`**${reason}**`, '']),
      ...(this.broken ? [`**${this.broken}**`, ''] : []),
      `Total cost: **${dollars(sum(costs))}** of ${dollars(budget)} at most, in ${costs.filter(({ type }) => type === 'asked').length} requests and ${Math.round((Date.now() - this.started) / 1000)} seconds.`
        + (assumed.length ? ` ${dollars(sum(assumed))} of it is assumed: ${assumed.length} requests failed or were cancelled, and count with the most they could cost.` : ''), '',
      '| Provider | Model | Result | Cost |', '|---|---|---|---|',
      ...Object.entries(PROVIDERS).map(([id, { label, model }]) => {
        const own = results.filter(({ ancestorTitles }) => ancestorTitles[0] === label);
        const passed = own.filter(({ status }) => status === 'passed').length;
        const left = own.filter((each) => !wasRun(each)).length;
        const said = own.length ? `${passed} passed, ${own.length - passed - left} failed${left ? `, **${left} not run**` : ''}` : `**not tested** (${this.whyNot(id) ?? 'no test ran'})`;
        return `| ${label} | ${model} | ${said} | ${dollars(sum(costs.filter(({ provider }) => provider === id)))} |`;
      }), '',
    ];
    if (results.length) {
      lines.push('| Provider | Way | Case | Result | Seconds | Cost |', '|---|---|---|---|---|---|');
      for (const result of results.filter(wasRun)) {
        const { ancestorTitles: [label, way = ''], title, status, duration, invocations, fullName } = result;
        const again = invocations > 1 ? ' at the second try' : '';
        const why = status === 'failed' ? `: ${cell((failuresOf(result)[0] ?? '').split(/\n\s+at /)[0]).slice(0, 300)}` : '';
        lines.push(`| ${label} | ${way} | ${cell(title)} | ${status}${status === 'passed' ? again : ''}${why} | ${((duration ?? 0) / 1000).toFixed(1)} | ${dollars(sum(costs.filter(({ test }) => test === fullName)))} |`);
      }
      lines.push('');
    }
    return withoutKeys(lines.join('\n'));
  }

  writeSummary(finished) {
    const text = this.summary(finished);
    if (process.env.GITHUB_STEP_SUMMARY) fs.writeFileSync(process.env.GITHUB_STEP_SUMMARY, `${this.before}${text}\n`);
    return text;
  }
}

module.exports = LiveReporter;
