/**
 * Runs `praisonai/mobile` on a phone. run.sh puts this file into a new React
 * Native app; read-log.mjs reads the lines that it prints.
 *
 * An app must never hold a provider's key: whoever has the app can read it. Here
 * the models are server.mjs on the build machine, and the key is no key. In an
 * app of your own, `baseURL` is a server of yours that adds the key.
 */
import React, { useEffect, useState } from 'react';
import { Platform, ScrollView, Text } from 'react-native';
import { Agent, randomUUID } from 'praisonai/mobile';

// `adb reverse tcp:8787 tcp:8787` takes it to the build machine.
const SERVER = 'http://127.0.0.1:8787';
const LIMIT_MS = 20_000;

const agent = (options) => new Agent({ instructions: 'Be brief.', llm: 'gpt-4o-mini', apiKey: 'none', baseURL: `${SERVER}/v1`, ...options });
const lastQuestion = async () => (await fetch(`${SERVER}/last`)).json();

const show = (value) => JSON.stringify(value) ?? String(value);
function same(got, wanted) {
  if (show(got) !== show(wanted)) throw new Error(`${show(got)} instead of ${show(wanted)}`);
}
async function rejects(promise, property, wanted) {
  const error = await promise.then((answer) => { throw new Error(`answered ${show(answer)} instead of stopping`); }, (reason) => reason);
  if (error?.[property] !== wanted) throw new Error(`${property} is ${show(error?.[property])} instead of ${show(wanted)}: ${error?.message}`);
}

let warnings = [];
const warn = console.warn;
console.warn = (...parts) => {
  warnings.push(parts.join(' '));
  warn(...parts);
};

const weather = {
  name: 'weather',
  description: 'The weather in a city',
  parameters: { type: 'object', properties: { city: { type: 'string' } }, required: ['city'] },
  execute: async ({ city }) => `${city} sunny`,
};

/** The names are also in read-log.mjs, which misses a check that did not run. */
const CHECKS = {
  async answer() {
    same(await agent().chat('hi'), 'one two');
  },
  async memory() {
    const one = agent();
    await one.chat('hi');
    same(await one.chat('again'), 'one two');
    same((await lastQuestion()).messages.map(({ role }) => role), ['system', 'user', 'assistant', 'user']);
  },
  /** `fetch` of React Native has no body to read from: the text comes all at once, and one warning says why. */
  async 'stream-whole'() {
    let text = '';
    for await (const piece of agent().stream('hi')) text += piece;
    same(text, 'one two');
    same(warnings.filter((text) => text.includes('cannot stream')).length, 1);
  },
  async tool() {
    const seen = [];
    for await (const event of agent({ tools: [weather] }).streamEvents('weather')) seen.push(event.output ?? event.type);
    same([seen[0], seen[1], seen.at(-1)], ['tool_call', 'Rome sunny', 'finish']);
  },
  /** Hermes keeps no parameter names, so one warning for each function names `tool()`, and values are never mixed up. */
  async 'plain-function-tool'() {
    const hermes = Boolean(global.HermesInternal);
    const resultOf = async (tool) => {
      for await (const event of agent({ tools: [tool] }).streamEvents('weather')) if (event.type === 'tool_result') return event;
    };
    const one = { async weather({ city }) { return `${city} sunny`; } };
    for (let i = 0; i < 2; i++) same((await resultOf(one.weather)).output, 'Rome sunny');
    const told = warnings.filter((text) => text.includes("'weather'") && text.includes('tool({ name, description, parameters, execute })'));
    same(told.length, hermes ? 1 : 0);

    const two = { weather(city, unit) { return `${city} ${unit ?? 'C'}`; } };
    const { ok, output } = await resultOf(two.weather);
    same([ok, output.includes('Use tool({')], [!hermes, hermes]);
  },
  async typed() {
    const output = { type: 'object', properties: { city: { type: 'string' }, degrees: { type: 'number' } }, required: ['city', 'degrees'] };
    same(await agent().chat('Where?', { output }), { city: 'Rome', degrees: 21 });
  },
  async cancel() {
    const caller = new AbortController();
    setTimeout(() => caller.abort(), 200);
    await rejects(agent().chat('slow', { signal: caller.signal }), 'name', 'AbortError');
  },
  async 'time-limit'() {
    await rejects(agent({ maxExecutionTime: 0.2 }).chat('slow'), 'code', 'TIME_LIMIT');
  },
  async knowledge() {
    const one = agent({ knowledge: ['The code of the door is 4711.'] });
    same(await one.chat('What is the code of the door?'), 'one two');
    same(show(await lastQuestion()).includes('4711'), true);
  },
  async claude() {
    same(await agent({ llm: 'anthropic/claude-haiku-5-5' }).chat('hi'), 'one two');
  },
  async gemini() {
    same(await agent({ llm: 'google/gemini-3.8-flash', baseURL: `${SERVER}/v1beta` }).chat('hi'), 'one two');
  },
  async uuid() {
    const ids = [randomUUID(), randomUUID()];
    same([ids[0].length, ids[1].length, ids[0] !== ids[1]], [36, 36, true]);
  },
};

async function runChecks(print) {
  const version = Object.values(Platform.constants.reactNativeVersion).filter((part) => part != null).join('.');
  const engine = global.HermesInternal?.getRuntimeProperties?.()['OSS Release Version'];
  print(`PRAISON_CHECK info React Native ${version}, ${Platform.OS} ${Platform.Version}, Hermes ${engine ?? 'is not the engine'}`);
  let failures = 0;
  for (const [name, check] of Object.entries(CHECKS)) {
    const start = Date.now();
    let timer;
    const limit = new Promise((_, reject) => { timer = setTimeout(() => reject(new Error(`no end after ${LIMIT_MS} ms`)), LIMIT_MS); });
    try {
      await Promise.race([check(), limit]);
      print(`PRAISON_CHECK ok ${name} ${Date.now() - start}ms`);
    } catch (error) {
      failures++;
      print(`PRAISON_CHECK fail ${name}: ${String(error?.stack || error).replace(/\s+/g, ' ').slice(0, 1000)}`);
    } finally {
      clearTimeout(timer);
    }
  }
  print(`PRAISON_CHECK done ${failures}`);
}

export default function App() {
  const [lines, setLines] = useState([]);
  useEffect(() => {
    runChecks((line) => {
      console.log(line);
      setLines((before) => [...before, line]);
    });
  }, []);
  return (
    <ScrollView style={{ padding: 40 }}>
      {lines.map((line) => <Text key={line}>{line}</Text>)}
    </ScrollView>
  );
}
