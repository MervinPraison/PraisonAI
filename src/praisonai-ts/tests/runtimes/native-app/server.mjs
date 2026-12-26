/**
 * A stand-in for OpenAI, Claude and Gemini, for App.js. Plain Node, no packages, no cost.
 *
 *   node server.mjs [port]      # 127.0.0.1:8787
 *
 * A question with the word "weather" gets a call of the tool `weather`, one with
 * "slow" an answer after three seconds, one that asks for a schema gets JSON, and
 * every other one gets "one two", in two pieces when a stream was asked for.
 * `GET /last` gives the body of the last question back.
 */
import http from 'node:http';

const port = Number(process.argv[2] ?? 8787);
let last = {};

const event = (value) => `${value.type ? `event: ${value.type}\n` : ''}data: ${JSON.stringify(value)}\n\n`;

/** One function for each provider: from what to say to `[body as JSON, pieces of a stream]`. */
const PROVIDERS = {
  '/chat/completions': ({ pieces, tool, model }) => {
    const base = { id: 'chat_1', created: 1, model };
    const usage = { prompt_tokens: 10, completion_tokens: 2, total_tokens: 12 };
    const finish_reason = tool ? 'tool_calls' : 'stop';
    const call = tool && [{ index: 0, id: 'call_1', type: 'function', function: { name: tool.name, arguments: JSON.stringify(tool.args) } }];
    const delta = (value, finish = null) =>
      event({ ...base, object: 'chat.completion.chunk', choices: [{ index: 0, delta: value, finish_reason: finish }] });
    return [
      { ...base, object: 'chat.completion', usage, choices: [{ index: 0, finish_reason, message: { role: 'assistant', content: tool ? null : pieces.join(''), ...(tool && { tool_calls: call }) } }] },
      [
        ...(tool ? [delta({ role: 'assistant', tool_calls: call })] : pieces.map((content) => delta({ content }))),
        delta({}, finish_reason), event({ ...base, object: 'chat.completion.chunk', choices: [], usage }), 'data: [DONE]\n\n',
      ],
    ];
  },
  '/messages': ({ pieces, model }) => {
    const message = { id: 'msg_1', type: 'message', role: 'assistant', model, content: [], stop_reason: null, usage: { input_tokens: 10, output_tokens: 1 } };
    return [
      { ...message, content: [{ type: 'text', text: pieces.join('') }], stop_reason: 'end_turn' },
      [
        event({ type: 'message_start', message }),
        event({ type: 'content_block_start', index: 0, content_block: { type: 'text', text: '' } }),
        ...pieces.map((text) => event({ type: 'content_block_delta', index: 0, delta: { type: 'text_delta', text } })),
        event({ type: 'content_block_stop', index: 0 }),
        event({ type: 'message_delta', delta: { stop_reason: 'end_turn' }, usage: { output_tokens: 2 } }),
        event({ type: 'message_stop' }),
      ],
    ];
  },
  'enerateContent': ({ pieces, model }) => {
    const body = (text, finishReason) => ({
      candidates: [{ index: 0, content: { role: 'model', parts: [{ text }] }, ...(finishReason && { finishReason }) }],
      usageMetadata: { promptTokenCount: 10, candidatesTokenCount: 2, totalTokenCount: 12 }, modelVersion: model,
    });
    return [body(pieces.join(''), 'STOP'), pieces.map((text, i) => event(body(text, i === pieces.length - 1 && 'STOP')))];
  },
};

const server = http.createServer(async (req, res) => {
  const json = (status, body) => res.writeHead(status, { 'content-type': 'application/json' }).end(JSON.stringify(body));
  const path = req.url.split('?')[0];
  if (path === '/last') return json(200, last);

  let text = '';
  for await (const part of req) text += part;
  const provider = Object.keys(PROVIDERS).find((end) => path.endsWith(end));
  console.log(`${req.method} ${path}`);
  if (req.method !== 'POST' || !provider) return json(404, { error: { message: `No answer for ${req.method} ${path}` } });

  try {
    last = JSON.parse(text);
  } catch {
    return json(400, { error: { message: 'The question is not JSON' } });
  }
  const messages = last.messages ?? last.contents ?? [];
  const question = JSON.stringify(messages.at(-1) ?? '');
  if (question.includes('slow')) await new Promise((resolve) => setTimeout(resolve, 3000));
  if (res.destroyed) return;

  const [whole, pieces] = PROVIDERS[provider]({
    model: last.model ?? 'stand-in',
    pieces: last.response_format ? ['{"city":"Rome",', '"degrees":21}'] : ['one ', 'two'],
    tool: messages.at(-1)?.role === 'user' && question.includes('weather') && { name: 'weather', args: { city: 'Rome' } },
  });
  if (!last.stream && !path.includes(':stream')) return json(200, whole);
  res.writeHead(200, { 'content-type': 'text/event-stream' });
  for (const piece of pieces) res.write(piece);
  res.end();
});

server.listen(port, '127.0.0.1', () => console.log(`Stand-in model server on http://127.0.0.1:${server.address().port}`));
