/**
 * A chat whose answer goes on while the page reloads
 *
 * The server for a page with `useChat({ resume: true })` of the AI SDK (ai 5 and later).
 *
 * Usage:
 *   npx ts-node examples/ai-sdk/resumable-chat.ts
 *
 * Required environment variables:
 *   OPENAI_API_KEY - Your OpenAI API key
 *
 * The page. It keeps the messages, so that a reload has the question to show:
 *
 *   const id = 'my-chat';
 *   const { messages, sendMessage, stop } = useChat({
 *     id,
 *     messages: JSON.parse(localStorage.getItem(id) ?? '[]'),
 *     resume: true,
 *   });
 *   useEffect(() => localStorage.setItem(id, JSON.stringify(messages)), [messages]);
 *   // `stop()` alone only leaves: the server cannot tell it from a reload.
 *   const onStop = () => { stop(); fetch(`/api/chat/${id}`, { method: 'DELETE' }); };
 */

import { createServer, type IncomingMessage, type ServerResponse } from 'node:http';
import { Readable } from 'node:stream';
import { pipeline } from 'node:stream/promises';
import { Agent, ResumableStreams } from '../../src';

const streams = new ResumableStreams();

/** `chatId` comes from the browser: ask your sessions and your database whether this visitor may use this chat. */
function mayUse(_req: IncomingMessage, _chatId: string): boolean {
  return true;
}

const textOf = (message: any): string => message.parts.filter((part: any) => part.type === 'text').map((part: any) => part.text).join('');

function answer(chatId: string, messages: any[]): Response {
  const turns = messages
    .filter(({ role }) => role === 'user' || role === 'assistant')
    .map((message) => ({ role: message.role, content: textOf(message) }))
    .filter(({ content }) => content);
  const question = turns.pop();
  // An Agent remembers its conversation, so each answer has its own.
  const agent = new Agent({ instructions: 'You are a helpful assistant.' });
  agent.setHistory(turns);
  return streams.start(chatId, (signal) => agent.streamEvents(question?.content ?? '', { signal }));
}

async function route(req: IncomingMessage): Promise<Response> {
  const [, api, chat, id, action] = (req.url ?? '').split('?')[0].split('/');
  if (api !== 'api' || chat !== 'chat') return new Response('Not found', { status: 404 });

  // POST /api/chat: a new question
  if (req.method === 'POST' && !id) {
    let body = '';
    for await (const piece of req.setEncoding('utf8')) body += piece;
    const { id: chatId, messages } = JSON.parse(body);
    return mayUse(req, chatId) ? answer(chatId, messages) : new Response(null, { status: 403 });
  }

  const chatId = decodeURIComponent(id ?? '');
  if (!chatId || !mayUse(req, chatId)) return new Response(null, { status: 403 });
  // GET /api/chat/:id/stream: `useChat` asks this after a reload
  if (req.method === 'GET' && action === 'stream') return streams.resume(chatId);
  // DELETE /api/chat/:id: the stop button
  if (req.method === 'DELETE') return Response.json({ stopped: streams.stop(chatId) });
  return new Response('Not found', { status: 404 });
}

async function send(response: Response, res: ServerResponse): Promise<void> {
  res.writeHead(response.status, Object.fromEntries(response.headers));
  if (!response.body) return void res.end();
  // A page that leaves ends this pipe, and only this: the answer goes on.
  await pipeline(Readable.fromWeb(response.body as any), res).catch(() => {});
}

export const server = createServer((req, res) => {
  route(req)
    .catch((error) => {
      console.error(error);
      return new Response('The request could not be answered', { status: 500 });
    })
    .then((response) => send(response, res));
});

if (require.main === module) {
  server.listen(3000, '127.0.0.1', () => console.log('Listening on http://127.0.0.1:3000/api/chat'));
}
