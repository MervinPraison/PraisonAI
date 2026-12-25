/** What the model behind createPostgresTool() and createNLPostgres() is sent. */
import http from 'node:http';
import type { AddressInfo } from 'node:net';
import { createNLPostgres, createPostgresTool } from '../../../src/integrations/postgres';

const column = (table_name: string) => ({ table_name, column_name: 'id', data_type: 'integer', is_nullable: 'NO', column_default: null, description: null });

describe('questions to a database in words', () => {
  let server: http.Server;
  const requests: any[] = [];
  const { OPENAI_BASE_URL } = process.env;
  const warnings = jest.fn();
  beforeAll(async () => {
    // The Responses API, which the AI SDK uses for OpenAI.
    server = http.createServer(async (request, response) => {
      let body = '';
      for await (const chunk of request) body += chunk;
      requests.push(JSON.parse(body));
      response.setHeader('content-type', 'application/json');
      response.end(JSON.stringify({
        id: 'r', object: 'response', created_at: 1, status: 'completed', model: requests.at(-1).model,
        output: [{ type: 'message', id: 'm', role: 'assistant', status: 'completed', content: [{ type: 'output_text', text: 'SELECT id FROM users', annotations: [] }] }],
        usage: { input_tokens: 1, output_tokens: 1, total_tokens: 2 },
      }));
    });
    await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', resolve));
    process.env.OPENAI_BASE_URL = `http://127.0.0.1:${(server.address() as AddressInfo).port}/v1`;
    (globalThis as any).AI_SDK_LOG_WARNINGS = warnings;
    jest.doMock('pg', () => ({
      Pool: class {
        on() {}
        async query(sql: string) {
          return { rows: /information_schema/.test(sql) ? ['orders', 'praisonai_messages', 'praisonai_sessions', 'users'].map(column) : [] };
        }
        async connect() { return { query: async () => ({ rows: [{ id: 1 }], rowCount: 1, fields: [] }), release() {} }; }
        async end() {}
      },
    }), { virtual: true });
  });
  afterAll(async () => {
    jest.dontMock('pg');
    delete (globalThis as any).AI_SDK_LOG_WARNINGS;
    if (OPENAI_BASE_URL === undefined) delete process.env.OPENAI_BASE_URL; else process.env.OPENAI_BASE_URL = OPENAI_BASE_URL;
    await new Promise((resolve) => server.close(resolve));
  });

  it('do not tell the model of the tables in which db() keeps conversations', async () => {
    const tool = await createPostgresTool({ connectionUrl: 'postgres://h/d' });
    expect(tool.description).toMatch(/Available tables: orders, users$/);
    expect(JSON.parse(await tool.execute({ query: 'Who is there?' }))).toMatchObject({ sql: 'SELECT id FROM users', rowCount: 1 });
    const sent = JSON.stringify(requests.at(-1));
    expect(sent).toContain('Table: users');
    expect(sent).not.toContain('praisonai_');
  });

  it('unless the list of tables names them', async () => {
    const tool = await createPostgresTool({ connectionUrl: 'postgres://h/d', allowedTables: ['praisonai_messages'] });
    expect(tool.description).toMatch(/Available tables: praisonai_messages$/);
  });

  it('send nothing that the default model does not support', async () => {
    const db = await createNLPostgres({ connectionUrl: 'postgres://h/d' });
    await db.query('Who is there?');
    expect(requests.at(-1)).not.toHaveProperty('temperature');
    expect(warnings).not.toHaveBeenCalled();
  });
});
