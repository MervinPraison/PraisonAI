/**
 * A small Chroma server on a real local socket. It answers as Chroma 1.5.9 does
 * (checked against it): v2 paths only, collections by name for reading and by
 * id for everything inside them, 410 for the old v1 API.
 */
import http from 'node:http';
import type { AddressInfo } from 'node:net';
import { randomUUID } from 'node:crypto';

interface Row { id: string; embedding: number[]; document: string; metadata: Record<string, any> | null }
interface Collection { id: string; name: string; metadata: Record<string, any>; rows: Map<string, Row> }

const matches = (where: any, metadata: any): boolean =>
  !where || (where.$and ? where.$and.every((part: any) => matches(part, metadata)) : Object.entries(where).every(([k, v]) => metadata?.[k] === v));

function distance(a: number[], b: number[]): number {
  const dot = (x: number[], y: number[]) => x.reduce((sum, value, i) => sum + value * y[i], 0);
  return 1 - dot(a, b) / Math.sqrt(dot(a, a) * dot(b, b));
}

export async function startChromaServer() {
  const collections = new Map<string, Collection>();
  const requests: Array<{ path: string; token?: string }> = [];
  const base = '/api/v2/tenants/default_tenant/databases/default_database/collections';

  function answer(method: string, path: string, body: any): [number, unknown] {
    if (path.startsWith('/api/v1')) return [410, { error: 'Unimplemented', message: 'The v1 API is deprecated. Please use /v2 apis' }];
    if (path === base && method === 'GET') return [200, [...collections.values()].map(({ id, name }) => ({ id, name }))];
    if (path === base && method === 'POST') {
      const known = collections.get(body.name);
      if (known && !body.get_or_create) return [409, { error: 'UniqueConstraintError' }];
      const made = known ?? { id: randomUUID(), name: body.name, metadata: body.metadata, rows: new Map() };
      collections.set(body.name, made);
      return [200, { id: made.id, name: made.name, metadata: made.metadata }];
    }
    const [key, action] = path.slice(base.length + 1).split('/').map(decodeURIComponent);
    if (!action) {
      const found = collections.get(key);
      if (!found) return [404, { error: 'NotFoundError', message: `Collection [${key}] does not exist` }];
      if (method === 'DELETE') collections.delete(key);
      return [200, method === 'DELETE' ? {} : { id: found.id, name: found.name, metadata: found.metadata, dimension: null, configuration_json: { hnsw: { space: found.metadata?.['hnsw:space'] } } }];
    }
    const found = [...collections.values()].find(({ id }) => id === key);
    if (!found) return [404, { error: 'NotFoundError', message: 'Collection does not exist' }];
    if (action === 'count') return method === 'GET' ? [200, found.rows.size] : [405, ''];
    if (method !== 'POST') return [405, ''];
    const rows = [...found.rows.values()].filter((row) => matches(body.where, row.metadata) && (!body.ids || body.ids.includes(row.id)));
    switch (action) {
      case 'upsert':
        body.ids.forEach((id: string, i: number) => found.rows.set(id, {
          id, embedding: body.embeddings[i], document: body.documents[i], metadata: Object.keys(body.metadatas[i] ?? {}).length ? body.metadatas[i] : null,
        }));
        return [200, {}];
      case 'update':
        rows.forEach((row) => { row.metadata = { ...row.metadata, ...body.metadatas[body.ids.indexOf(row.id)] }; });
        return [200, {}];
      case 'delete':
        rows.forEach(({ id }) => found.rows.delete(id));
        return [200, { deleted: rows.length }];
      case 'get':
        return [200, { ids: rows.map((r) => r.id), documents: rows.map((r) => r.document), metadatas: rows.map((r) => r.metadata) }];
      case 'query': {
        const best = rows.map((row) => ({ row, d: distance(body.query_embeddings[0], row.embedding) })).sort((a, b) => a.d - b.d).slice(0, body.n_results);
        return [200, { ids: [best.map(({ row }) => row.id)], documents: [best.map(({ row }) => row.document)], metadatas: [best.map(({ row }) => row.metadata)], distances: [best.map(({ d }) => d)], embeddings: null }];
      }
      default:
        return [405, ''];
    }
  }

  const server = http.createServer((req, res) => {
    let text = '';
    req.on('data', (part) => { text += part; });
    req.on('end', () => {
      requests.push({ path: `${req.method} ${req.url}`, token: req.headers['x-chroma-token'] as string | undefined });
      const [status, body] = answer(req.method!, req.url!.split('?')[0], text ? JSON.parse(text) : undefined);
      res.writeHead(status, { 'content-type': 'application/json' }).end(typeof body === 'string' ? body : JSON.stringify(body));
    });
  });
  await new Promise<void>((done) => server.listen(0, '127.0.0.1', done));
  return {
    port: (server.address() as AddressInfo).port,
    requests,
    collections,
    close: () => new Promise<void>((done) => { server.closeAllConnections?.(); server.close(() => done()); }),
  };
}
