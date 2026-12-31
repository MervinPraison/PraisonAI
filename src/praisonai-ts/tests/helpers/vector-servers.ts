/**
 * Small Qdrant, Pinecone, Weaviate and Chroma servers on 127.0.0.1, for the vector
 * store clients. They keep documents in memory, speak the vendors' documented REST
 * APIs and refuse what the real ones refuse, so a request that would fail there
 * fails here too.
 */
import http from 'node:http';
import type { AddressInfo } from 'node:net';

export interface SeenRequest { method: string; path: string; query: URLSearchParams; headers: http.IncomingHttpHeaders; body: any }
export interface VectorServer { url: string; requests: SeenRequest[]; close(): Promise<void> }

class Refusal extends Error {
  constructor(readonly status: number, message: string) { super(message); }
}
const refuse = (status: number, message: string): never => { throw new Refusal(status, message); };

type Row = { id: any; vector: number[]; data: Record<string, any> };

async function serve(answer: (request: SeenRequest) => unknown): Promise<VectorServer> {
  const requests: SeenRequest[] = [];
  const server = http.createServer(async (req, res) => {
    let text = '';
    for await (const chunk of req) text += chunk;
    const url = new URL(req.url!, 'http://x');
    const seen = { method: req.method!, path: decodeURIComponent(url.pathname), query: url.searchParams, headers: req.headers, body: text ? JSON.parse(text) : undefined };
    requests.push(seen);
    let status = 200;
    let reply: unknown;
    try {
      if (text && !String(req.headers['content-type']).includes('application/json')) refuse(415, 'expected application/json');
      reply = answer(seen);
    } catch (error) {
      if (!(error instanceof Refusal)) throw error;
      status = error.status;
      reply = { error: error.message };
    }
    res.writeHead(status, { 'content-type': 'application/json' });
    res.end(reply === undefined ? '' : JSON.stringify(reply));
  });
  await new Promise<void>((done) => server.listen(0, '127.0.0.1', done));
  return {
    url: `http://127.0.0.1:${(server.address() as AddressInfo).port}`,
    requests,
    close: () => new Promise((done) => { server.close(() => done()); server.closeAllConnections(); }),
  };
}

const cosine = (a: number[], b: number[]): number => {
  const dot = (x: number[], y: number[]) => x.reduce((sum, n, i) => sum + n * y[i], 0);
  return dot(a, b) / (Math.sqrt(dot(a, a) * dot(b, b)) || 1);
};

function nearest(rows: Row[], vector: number[], limit: number): Array<Row & { score: number }> {
  return rows.map((row) => ({ ...row, score: cosine(row.vector, vector) })).sort((a, b) => b.score - a.score).slice(0, limit);
}

const UUID = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/;

// ---------------------------------------------------------------------- Qdrant

/** `strict`: like Qdrant Cloud, filter only on a field that has a payload index. */
export function startQdrant({ strict = false, apiKey }: { strict?: boolean; apiKey?: string } = {}): Promise<VectorServer> {
  const collections = new Map<string, { config: any; rows: Map<any, Row>; indexed: Set<string> }>();
  const ok = (result: unknown) => ({ result, status: 'ok', time: 0 });

  return serve(({ method, path, headers, body }) => {
    if (apiKey && headers['api-key'] !== apiKey) refuse(401, 'Must provide an API key');
    if (path === '/collections') return ok({ collections: [...collections.keys()].map((name) => ({ name })) });
    const [, , name, ...rest] = path.split('/');
    const action = `${method} ${rest.join('/')}`;
    if (action === 'PUT ') {
      if (collections.has(name)) refuse(409, `Collection \`${name}\` already exists!`);
      if (!['Cosine', 'Euclid', 'Dot', 'Manhattan'].includes(body.vectors.distance)) refuse(400, 'unknown distance');
      collections.set(name, { config: body.vectors, rows: new Map(), indexed: new Set() });
      return ok(true);
    }
    const found = collections.get(name) ?? refuse(404, `Not found: Collection \`${name}\` doesn't exist!`);
    const { rows, indexed, config } = found;
    const known = (id: unknown) => {
      if (!(typeof id === 'number' ? Number.isInteger(id) && id >= 0 : typeof id === 'string' && UUID.test(id))) {
        refuse(400, `Format error in JSON body: value ${id} is not a valid point ID, valid values are either an unsigned integer or a UUID`);
      }
      return id;
    };
    const selected = (filter: any) => {
      const must: any[] = filter?.must ?? [];
      for (const { key } of must) {
        if (strict && !indexed.has(key)) refuse(400, `Bad request: Index required but not found for "${key}" of one of the following types: [keyword]`);
      }
      return [...rows.values()].filter((row) => must.every(({ key, match }) => {
        const values = [row.data[key]].flat();
        return match.any ? match.any.some((value: any) => values.includes(value)) : values.includes(match.value);
      }));
    };
    const point = (row: Row) => ({ id: row.id, payload: body.with_payload ? row.data : undefined });

    switch (action) {
      case 'GET ': return ok({ points_count: rows.size, config: { params: { vectors: config } } });
      case 'DELETE ': return ok(collections.delete(name));
      case 'PUT index': indexed.add(body.field_name); return ok({ status: 'completed' });
      case 'PUT points':
        for (const { id, vector, payload } of body.points) {
          if (vector.length !== config.size) refuse(400, `Wrong input: Vector dimension error: expected dim: ${config.size}, got ${vector.length}`);
          rows.set(known(id), { id, vector, data: payload });
        }
        return ok({ status: 'completed' });
      case 'POST points': return ok(body.ids.map(known).filter((id: any) => rows.has(id)).map((id: any) => point(rows.get(id)!)));
      case 'POST points/query':
        return ok({ points: nearest(selected(body.filter), body.query, body.limit).map((row) => ({ ...point(row), version: 0, score: row.score })) });
      case 'POST points/scroll': {
        if (!(body.limit >= 1)) refuse(422, 'limit: value 0 invalid, must be 1 or larger');
        const all = selected(body.filter).sort((a, b) => (String(a.id) < String(b.id) ? -1 : 1));
        const start = body.offset === undefined ? 0 : all.findIndex((row) => row.id === body.offset);
        return ok({ points: all.slice(start, start + body.limit).map(point), next_page_offset: all[start + body.limit]?.id ?? null });
      }
      case 'POST points/delete': {
        const ids = body.points ? body.points.map(known) : selected(body.filter).map((row) => row.id);
        ids.forEach((id: any) => rows.delete(id));
        return ok({ status: 'completed' });
      }
      case 'POST points/payload':
        for (const id of body.points.map(known)) Object.assign(rows.get(id)?.data ?? {}, body.payload);
        return ok({ status: 'completed' });
      default: return refuse(404, '');
    }
  });
}

// -------------------------------------------------------------------- Pinecone

export function startPinecone({ apiKey = 'test-key' } = {}): Promise<VectorServer> {
  const indexes = new Map<string, { info: any; asked: number; spaces: Map<string, Map<string, Row>> }>();

  const starting = serve(({ method, path, query, headers, body }) => {
    if (headers['api-key'] !== apiKey) refuse(401, 'Invalid API Key');
    if (!headers['x-pinecone-api-version']) refuse(400, 'this test server wants the API version to be named');

    if (path === '/indexes' && method === 'GET') return { indexes: [...indexes.values()].map((i) => i.info) };
    if (path === '/indexes') {
      if (!/^[a-z0-9]([a-z0-9-]{0,43}[a-z0-9])?$/.test(body.name)) refuse(400, 'Name must consist of lower case alphanumeric characters or \'-\'');
      if (!['cosine', 'euclidean', 'dotproduct'].includes(body.metric)) refuse(422, 'unknown metric');
      if (indexes.has(body.name)) refuse(409, 'Resource  already exists');
      indexes.set(body.name, { info: { ...body, host: `${base}/${body.name}`, status: { ready: false, state: 'Initializing' } }, asked: 0, spaces: new Map() });
      return indexes.get(body.name)!.info;
    }
    const [, first, second] = path.split('/');
    if (first === 'indexes') {
      const index = indexes.get(second) ?? refuse(404, `Resource ${second} not found`);
      if (method === 'DELETE') { indexes.delete(second); return undefined; }
      if (index.asked++ > 0) index.info.status = { ready: true, state: 'Ready' };
      return index.info;
    }

    const { spaces, info } = indexes.get(first) ?? refuse(404, 'no such index');
    const space = body?.namespace ?? query.get('namespace') ?? '';
    if (!spaces.has(space)) spaces.set(space, new Map());
    const rows = spaces.get(space)!;
    const checked = (metadata: Record<string, any> = {}) => {
      for (const [key, value] of Object.entries(metadata)) {
        const fine = ['string', 'number', 'boolean'].includes(typeof value) || (Array.isArray(value) && value.every((v) => typeof v === 'string'));
        if (!fine) refuse(400, `Metadata value must be a string, number, boolean or list of strings, got '${JSON.stringify(value)}' for field '${key}'`);
      }
      return metadata;
    };
    const selected = (filter: Record<string, any> = {}) =>
      [...rows.values()].filter((row) => Object.entries(filter).every(([key, value]) => [row.data[key]].flat().includes(value)));
    const record = (row: Row) => ({ id: row.id, values: row.vector, metadata: row.data });
    const page = <T>(all: T[], limit: number, token?: string | null) => {
      if (!(limit >= 1 && limit <= 100)) refuse(400, 'limit must be between 1 and 100');
      const start = Number(token ?? 0);
      return { items: all.slice(start, start + limit), pagination: start + limit < all.length ? { next: String(start + limit) } : undefined };
    };

    switch (`${method} ${path.slice(first.length + 1)}`) {
      case 'POST /describe_index_stats':
        return {
          totalVectorCount: [...spaces.values()].reduce((sum, s) => sum + s.size, 0),
          namespaces: Object.fromEntries([...spaces].map(([key, s]) => [key, { vectorCount: s.size }])),
        };
      case 'POST /vectors/upsert':
        if (body.vectors.length > 1000) refuse(400, 'too many vectors');
        for (const { id, values, metadata } of body.vectors) {
          if (values.length !== info.dimension) refuse(400, `Vector dimension ${values.length} does not match the dimension of the index ${info.dimension}`);
          rows.set(id, { id, vector: values, data: checked(metadata) });
        }
        return { upsertedCount: body.vectors.length };
      case 'POST /query':
        return {
          matches: nearest(selected(body.filter), body.vector, body.topK).map((row) => ({
            id: row.id, score: row.score, values: body.includeValues ? row.vector : [], metadata: body.includeMetadata ? row.data : undefined,
          })),
        };
      case 'POST /vectors/fetch_by_metadata': {
        const { items, pagination } = page(selected(body.filter), body.limit, body.paginationToken);
        return { vectors: Object.fromEntries(items.map((row) => [row.id, record(row)])), pagination };
      }
      case 'GET /vectors/list': {
        const { items, pagination } = page([...rows.values()], Number(query.get('limit')), query.get('paginationToken'));
        return { vectors: items.map((row) => ({ id: row.id })), pagination };
      }
      case 'GET /vectors/fetch':
        return { vectors: Object.fromEntries(query.getAll('ids').filter((id) => rows.has(id)).map((id) => [id, record(rows.get(id)!)])) };
      case 'POST /vectors/delete':
        if (body.ids?.length > 1000) refuse(400, 'too many ids');
        (body.ids ?? selected(body.filter).map((row) => row.id)).forEach((id: string) => rows.delete(id));
        return {};
      case 'POST /vectors/update':
        Object.assign(rows.get(body.id)?.data ?? {}, checked(body.setMetadata));
        return {};
      default: return refuse(404, '');
    }
  });
  let base = '';
  return starting.then((server) => { base = server.url; return server; });
}

// -------------------------------------------------------------------- Weaviate

export function startWeaviate({ apiKey }: { apiKey?: string } = {}): Promise<VectorServer> {
  const classes = new Map<string, { schema: any; rows: Map<string, Row> }>();
  const cls = (name: string) => classes.get(name) ?? refuse(404, `class ${name} not found`);
  const tagged = (rows: Iterable<Row>, tags: string[]) => [...rows].filter((row) => tags.every((tag) => row.data.tags.includes(tag)));

  const store = (object: any): string | undefined => {
    const { schema, rows } = cls(object.class);
    if (!UUID.test(object.id)) return `invalid UUID ${object.id}`;
    const other = [...rows.values()][0]?.vector.length;
    if (other && other !== object.vector.length) return `vector lengths don't match: ${other} vs ${object.vector.length}`;
    for (const [key, value] of Object.entries(object.properties)) {
      const property = schema.properties.find((p: any) => p.name === key);
      if (!property) return `no such prop with name '${key}' found in class '${object.class}'`;
      const text = property.dataType[0] === 'text' ? typeof value === 'string' : Array.isArray(value) && value.every((v) => typeof v === 'string');
      if (!text) return `invalid ${property.dataType[0]} property '${key}'`;
    }
    rows.set(object.id, { id: object.id, vector: object.vector, data: object.properties });
    return undefined;
  };

  /** The two GraphQL queries the client writes. */
  const graphql = (query: string): unknown => {
    const count = /^\{ Aggregate \{ (\w+) \{ meta \{ count \} \} \} \}$/.exec(query);
    if (count) return { data: { Aggregate: { [count[1]]: [{ meta: { count: cls(count[1]).rows.size } }] } } };
    const get = /^\{ Get \{ (\w+)\((.*)\) \{ _additional \{ ([\w ]+) \} content metadata docId \} \} \}$/s.exec(query);
    if (!get) return { errors: [{ message: 'Syntax Error GraphQL request' }] };
    const [, name, args] = get;
    if (!classes.has(name)) return { errors: [{ message: `Cannot query field "${name}" on type "GetObjectsObj".` }], data: null };
    const where = /where: \{ path: \["tags"\], operator: ContainsAll, valueText: (\[.*\]) \}$/s.exec(args);
    const near = /^nearVector: \{ vector: (\[[^\]]*\]) \}/.exec(args);
    const limit = Number(/ ?limit: (\d+)/.exec(args)![1]);
    const offset = Number(/ offset: (\d+)/.exec(args)?.[1] ?? 0);
    const rows = tagged(cls(name).rows.values(), where ? JSON.parse(where[1]) : []);
    const found = near ? nearest(rows, JSON.parse(near[1]), limit) : rows.slice(offset, offset + limit).map((row) => ({ ...row, score: 0 }));
    return {
      data: { Get: { [name]: found.map((row) => ({
        content: row.data.content, metadata: row.data.metadata, docId: row.data.docId,
        _additional: { id: row.id, distance: 1 - row.score, vector: row.vector },
      })) } },
    };
  };

  return serve(({ method, path, headers, body }) => {
    if (apiKey && headers.authorization !== `Bearer ${apiKey}`) refuse(401, 'anonymous access not enabled');
    const [, , kind, name, id] = path.split('/');
    switch (`${method} ${kind}`) {
      case 'GET schema': return name ? cls(name).schema : { classes: [...classes.values()].map((c) => c.schema) };
      case 'POST schema':
        if (!/^[A-Z][_0-9A-Za-z]*$/.test(body.class)) refuse(422, `'${body.class}' is not a valid class name`);
        if (classes.has(body.class)) refuse(422, `class name ${body.class} already exists`);
        for (const property of body.properties) {
          if (/^object/.test(property.dataType[0]) && !property.nestedProperties?.length) {
            refuse(422, `property '${property.name}': At least one nested property is required for data type object/object[]`);
          }
        }
        classes.set(body.class, { schema: body, rows: new Map() });
        return body;
      case 'DELETE schema': classes.delete(name); return undefined;
      case 'POST graphql': return graphql(body.query);
      case 'POST batch':
        return body.objects.map((object: any) => {
          const error = store(object);
          return { ...object, result: error ? { status: 'FAILED', errors: { error: [{ message: error }] } } : { status: 'SUCCESS' } };
        });
      case 'DELETE batch': {
        const { where, class: from } = body.match;
        const { rows } = cls(from);
        const hits = tagged(rows.values(), where.valueTextArray);
        const limit = 2; // the real one is 10000; small here, so that a client has to ask again
        hits.slice(0, limit).forEach((row) => rows.delete(row.id));
        return { match: body.match, results: { matches: hits.length, limit, successful: Math.min(hits.length, limit), failed: 0 } };
      }
      default: {
        if (kind !== 'objects') refuse(404, '');
        const { rows } = cls(name);
        const row = rows.get(id) ?? refuse(404, '');
        if (method === 'DELETE') { rows.delete(id); return undefined; }
        if (method === 'PATCH') { Object.assign(row.data, body.properties); return undefined; }
        return { class: name, id, properties: row.data, vector: row.vector };
      }
    }
  });
}

// ---------------------------------------------------------------------- Chroma

/** The v2 API of a Chroma server; v1 answers 410, as in Chroma 1.x. */
export function startChroma(): Promise<VectorServer> {
  const collections = new Map<string, { info: any; rows: Map<string, Row> }>();
  const PREFIX = '/api/v2/tenants/default_tenant/databases/default_database/collections';

  return serve(({ method, path, query, body }) => {
    if (path.startsWith('/api/v1/')) refuse(410, 'The v1 API is deprecated. Please use /v2 apis');
    if (!path.startsWith(PREFIX)) refuse(404, '');
    const [, name, action] = path.slice(PREFIX.length).split('/');
    if (!name) {
      if (method === 'GET') {
        const start = Number(query.get('offset') ?? 0);
        return [...collections.values()].map((c) => c.info).slice(start, start + Number(query.get('limit') ?? 100));
      }
      if (!collections.has(body.name)) {
        collections.set(body.name, { info: { id: crypto.randomUUID(), name: body.name, metadata: body.metadata, configuration_json: body.configuration, dimension: null }, rows: new Map() });
      }
      return collections.get(body.name)!.info;
    }
    if (!action) {
      const found = collections.get(name) ?? refuse(404, `Collection [${name}] does not exist`);
      if (method === 'DELETE') { collections.delete(name); return {}; }
      return found.info;
    }
    const { info, rows } = [...collections.values()].find((c) => c.info.id === name) ?? refuse(404, `Collection ${name} does not exist`);
    const checked = (metadata: Record<string, any> | null) => {
      if (metadata && Object.values(metadata).some((v) => !['string', 'number', 'boolean'].includes(typeof v))) refuse(422, 'Invalid metadata');
      return metadata ?? {};
    };
    const selected = () => {
      if (body.where && Object.keys(body.where).length !== 1) refuse(400, 'Expected where to have exactly one operator');
      const conditions: Array<Record<string, any>> = body.where?.$and ?? (body.where ? [body.where] : []);
      return [...rows.values()].filter((row) =>
        (!body.ids || body.ids.includes(row.id)) && conditions.every((c) => Object.entries(c).every(([key, value]) => row.data.metadata[key] === value)));
    };
    switch (action) {
      case 'count': return rows.size;
      case 'upsert':
        body.ids.forEach((id: string, i: number) => {
          info.dimension ??= body.embeddings[i].length;
          if (info.dimension !== body.embeddings[i].length) refuse(400, `Collection expecting embedding with dimension of ${info.dimension}, got ${body.embeddings[i].length}`);
          rows.set(id, { id, vector: body.embeddings[i], data: { metadata: checked(body.metadatas[i]), document: body.documents[i] } });
        });
        return {};
      case 'update':
        body.ids.forEach((id: string, i: number) => Object.assign(rows.get(id)?.data.metadata ?? {}, checked(body.metadatas[i])));
        return {};
      case 'delete': selected().forEach((row) => rows.delete(row.id)); return {};
      case 'get': {
        const page = selected().slice(body.offset, body.offset + body.limit);
        return { ids: page.map((r) => r.id), documents: page.map((r) => r.data.document), metadatas: page.map((r) => r.data.metadata) };
      }
      case 'query': {
        const found = nearest(selected(), body.query_embeddings[0], body.n_results);
        return {
          ids: [found.map((r) => r.id)], documents: [found.map((r) => r.data.document)],
          distances: [found.map((r) => 1 - r.score)],
          metadatas: body.include.includes('metadatas') ? [found.map((r) => r.data.metadata)] : null,
          embeddings: body.include.includes('embeddings') ? [found.map((r) => r.vector)] : null,
        };
      }
      default: return refuse(404, '');
    }
  });
}
