/** What AgentOS answers at `config.openapiUrl` and `config.docsUrl`. Loaded on the first such request. */

const text = { type: 'string' };
const object = (properties: Record<string, unknown>, required: string[] = []) => ({ type: 'object', properties, required });
const chat = object({ message: text, agent_name: text, session_id: text }, ['message']);
const run = object({ message: text, session_id: text }, ['message']);
const nameIn = (name: string, where: 'path' | 'query') => ({ name, in: where, required: where === 'path', schema: text });

/** `route` as a link on the page at `path`: right also when the app is mounted under a path or behind a proxy. */
export const linkFrom = (path: string, route: string): string =>
    ('../'.repeat(path.split('/').length - 2) || './') + route.slice(1);

/** The endpoints as an OpenAPI 3.1 document. `root` is the way from it to `/`. */
export function describeApi(title: string, apiPrefix: string, needsKey: boolean, root: string): object {
    const operation = (summary: string, body?: object, parameters: object[] = [], type = 'application/json') => ({
        summary,
        ...(parameters.length > 0 && { parameters }),
        ...(body && { requestBody: { required: true, content: { 'application/json': { schema: body } } } }),
        responses: {
            200: { description: 'OK', content: { [type]: { schema: type === 'application/json' ? { type: 'object' } : text } } },
            default: { description: 'Error', content: { 'application/json': { schema: object({ error: text }, ['error']) } } },
        },
    });
    return {
        openapi: '3.1.0',
        info: { title, version: '1.0.0' },
        servers: [{ url: root }],
        paths: {
            '/': { get: operation('Names of the agents, teams and flows') },
            '/health': { get: { ...operation('Whether the server is up'), security: [] } },
            [`${apiPrefix}/agents`]: { get: operation('List the agents') },
            [`${apiPrefix}/chat`]: { post: operation('Send a message to an agent', chat) },
            [`${apiPrefix}/chat/stream`]: {
                post: operation('The same, answered as server-sent events', chat, [], 'text/event-stream'),
            },
            [`${apiPrefix}/sessions/{session_id}`]: {
                get: operation('Messages of a conversation', undefined, [
                    nameIn('session_id', 'path'),
                    nameIn('agent_name', 'query'),
                    { ...nameIn('limit', 'query'), schema: { type: 'integer', minimum: 1, maximum: 500, default: 100 } },
                ]),
            },
            [`${apiPrefix}/teams`]: { get: operation('List the teams') },
            [`${apiPrefix}/teams/{name}/run`]: { post: operation('Run a team', run, [nameIn('name', 'path')]) },
            [`${apiPrefix}/flows`]: { get: operation('List the flows') },
            [`${apiPrefix}/flows/{name}/run`]: { post: operation('Run a flow', run, [nameIn('name', 'path')]) },
        },
        ...(needsKey && {
            components: { securitySchemes: { bearer: { type: 'http', scheme: 'bearer' } } },
            security: [{ bearer: [] }],
        }),
    };
}

const SWAGGER = 'https://cdn.jsdelivr.net/npm/swagger-ui-dist@5.36.0';

/** A page that shows that document. The hashes stop a changed file from running. */
export function docsPage(title: string, openapiUrl: string): string {
    const escaped = title.replace(/[&<>"]/g, (c) => `&#${c.charCodeAt(0)};`);
    const url = JSON.stringify(openapiUrl).replace(/</g, '\\u003c');
    return `<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>${escaped}</title>
<link rel="stylesheet" crossorigin="anonymous" href="${SWAGGER}/swagger-ui.css" integrity="sha384-z/AtSaOHGn5MJ5auAHXUypohywlIWLBZo1jeGmhdpVIbCnFhxAH92cwdV41oyINc">
</head><body><div id="ui"></div>
<script crossorigin="anonymous" src="${SWAGGER}/swagger-ui-bundle.js" integrity="sha384-fUpRgC19yPykTqzdrUbdAg8NTiu16NEKf9U12J+IJWCg8/1mEI8f2+PEIz60Wyd+"></script>
<script>SwaggerUIBundle({ url: ${url}, dom_id: '#ui' });</script>
</body></html>`;
}
