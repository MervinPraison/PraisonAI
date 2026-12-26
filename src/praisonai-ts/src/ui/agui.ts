/**
 * Serves an agent or a team over AG-UI, the protocol that CopilotKit and other
 * chat frontends speak.
 *
 * The frontend keeps the conversation and sends all of it with every run, so
 * nothing is kept here. `tools`, `context` and `state` of the frontend are not
 * passed to the agent, as in Python.
 *
 * Python parity: praisonaiagents/ui/agui/agui.py
 */
import { AgentEndpoint, type EndpointOptions } from './endpoint';
import { HttpError, jsonResponse, readJsonBody, sseEvent, streamResponse } from '../utils/web-server';

export type AGUIOptions = EndpointOptions;

/**
 * @example
 * ```typescript
 * import { Agent, AGUI } from 'praisonai';
 *
 * const agui = new AGUI({ agent: new Agent({ instructions: 'Help.' }), corsOrigins: ['http://localhost:3000'] });
 * await agui.serve({ port: 8000 });
 * // In the frontend: new HttpAgent({ url: 'http://localhost:8000/agui' }) from '@ag-ui/client'
 *
 * // Or in your own Express app:
 * app.use(agui.getRouter());
 * ```
 */
export class AGUI extends AgentEndpoint {
  private runs?: Promise<import('./agui-run').AGUIRuns>;
  private warned = false;

  constructor(options: AGUIOptions) {
    super('AGUI', options);
  }

  getName(): string {
    return this.name;
  }

  protected async route(request: Request, path: string): Promise<Response | undefined> {
    if ((request.method === 'GET' || request.method === 'HEAD') && path === '/status') return jsonResponse({ status: 'available' });
    if (path !== '/agui') return undefined;
    if (request.method === 'OPTIONS') return new Response(null, { status: 204 });
    if (request.method !== 'POST') return jsonResponse({ error: 'Use POST' }, 405, { Allow: 'POST' });
    const refused = this.unauthorized(request);
    if (refused) return refused;

    const input = await readJsonBody(request);
    this.runs ??= import('./agui-run').then(({ AGUIRuns }) => new AGUIRuns(this.requireAgent()));
    const runs = await this.runs;
    let turn: ReturnType<typeof runs.read>;
    try {
      turn = runs.read(input);
    } catch (error) {
      throw new HttpError(400, (error as Error).message);
    }
    if (!this.warned && (input.tools?.length || input.context?.length)) {
      this.warned = true;
      console.warn('AGUI: the frontend sends `tools` or `context`, which are not passed to the agent.');
    }
    return streamResponse((gone) => (async function* events() {
      for await (const event of runs.run(turn, gone)) yield sseEvent(event);
    })());
  }
}
