/**
 * N8N Integration - Webhook triggers and workflow export for n8n
 */
import { redactError } from '../../observability/redact';
import { isLoopbackRequest, requireBindToken, tokenMatches } from '../../utils/bind-guard';
import { setHidden } from '../../utils/hidden';
import { jsonResponse, readAnyJsonBody, toNodeHandler } from '../../utils/web-server';
import { markServesOthers } from '../../utils/serves-others';

export interface N8NConfig {
  baseUrl?: string;
  apiKey?: string;
  webhookPath?: string;
}

export interface N8NWebhookPayload {
  event: string;
  data: Record<string, any>;
  timestamp: string;
  source: string;
}

export interface N8NWorkflowNode {
  id: string;
  name: string;
  type: string;
  position: [number, number];
  parameters: Record<string, any>;
  credentials?: Record<string, any>;
}

export interface N8NWorkflowConnection {
  node: string;
  type: string;
  index: number;
}

export interface N8NWorkflow {
  name: string;
  nodes: N8NWorkflowNode[];
  connections: Record<string, { main: N8NWorkflowConnection[][] }>;
  settings?: Record<string, any>;
}

/**
 * N8N Integration class
 */
export class N8NIntegration {
  private config: N8NConfig;

  constructor(config: N8NConfig = {}) {
    this.config = {
      ...config,
      baseUrl: config.baseUrl || process.env.N8N_BASE_URL || 'http://localhost:5678',
      apiKey: config.apiKey || process.env.N8N_API_KEY,
      webhookPath: config.webhookPath || '/webhook'
    };
    setHidden(this, { config: this.config });
  }

  /**
   * Trigger a webhook
   */
  async triggerWebhook(
    webhookId: string,
    payload: Record<string, any>
  ): Promise<{ success: boolean; response?: any; error?: string }> {
    const url = `${this.config.baseUrl}${this.config.webhookPath}/${webhookId}`;

    try {
      const response = await fetch(url, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          ...(this.config.apiKey ? { 'X-N8N-API-KEY': this.config.apiKey } : {})
        },
        body: JSON.stringify(payload)
      });

      if (!response.ok) {
        const error = await response.text();
        return { success: false, error: `HTTP ${response.status}: ${error}` };
      }

      const data = await response.json().catch(() => ({}));
      return { success: true, response: data };
    } catch (error: any) {
      return { success: false, error: error.message };
    }
  }

  /**
   * Create a webhook payload for agent events
   */
  createAgentEventPayload(
    event: string,
    agentId: string,
    data: Record<string, any>
  ): N8NWebhookPayload {
    return {
      event,
      data: {
        agentId,
        ...data
      },
      timestamp: new Date().toISOString(),
      source: 'praisonai'
    };
  }

  /**
   * Export PraisonAI workflow to n8n format
   */
  exportWorkflow(
    name: string,
    steps: Array<{
      name: string;
      type: 'agent' | 'tool' | 'condition';
      config?: Record<string, any>;
    }>
  ): N8NWorkflow {
    const nodes: N8NWorkflowNode[] = [];
    const connections: Record<string, { main: N8NWorkflowConnection[][] }> = {};

    // Add trigger node
    nodes.push({
      id: 'trigger',
      name: 'Webhook Trigger',
      type: 'n8n-nodes-base.webhook',
      position: [250, 300],
      parameters: {
        httpMethod: 'POST',
        path: name.toLowerCase().replace(/\s+/g, '-'),
        responseMode: 'onReceived'
      }
    });

    let prevNodeId = 'trigger';
    let yPosition = 300;

    for (let i = 0; i < steps.length; i++) {
      const step = steps[i];
      const nodeId = `node_${i}`;
      yPosition += 150;

      // Map step type to n8n node type
      const nodeType = this.mapStepTypeToN8N(step.type);
      
      nodes.push({
        id: nodeId,
        name: step.name,
        type: nodeType,
        position: [250, yPosition],
        parameters: this.mapStepParameters(step)
      });

      // Add connection from previous node
      if (!connections[prevNodeId]) {
        connections[prevNodeId] = { main: [[]] };
      }
      connections[prevNodeId].main[0].push({
        node: nodeId,
        type: 'main',
        index: 0
      });

      prevNodeId = nodeId;
    }

    // Add response node
    const responseNodeId = 'response';
    nodes.push({
      id: responseNodeId,
      name: 'Response',
      type: 'n8n-nodes-base.respondToWebhook',
      position: [250, yPosition + 150],
      parameters: {
        respondWith: 'json',
        responseBody: '={{ $json }}'
      }
    });

    connections[prevNodeId] = {
      main: [[{ node: responseNodeId, type: 'main', index: 0 }]]
    };

    return {
      name,
      nodes,
      connections,
      settings: {
        executionOrder: 'v1'
      }
    };
  }

  /**
   * Map PraisonAI step type to n8n node type
   */
  private mapStepTypeToN8N(type: string): string {
    const mapping: Record<string, string> = {
      agent: 'n8n-nodes-base.httpRequest',
      tool: 'n8n-nodes-base.function',
      condition: 'n8n-nodes-base.if'
    };
    return mapping[type] || 'n8n-nodes-base.noOp';
  }

  /**
   * Map step parameters to n8n format
   */
  private mapStepParameters(step: { type: string; config?: Record<string, any> }): Record<string, any> {
    switch (step.type) {
      case 'agent':
        return {
          method: 'POST',
          url: '={{ $env.PRAISONAI_API_URL }}/agent/execute',
          sendBody: true,
          bodyParameters: {
            parameters: [
              { name: 'input', value: '={{ $json.input }}' }
            ]
          },
          ...step.config
        };
      case 'tool':
        return {
          functionCode: `
// Tool execution
const input = $input.all();
// Add your tool logic here
return input;
          `.trim(),
          ...step.config
        };
      case 'condition':
        return {
          conditions: {
            boolean: [
              {
                value1: '={{ $json.success }}',
                value2: true
              }
            ]
          },
          ...step.config
        };
      default:
        return step.config || {};
    }
  }

  /**
   * Generate n8n workflow JSON string
   */
  exportWorkflowJSON(
    name: string,
    steps: Array<{ name: string; type: 'agent' | 'tool' | 'condition'; config?: Record<string, any> }>
  ): string {
    const workflow = this.exportWorkflow(name, steps);
    return JSON.stringify(workflow, null, 2);
  }

  /**
   * Import n8n workflow and convert to PraisonAI format
   */
  importWorkflow(n8nWorkflow: N8NWorkflow): Array<{
    name: string;
    type: string;
    config: Record<string, any>;
  }> {
    const steps: Array<{ name: string; type: string; config: Record<string, any> }> = [];

    // Skip trigger and response nodes
    const workflowNodes = n8nWorkflow.nodes.filter(
      n => !n.type.includes('webhook') && !n.type.includes('respondToWebhook')
    );

    for (const node of workflowNodes) {
      steps.push({
        name: node.name,
        type: this.mapN8NTypeToStep(node.type),
        config: node.parameters
      });
    }

    return steps;
  }

  /**
   * Map n8n node type to PraisonAI step type
   */
  private mapN8NTypeToStep(n8nType: string): string {
    if (n8nType.includes('httpRequest')) return 'agent';
    if (n8nType.includes('function') || n8nType.includes('code')) return 'tool';
    if (n8nType.includes('if') || n8nType.includes('switch')) return 'condition';
    return 'tool';
  }

  /**
   * Create a webhook listener (for local development). Binds 127.0.0.1 by
   * default; a non-loopback `host` requires `token`, which every request must
   * send as `Authorization: Bearer <token>` or `X-Auth-Token`. Without a token
   * it answers only requests that call it by a name of this machine, such as
   * `localhost`, and no web page of another site. A body may have 10 MB.
   * When `handler` throws, the caller gets a 500 and the log the reason: return
   * what the caller should read.
   */
  async createWebhookListener(
    port: number,
    handler: (payload: N8NWebhookPayload) => Promise<any>,
    options: { host?: string; token?: string } = {}
  ): Promise<{ close: () => void }> {
    const host = options.host ?? '127.0.0.1';
    const token = options.token;
    requireBindToken(host, token, {
      server: 'N8N webhook listener', hint: 'Pass { token }',
    });
    const http = await import('http');

    const answer = toNodeHandler(async (request) => {
      const payload: N8NWebhookPayload = await readAnyJsonBody(request);
      try {
        // A step of n8n takes an object, so a handler that returns nothing answers `{}`.
        const result = JSON.stringify(await handler(payload)) ?? '{}';
        return new Response(result, { headers: { 'Content-Type': 'application/json' } });
      } catch (error) {
        console.error('N8N webhook listener: the handler failed:', redactError(error));
        return jsonResponse({ error: 'Internal server error' }, 500);
      }
    });
    markServesOthers();
    const server = http.createServer((req, res) => {
      if (!token && !isLoopbackRequest(req)) {
        res.writeHead(403);
        res.end('Refused: without a token this listener answers only localhost. '
          + 'Pass { token } to createWebhookListener() and send it as Authorization: Bearer <token>.');
        return;
      }
      if (req.method !== 'POST') {
        res.writeHead(405);
        res.end('Method not allowed');
        return;
      }
      const bearer = req.headers.authorization?.replace(/^Bearer /, '');
      if (token && !tokenMatches(bearer, token) && !tokenMatches(req.headers['x-auth-token'], token)) {
        res.writeHead(401);
        res.end('Unauthorized');
        return;
      }
      void answer(req, res);
    });

    server.listen(port, host);
    console.log(`N8N webhook listener started on ${host}:${port}`);

    return {
      close: () => server.close()
    };
  }
}

/**
 * Create an n8n integration instance
 */
export function createN8NIntegration(config?: N8NConfig): N8NIntegration {
  return new N8NIntegration(config);
}

/**
 * Quick function to trigger an n8n webhook
 */
export async function triggerN8NWebhook(
  webhookId: string,
  payload: Record<string, any>,
  config?: N8NConfig
): Promise<{ success: boolean; response?: any; error?: string }> {
  const integration = createN8NIntegration(config);
  return integration.triggerWebhook(webhookId, payload);
}
