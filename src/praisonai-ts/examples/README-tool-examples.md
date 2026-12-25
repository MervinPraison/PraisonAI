# PraisonAI Tool Registration Examples

Four ways to give an agent tools. Use the first one for new code: the model gets a real
description, the arguments are checked, and TypeScript knows their types.

## Method 1: `createTool`

```typescript
import { Agent, createTool } from 'praisonai';
import { z } from 'zod';

const getWeather = createTool({
  name: 'get_weather',
  description: 'Get the current weather for a location',
  parameters: z.object({ location: z.string().describe('City and country') }),
  execute: async ({ location }) => `Sunny in ${location}, 22°C`
});

const agent = new Agent({
  instructions: 'You provide the current weather for requested locations.',
  tools: [getWeather]
});

await agent.start("What's the weather in Paris, France?");
```

## Method 2: Plain functions in `tools`

The function gets its arguments one by one, as you wrote them. The model sees only the names
of the function and its parameters, so choose clear ones.

```typescript
import { Agent } from 'praisonai';

async function getWeather(location: string) {
  return `Sunny in ${location}, 22°C`;
}

const agent = new Agent({
  instructions: 'You provide the current weather for requested locations.',
  tools: [getWeather]
});

await agent.start("What's the weather in Paris, France?");
```

## Method 3: The `toolFunctions` object

The key is the name of the tool. Take the arguments out of **one object**, as here, or give the
function a parameter for each: `(location: string) => ...` gets them one by one, as in Method 2.

```typescript
import { Agent } from 'praisonai';

const agent = new Agent({
  instructions: 'You provide the current weather for requested locations.',
  toolFunctions: {
    get_weather: async ({ location }: { location: string }) => `Sunny in ${location}, 22°C`
  }
});

await agent.start("What's the weather in Paris, France?");
```

Do not write `(args) => args.location`: the model would be offered one argument named `args`.
And `(query) => find(query)` gives `find` the value, not `{ query }`.

## Method 4: Your own tool definitions

Put definitions in the format of OpenAI in `tools`, and the functions that do the work in
`toolFunctions` under the same names. Here a function always gets **one object** with all arguments.

```typescript
import { Agent } from 'praisonai';

const agent = new Agent({
  instructions: 'You provide the current weather for requested locations.',
  tools: [{
    type: 'function',
    function: {
      name: 'get_weather',
      description: 'Get the current weather for a location',
      parameters: {
        type: 'object',
        properties: { location: { type: 'string', description: 'City and country' } },
        required: ['location']
      }
    }
  }],
  toolFunctions: {
    get_weather: async ({ location }: { location: string }) => `Sunny in ${location}, 22°C`
  }
});

await agent.start("What's the weather in Paris, France?");
```

The methods can be combined in one agent.

## MCP SSE Tool Integration

PraisonAI can use remote tools exposed via the Model Context Protocol over Server-Sent Events.

1. Start the Python SSE server in another terminal:
```bash
python ../../praisonai-agents/tests/mcp-sse-direct-server.py --host 127.0.0.1 --port 8080
```

2. Run the TypeScript example which connects to this server:
```bash
npx ts-node examples/tools/mcp-sse.ts
```
