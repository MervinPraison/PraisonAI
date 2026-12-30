/**
 * Basic Agent Example
 * Demonstrates simple agent usage with OpenAI
 */

import { Agent } from 'praisonai';

async function main() {
  const agent = new Agent({
    name: 'Assistant',
    instructions: 'You are a helpful assistant. Be concise and informative.'
  });

  const response = await agent.chat('What is TypeScript?');
  console.log('Response:', response);
}

main().catch(console.error);
