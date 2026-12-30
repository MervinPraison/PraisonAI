/**
 * Generate Text Example
 * 
 * Demonstrates basic text generation with an Agent.
 * 
 * Run: npx ts-node generate-text.ts
 * Required: OPENAI_API_KEY
 */

import { Agent } from 'praisonai';

async function main() {
  // Simple text generation with Agent
  const agent = new Agent({
    instructions: 'You are a helpful assistant that provides concise answers.',
  });

  console.log('=== Generate Text Example ===\n');

  // Basic chat
  const response = await agent.chat('What is the capital of France?');
  console.log('Response:', response);

  // With context
  const response2 = await agent.chat('What is its population?');
  console.log('\nFollow-up:', response2);
}

main().catch(console.error);
