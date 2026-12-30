/**
 * Stream Text Example
 * 
 * Demonstrates streaming text generation with an Agent.
 * 
 * Run: npx ts-node stream-text.ts
 * Required: OPENAI_API_KEY
 */

import { Agent } from 'praisonai';

async function main() {
  const agent = new Agent({
    instructions: 'You are a helpful assistant that provides detailed answers.',
  });

  console.log('=== Stream Text Example ===\n');
  console.log('Streaming response:\n');

  // Stream the response
  for await (const text of agent.stream('Explain quantum computing in 3 paragraphs.')) {
    process.stdout.write(text);
  }
  console.log();
}

main().catch(console.error);
