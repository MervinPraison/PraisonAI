/**
 * AI SDK Streaming Example
 * 
 * Demonstrates streaming text generation using the AI SDK backend.
 * 
 * Usage:
 *   npm install ai @ai-sdk/openai        (Node 18 and 20: ai@6 @ai-sdk/openai@3)
 *   npx tsx examples/ai-sdk/streaming.ts
 * 
 * Required environment variables:
 *   OPENAI_API_KEY - Your OpenAI API key
 */

import { createAISDKBackend } from 'praisonai/llm/providers/ai-sdk';

async function main() {
  console.log('AI SDK Streaming Example\n');

  // Create a backend for OpenAI
  const backend = createAISDKBackend('openai/gpt-6-luna', {
    timeout: 60000,
  });

  console.log(`Provider: ${backend.providerId}`);
  console.log(`Model: ${backend.modelId}\n`);
  console.log('Streaming response:\n');

  // Stream text
  const stream = await backend.streamText({
    messages: [
      { role: 'system', content: 'You are a helpful assistant.' },
      { role: 'user', content: 'Write a short poem about programming.' }
    ],
    maxTokens: 1000,
    onToken: (token) => {
      // This callback is called for each token
      process.stdout.write(token);
    },
  });

  // Consume the stream
  let totalTokens = 0;
  for await (const chunk of stream) {
    if (chunk.text) {
      // Text is already printed via onToken callback
    }
    if (chunk.usage) {
      totalTokens = chunk.usage.totalTokens || 0;
    }
  }

  console.log('\n\n---');
  console.log(`Total tokens: ${totalTokens}`);
}

main().catch(console.error);
