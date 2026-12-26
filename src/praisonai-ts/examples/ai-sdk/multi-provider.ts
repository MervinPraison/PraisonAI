/**
 * AI SDK Multi-Provider Example
 * 
 * Demonstrates using multiple AI providers with the same interface.
 * 
 * Usage:
 *   npm install ai @ai-sdk/openai @ai-sdk/anthropic @ai-sdk/google
 *   (Node 18 and 20: ai@6 @ai-sdk/openai@3 @ai-sdk/anthropic@3 @ai-sdk/google@3)
 *   npx tsx examples/ai-sdk/multi-provider.ts
 * 
 * Required environment variables (set at least one):
 *   OPENAI_API_KEY - Your OpenAI API key
 *   ANTHROPIC_API_KEY - Your Anthropic API key
 *   GOOGLE_API_KEY - Your Google API key
 */

import { createAISDKBackend, validateProviderApiKey } from 'praisonai/llm/providers/ai-sdk';

const PROVIDERS = [
  { id: 'openai', model: 'gpt-6-luna' },
  { id: 'anthropic', model: 'claude-haiku-5-5' },
  { id: 'google', model: 'gemini-3.5-flash-lite' },
];

async function main() {
  console.log('AI SDK Multi-Provider Example\n');
  console.log('Testing multiple providers with the same prompt...\n');

  const prompt = 'What is 2 + 2? Answer with just the number.';
  console.log(`Prompt: "${prompt}"\n`);
  console.log('---\n');

  for (const provider of PROVIDERS) {
    // Check if API key is available
    if (!validateProviderApiKey(provider.id)) {
      console.log(`${provider.id}: Skipped (no API key)`);
      continue;
    }

    try {
      const modelString = `${provider.id}/${provider.model}`;
      console.log(`${provider.id} (${provider.model}):`);

      const backend = createAISDKBackend(modelString, {
        timeout: 30000,
        maxRetries: 1,
      });

      const startTime = Date.now();
      const result = await backend.generateText({
        messages: [
          { role: 'user', content: prompt }
        ],
        maxTokens: 1000,
      });
      const duration = Date.now() - startTime;

      console.log(`  Response: ${result.text.trim()}`);
      console.log(`  Duration: ${duration}ms`);
      console.log(`  Tokens: ${result.usage?.totalTokens || 'N/A'}`);
      console.log();
    } catch (error) {
      console.log(`  Error: ${error instanceof Error ? error.message : 'Unknown error'}`);
      console.log();
    }
  }
}

main().catch(console.error);
