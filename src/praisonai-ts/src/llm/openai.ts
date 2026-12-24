/**
 * `praisonai/llm/openai`: the OpenAI service and the cached client.
 *
 * The SDK itself imports `./openai-service`. Bundlers add the whole `openai`
 * package (223 kB) for the `import('openai')` in `./openai-client`, even when
 * nothing calls it, so that file must stay out of the agent's own imports.
 */
export * from './openai-service';
export { getOpenAIClient, resetOpenAIClient } from './openai-client';
