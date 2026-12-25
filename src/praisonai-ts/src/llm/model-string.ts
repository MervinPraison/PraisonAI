/** Which provider a model name belongs to. A file of its own: an Agent reads names long before it loads a provider. */

/**
 * Parse model string into provider and model ID
 * Supports formats:
 * - "provider/model" (e.g., "openai/gpt-6-luna")
 * - "model" (defaults to OpenAI, e.g., "gpt-6-luna")
 */
export function parseModelString(model: string): { providerId: string; modelId: string } {
  if (model.includes('/')) {
    const [providerId, ...rest] = model.split('/');
    return { providerId: providerId.toLowerCase(), modelId: rest.join('/') };
  }
  
  // Default to OpenAI for common model prefixes
  if (model.startsWith('gpt-') || model.startsWith('o1') || model.startsWith('o3')) {
    return { providerId: 'openai', modelId: model };
  }
  if (model.startsWith('claude-')) {
    return { providerId: 'anthropic', modelId: model };
  }
  if (model.startsWith('gemini-')) {
    return { providerId: 'google', modelId: model };
  }
  
  // Default to OpenAI
  return { providerId: 'openai', modelId: model };
}
