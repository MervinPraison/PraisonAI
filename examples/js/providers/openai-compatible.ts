/**
 * OpenAI-Compatible Provider Example
 * 
 * Demonstrates using any OpenAI-compatible API endpoint.
 * Works with LM Studio, vLLM, LocalAI, and other compatible servers.
 * 
 * Optional env vars:
 * - LM_STUDIO_BASE_URL (default: http://localhost:1234/v1)
 * - OPENAI_COMPATIBLE_BASE_URL (runs the second agent too, e.g., http://localhost:8000/v1)
 * - OPENAI_COMPATIBLE_API_KEY (optional, use 'not-needed' for local)
 */

import { Agent } from 'praisonai';

async function main() {
  // LM Studio example (local)
  const lmStudioAgent = new Agent({
    name: 'LocalAssistant',
    instructions: 'You are a helpful local AI assistant.',
    llm: 'lm-studio/local-model' // at LM_STUDIO_BASE_URL, or on this machine
  });

  // Custom OpenAI-compatible endpoint
  const customAgent = new Agent({
    name: 'CustomAssistant',
    instructions: 'You are a helpful assistant.',
    llm: 'my-model',
    baseURL: process.env.OPENAI_COMPATIBLE_BASE_URL || 'http://localhost:8000/v1',
    apiKey: process.env.OPENAI_COMPATIBLE_API_KEY || 'not-needed'
  });

  console.log('Testing OpenAI-compatible endpoint...\n');

  try {
    const response = await lmStudioAgent.chat('Hello! What model are you?');
    console.log('Response:', response);
  } catch (error: any) {
    console.log('Note: LM Studio not running. Start it with a model loaded.');
    console.log('Error:', error.message);
  }

  if (process.env.OPENAI_COMPATIBLE_BASE_URL) {
    console.log('Response:', await customAgent.chat('Hello! What model are you?'));
  }
}

main().catch(console.error);
