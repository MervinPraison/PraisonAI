/**
 * Multimodal Image Analysis Example
 * 
 * Demonstrates analyzing images with a vision-capable model.
 * 
 * Prerequisites:
 *   npm install praisonai
 *   export OPENAI_API_KEY=your-api-key
 * 
 * Run:
 *   npx ts-node image-analysis.ts
 */

import { Agent } from 'praisonai';

async function main() {
  console.log('=== Multimodal Image Analysis Example ===\n');

  // The default model can see pictures
  const agent = new Agent({
    name: 'VisionAgent',
    instructions: 'You analyze images and describe what you see in detail.',
  });

  // An address, or the path of a file
  const imageUrl = 'https://upload.wikimedia.org/wikipedia/commons/thumb/4/47/PNG_transparency_demonstration_1.png/300px-PNG_transparency_demonstration_1.png';
  
  console.log('Analyzing image...\n');
  console.log('Image URL:', imageUrl, '\n');
  
  const response = await agent.start('Describe what you see in detail.', { attachments: [imageUrl] });
  
  console.log('Analysis:', response);
}

main().catch(console.error);
