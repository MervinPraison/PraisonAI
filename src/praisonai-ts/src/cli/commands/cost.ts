/**
 * CLI command: cost
 * Token usage and cost tracking
 */

import { CostTracker, createCostTracker, MODEL_PRICING, formatCost, type SessionStats } from '../features/cost-tracker';
import { cliPath, readJson, updateJson } from '../runtime/local-store';
import { fail } from '../output/errors';
import { printPlainHelp } from '../output/help';
import { FALLBACK_DEFAULT_MODEL } from '../../llm/default-model';

const file = () => cliPath('cost.json');

function trackerFrom(saved: { stats?: SessionStats }): CostTracker {
  const tracker = createCostTracker();
  if (saved.stats) tracker.fromJSON(saved.stats);
  return tracker;
}

export async function execute(args: string[], options: Record<string, unknown>): Promise<void> {
  const subcommand = args[0] || 'help';
  const isJson = Boolean(options.output === 'json' || options.json);

  switch (subcommand) {
    case 'summary':
      await handleSummary(isJson);
      break;
    case 'add':
      await handleAdd(args.slice(1), options, isJson);
      break;
    case 'reset':
      await handleReset(isJson);
      break;
    case 'pricing':
      await handlePricing(args.slice(1), isJson);
      break;
    case 'help':
    default:
      showHelp(isJson);
  }
}

async function handleSummary(isJson: boolean): Promise<void> {
  const t = trackerFrom(readJson(file(), {}));
  const stats = t.getStats();
  const breakdown = t.getBreakdownByModel();

  if (isJson) {
    console.log(JSON.stringify({ success: true, stats, breakdown }, null, 2));
  } else {
    console.log(t.getSummary());
    
    if (Object.keys(breakdown).length > 0) {
      console.log('\nBreakdown by model:');
      for (const [model, data] of Object.entries(breakdown)) {
        console.log(`  ${model}: ${data.tokens} tokens, ${formatCost(data.cost)}, ${data.requests} requests`);
      }
    }
  }
}

async function handleAdd(args: string[], options: Record<string, unknown>, isJson: boolean): Promise<void> {
  const model = args[0] || FALLBACK_DEFAULT_MODEL;
  const inputTokens = parseInt(args[1] || '0');
  const outputTokens = parseInt(args[2] || '0');

  if (isNaN(inputTokens) || isNaN(outputTokens)) {
    fail('Invalid token counts', isJson);
  }

  const request = await updateJson<{ stats?: SessionStats }, ReturnType<CostTracker['addUsage']>>(file(), {}, (saved) => {
    const t = trackerFrom(saved);
    const added = t.addUsage(model, inputTokens, outputTokens);
    saved.stats = t.toJSON();
    return added;
  });

  if (isJson) {
    console.log(JSON.stringify({ success: true, request }, null, 2));
  } else {
    console.log(`✓ Added usage: ${model}`);
    console.log(`  Input: ${inputTokens} tokens`);
    console.log(`  Output: ${outputTokens} tokens`);
    console.log(`  Cost: ${formatCost(request.cost)}`);
  }
}

async function handleReset(isJson: boolean): Promise<void> {
  await updateJson<{ stats?: SessionStats }>(file(), {}, (saved) => { delete saved.stats; });

  if (isJson) {
    console.log(JSON.stringify({ success: true, message: 'Cost tracker reset' }));
  } else {
    console.log('✓ Cost tracker reset');
  }
}

async function handlePricing(args: string[], isJson: boolean): Promise<void> {
  const model = args[0];

  if (model) {
    const known = Object.prototype.hasOwnProperty.call(MODEL_PRICING, model);
    const pricing = known ? MODEL_PRICING[model] : MODEL_PRICING['default'];
    if (isJson) {
      console.log(JSON.stringify({ success: true, model, known, pricing }, null, 2));
    } else {
      console.log(known ? `Pricing for ${model}:` : `${model} is not in the price list. This price is used instead:`);
      console.log(`  Input: $${pricing.inputCostPer1k}/1K tokens`);
      console.log(`  Output: $${pricing.outputCostPer1k}/1K tokens`);
    }
  } else {
    if (isJson) {
      console.log(JSON.stringify({ success: true, pricing: MODEL_PRICING }, null, 2));
    } else {
      console.log('Model Pricing (per 1K tokens):\n');
      for (const [name, pricing] of Object.entries(MODEL_PRICING)) {
        if (name === 'default') continue;
        console.log(`  ${name.padEnd(30)} in: $${pricing.inputCostPer1k.toFixed(5)}  out: $${pricing.outputCostPer1k.toFixed(5)}`);
      }
    }
  }
}

function showHelp(isJson: boolean): void {
  const help = {
    command: 'cost',
    description: 'Token usage and cost tracking',
    subcommands: {
      summary: 'Show cost summary',
      add: 'Add token usage',
      reset: 'Reset cost tracker',
      pricing: 'Show model pricing'
    },
    flags: {
      '--json': 'Output in JSON format'
    },
    examples: [
      'praisonai-ts cost summary',
      'praisonai-ts cost add gpt-6-luna 1000 500',
      'praisonai-ts cost pricing',
      'praisonai-ts cost pricing gpt-6-luna',
      'praisonai-ts cost reset'
    ]
  };

  printPlainHelp(isJson, help, 'Cost - Token usage and cost tracking', [
    { label: 'Subcommands:', entries: help.subcommands },
    { label: 'Examples:', items: help.examples }
  ]);
}
