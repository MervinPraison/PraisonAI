/**
 * Tools command - List, manage, and test AI SDK tools
 * 
 * Subcommands:
 *   list     - List all available tools
 *   info     - Get detailed info about a tool
 *   doctor   - Check tool dependencies and env vars
 *   example  - Show usage example for a tool
 *   add      - Register a custom tool from npm/local
 *   test     - Test a tool (dry-run or live)
 */

import { getRegistry } from '../../tools/decorator';
import { getToolsRegistry } from '../../tools/registry/registry';
import { getAllBuiltinMetadata } from '../../tools/builtins';
import { missingEnv as missingEnvOf, type ToolMetadata, type ToolParameterSchema } from '../../tools/registry/types';
import { outputJson, formatSuccess, formatError } from '../output/json';
import * as pretty from '../output/pretty';
import { nodeRequire } from '../../utils/node-require';
import { isMissingPackage } from '../../utils/optional-import';
import { EXIT_CODES } from '../spec/cli-spec';
import { ERROR_CODES } from '../output/errors';
import { addTool, builtinTools, isPath, loadTools, registryId, savedTools, serviceOf, toolNotFound } from '../runtime/tools';

export interface ToolsOptions {
  verbose?: boolean;
  output?: 'json' | 'text' | 'pretty';
  json?: boolean;
  live?: boolean;
  tag?: string;
}

/** Several tools of one service share its metadata. What each does, the tool itself says. */
function describe(meta: ToolMetadata): string {
  return getToolsRegistry().create(meta.id).description;
}

/** The package to install, or null for a tool that works without one. */
const packageOf = (meta: ToolMetadata) => (meta.needsPackage === false ? null : meta.packageName);

export async function execute(args: string[], options: ToolsOptions): Promise<void> {
  const subcommand = args[0] || 'list';
  const outputFormat = options.json ? 'json' : (options.output || 'pretty');

  switch (subcommand) {
    case 'list':
      await listTools(options, outputFormat);
      break;
    case 'info':
      await toolInfo(args.slice(1), options, outputFormat);
      break;
    case 'doctor':
      await toolDoctor(options, outputFormat);
      break;
    case 'example':
      await toolExample(args.slice(1), options, outputFormat);
      break;
    case 'add':
      await toolAdd(args.slice(1), options, outputFormat);
      break;
    case 'test':
      await toolTest(args.slice(1), options, outputFormat);
      break;
    default:
      if (outputFormat === 'json') {
        outputJson(formatError(ERROR_CODES.INVALID_ARGS, `Unknown subcommand: ${subcommand}`));
      } else {
        await pretty.error(`Unknown subcommand: ${subcommand}`);
        await pretty.plain('Available subcommands: list, info, doctor, example, add, test');
      }
      process.exit(EXIT_CODES.INVALID_ARGUMENTS);
  }
}

async function listTools(options: ToolsOptions, outputFormat: string): Promise<void> {
  const builtinMetadata = await builtinTools();
  
  // Get registered tools from decorator registry (legacy)
  const decoratorRegistry = getRegistry();
  const registeredTools: Array<{ name: string; description?: string; source?: string }> = [
    ...decoratorRegistry.list(),
    ...savedTools()
  ];
  
  // Filter by tag if specified
  let filteredMetadata = builtinMetadata;
  if (options.tag) {
    filteredMetadata = builtinMetadata.filter(m => m.tags.includes(options.tag!));
  }

  if (outputFormat === 'json') {
    outputJson(formatSuccess({
      builtinTools: filteredMetadata.map(m => ({
        id: m.id,
        name: m.displayName,
        description: describe(m),
        tags: m.tags,
        packageName: packageOf(m),
        requiredEnv: m.requiredEnv,
        capabilities: m.capabilities,
      })),
      registeredTools: registeredTools.map((t) => ({
        name: t.name,
        description: t.description,
        ...(t.source ? { source: t.source } : {}),
      })),
      count: filteredMetadata.length + registeredTools.length
    }));
  } else {
    await pretty.heading('AI SDK Tools Registry');
    
    await pretty.plain('\nBuilt-in Tools:');
    for (const meta of filteredMetadata) {
      const tags = meta.tags.slice(0, 3).join(', ');
      await pretty.plain(`  • ${meta.id} (${meta.displayName})`);
      await pretty.dim(`    ${describe(meta)}`);
      await pretty.dim(`    Tags: ${tags} | Package: ${packageOf(meta) ?? 'none needed'}`);
    }
    
    if (registeredTools.length > 0) {
      await pretty.newline();
      await pretty.plain('Custom Registered Tools:');
      for (const tool of registeredTools) {
        await pretty.plain(`  • ${tool.name}`);
        if (tool.description) {
          await pretty.dim(`    ${tool.description}`);
        }
      }
    }
    
    await pretty.newline();
    await pretty.plain('Scheduling (jobs that "praisonai-ts scheduler start" runs):');
    await pretty.plain('  • schedule_add, schedule_list, schedule_remove, schedule_pause, schedule_resume');

    await pretty.newline();
    await pretty.info(`Total: ${filteredMetadata.length + registeredTools.length} tools`);
    await pretty.dim('\nUse "praisonai-ts tools info <id>" for details');
    await pretty.dim('Use "praisonai-ts tools doctor" to check dependencies');
  }
}

async function toolInfo(args: string[], options: ToolsOptions, outputFormat: string): Promise<void> {
  const toolId = args[0];
  
  if (!toolId) {
    if (outputFormat === 'json') {
      outputJson(formatError(ERROR_CODES.MISSING_ARG, 'Please provide a tool ID'));
    } else {
      await pretty.error('Please provide a tool ID');
    }
    process.exit(EXIT_CODES.INVALID_ARGUMENTS);
  }

  // A built-in tool, or a service such as firecrawl that has several.
  const single = (await builtinTools()).find(m => m.id === toolId);
  const service = single ? undefined : await serviceOf(toolId);
  const metadata = single ? { ...single, description: describe(single) } : service?.metadata;
  
  // Also check decorator registry
  const decoratorRegistry = getRegistry();
  const saved = savedTools().find((tool) => tool.name === toolId);
  const registeredTool = decoratorRegistry.get(toolId) ?? saved;

  if (!metadata && !registeredTool) {
    if (outputFormat === 'json') {
      outputJson(formatError(ERROR_CODES.TOOL_NOT_FOUND, `Tool not found: ${toolId}`));
    } else {
      await pretty.error(`Tool not found: ${toolId}`);
      await pretty.dim('Use "praisonai-ts tools list" to see available tools');
    }
    process.exit(EXIT_CODES.RUNTIME_ERROR);
  }

  if (outputFormat === 'json') {
    outputJson(formatSuccess({
      tool: metadata ? {
        id: metadata.id,
        name: metadata.displayName,
        description: metadata.description,
        tags: metadata.tags,
        packageName: packageOf(metadata),
        requiredEnv: metadata.requiredEnv,
        ...(metadata.loginEnv && { loginEnv: metadata.loginEnv }),
        optionalEnv: metadata.optionalEnv,
        install: packageOf(metadata) && metadata.install,
        ...(service && { tools: service.tools }),
        capabilities: metadata.capabilities,
        docsSlug: metadata.docsSlug,
      } : {
        name: registeredTool!.name,
        description: registeredTool!.description,
        type: 'registered',
        ...(saved ? { source: saved.source } : {})
      }
    }));
  } else {
    if (metadata) {
      await pretty.heading(`Tool: ${metadata.displayName}`);
      await pretty.keyValue({
        'ID': metadata.id,
        'Description': metadata.description,
        'Package': packageOf(metadata) ?? 'none needed',
        ...(service && { 'Tools': service.tools.join(', ') }),
        'Tags': metadata.tags.join(', '),
        'Docs': `https://docs.praison.ai/js/${metadata.docsSlug}`,
      });
      
      await pretty.newline();
      await pretty.plain('Required Environment Variables:');
      if (metadata.loginEnv) await pretty.plain(`  One of: ${metadata.loginEnv.map((names) => names.join(' + ')).join(' or ')}`);
      if (metadata.requiredEnv.length > 0) {
        for (const env of metadata.requiredEnv) {
          const isSet = !!process.env[env];
          await pretty.plain(`  ${isSet ? '✓' : '✗'} ${env}`);
        }
      } else if (!metadata.loginEnv) {
        await pretty.dim('  None');
      }
      
      if (packageOf(metadata)) {
        await pretty.newline();
        await pretty.plain('Installation:');
        await pretty.plain(`  ${metadata.install.npm}`);
      }
      
      await pretty.newline();
      await pretty.plain('Capabilities:');
      const caps = Object.entries(metadata.capabilities)
        .filter(([_, v]) => v)
        .map(([k]) => k);
      await pretty.plain(`  ${caps.join(', ') || 'None specified'}`);
    } else {
      await pretty.heading(`Tool: ${registeredTool!.name}`);
      await pretty.keyValue({
        'Name': registeredTool!.name,
        'Type': 'Custom Registered',
        'Description': registeredTool!.description || 'No description',
        ...(saved ? { 'Source': saved.source } : {})
      });
    }
  }
}

/** Whether the package can be found from here. One for ES modules only is found, though `require` refuses it. */
function isInstalled(packageName: string): boolean {
  try {
    nodeRequire().resolve(packageName);
    return true;
  } catch (error) {
    return !isMissingPackage(error, packageName);
  }
}

async function toolDoctor(options: ToolsOptions, outputFormat: string): Promise<void> {
  const builtinMetadata = await getAllBuiltinMetadata();
  
  const results: Array<{
    id: string;
    name: string;
    installed: boolean;
    missingEnv: string[];
    installCmd?: string;
  }> = [];

  for (const meta of builtinMetadata) {
    // Check env vars
    const missingEnv = missingEnvOf(meta);
    
    const packageName = packageOf(meta);
    const installed = packageName === null || isInstalled(packageName);

    results.push({
      id: meta.id,
      name: meta.displayName,
      installed,
      missingEnv,
      installCmd: installed ? undefined : meta.install.npm,
    });
  }

  const allGood = results.every(r => r.installed && r.missingEnv.length === 0);
  const installedCount = results.filter(r => r.installed).length;
  const envIssues = results.filter(r => r.missingEnv.length > 0).length;

  if (outputFormat === 'json') {
    outputJson(formatSuccess({
      status: allGood ? 'healthy' : 'issues_found',
      summary: {
        total: results.length,
        installed: installedCount,
        notInstalled: results.length - installedCount,
        missingEnvVars: envIssues,
      },
      tools: results,
    }));
  } else {
    await pretty.heading('Tools Health Check');
    
    await pretty.newline();
    await pretty.plain(`Summary: ${installedCount}/${results.length} have the package they need, ${envIssues} with missing env vars`);
    await pretty.newline();

    for (const result of results) {
      const status = result.installed && result.missingEnv.length === 0 ? '✓' : '✗';
      await pretty.plain(`${status} ${result.id} (${result.name})`);
      
      if (!result.installed) {
        await pretty.dim(`    Package not installed: ${result.installCmd}`);
      }
      
      if (result.missingEnv.length > 0) {
        await pretty.dim(`    Missing env vars: ${result.missingEnv.join(', ')}`);
      }
    }

    await pretty.newline();
    if (allGood) {
      await pretty.info('All tools are ready to use!');
    } else {
      await pretty.warn('Some tools need attention. Install packages and set env vars as needed.');
    }
  }
}

async function toolExample(args: string[], options: ToolsOptions, outputFormat: string): Promise<void> {
  const toolId = args[0];
  
  if (!toolId) {
    if (outputFormat === 'json') {
      outputJson(formatError(ERROR_CODES.MISSING_ARG, 'Please provide a tool ID'));
    } else {
      await pretty.error('Please provide a tool ID');
    }
    process.exit(EXIT_CODES.INVALID_ARGUMENTS);
  }

  // Tool examples
  const examples: Record<string, string> = {
    'code-execution': `
import { Agent, tools } from 'praisonai';

const agent = new Agent({
  name: 'CodeRunner',
  instructions: 'You can execute Python code to solve problems.',
  tools: [tools.codeExecution()],
});

console.log(await agent.start('Calculate the factorial of 10'));
`,
    'tavily': `
import { Agent, tools } from 'praisonai';

const agent = new Agent({
  name: 'Researcher',
  instructions: 'Search the web for information.',
  tools: [tools.tavily()],
});

console.log(await agent.start('What are the latest AI developments?'));
`,
    'exa': `
import { Agent, tools } from 'praisonai';

const agent = new Agent({
  name: 'WebSearcher',
  instructions: 'Search the web using semantic search.',
  tools: [tools.exa()],
});

console.log(await agent.start('Find AI companies in Europe'));
`,
    'superagent': `
import { Agent, tools } from 'praisonai';

const agent = new Agent({
  name: 'SecureAgent',
  instructions: 'Process text securely.',
  tools: [
    tools.guard(),   // Check for prompt injection
    tools.redact(),  // Remove PII
  ],
});

console.log(await agent.start('Check this text for security issues'));
`,
    'valyu': `
import { Agent, tools } from 'praisonai';

const agent = new Agent({
  name: 'FinanceResearcher',
  instructions: 'Research financial data.',
  tools: [
    tools.valyuFinanceSearch(),
    tools.valyuSecSearch(),
  ],
});

console.log(await agent.start('What is Apple stock price trend?'));
`,
  };

  const example = examples[toolId];
  
  if (!example) {
    if (outputFormat === 'json') {
      outputJson(formatError(ERROR_CODES.TOOL_NOT_FOUND, `No example for tool: ${toolId}`));
    } else {
      await pretty.error(`No example available for: ${toolId}`);
      await pretty.dim(`Available examples: ${Object.keys(examples).join(', ')}`);
    }
    process.exit(EXIT_CODES.RUNTIME_ERROR);
  }

  if (outputFormat === 'json') {
    outputJson(formatSuccess({ toolId, example: example.trim() }));
  } else {
    await pretty.heading(`Example: ${toolId}`);
    await pretty.plain(example);
  }
}

async function toolAdd(args: string[], options: ToolsOptions, outputFormat: string): Promise<void> {
  const packageOrPath = args[0];
  
  if (!packageOrPath) {
    if (outputFormat === 'json') {
      outputJson(formatError(ERROR_CODES.MISSING_ARG, 'Please provide a package name or path'));
    } else {
      await pretty.error('Please provide a package name or path');
      await pretty.dim('Usage: praisonai-ts tools add <package-name>');
      await pretty.dim('       praisonai-ts tools add ./path/to/tool.js');
    }
    process.exit(EXIT_CODES.INVALID_ARGUMENTS);
  }

  try {
    const tool = await addTool(packageOrPath);

    if (outputFormat === 'json') {
      outputJson(formatSuccess({
        registered: true,
        tool: {
          name: tool.name,
          description: tool.description,
          source: isPath(tool.source) ? 'local' : 'npm',
        }
      }));
    } else {
      await pretty.success(`Tool saved: ${tool.name}`);
      await pretty.dim(`Description: ${tool.description}`);
      await pretty.dim(`Use it with: praisonai-ts run --tools ${tool.name} "<task>"`);
    }
  } catch (error) {
    if (outputFormat === 'json') {
      outputJson(formatError(ERROR_CODES.RUNTIME_ERROR, `Failed to register tool: ${error}`));
    } else {
      await pretty.error(`Failed to register tool: ${error}`);
    }
    process.exit(EXIT_CODES.RUNTIME_ERROR);
  }
}

/** Something small for the arguments of the built-in tools, and by type for others. */
const SAMPLES: Record<string, unknown> = {
  query: 'test',
  code: '1 + 1', // valid in Python and in JavaScript
  url: 'https://example.com',
  urls: ['https://example.com'],
  text: 'Write to jane@example.com',
  claim: 'Water boils at 100 degrees Celsius at sea level',
  sources: ['At sea level water boils at 100 degrees Celsius.'],
  selector: 'body',
  value: 'test',
  company: 'Apple',
  sections: ['summary'], // each section is a paid request
};

const SAMPLES_BY_TYPE: Record<string, unknown> = { number: 1, integer: 1, boolean: true, array: [], object: {} };

function sampleInput({ properties = {}, required = [] }: Partial<ToolParameterSchema> = {}): Record<string, unknown> {
  const names = Object.keys(properties).filter((name) => required.includes(name) || name === 'sections');
  return Object.fromEntries(names.map((name) => [name, SAMPLES[name] ?? SAMPLES_BY_TYPE[properties[name].type] ?? 'test']));
}

async function toolTest(args: string[], options: ToolsOptions, outputFormat: string): Promise<void> {
  let toolId = args[0];
  
  if (!toolId) {
    if (outputFormat === 'json') {
      outputJson(formatError(ERROR_CODES.MISSING_ARG, 'Please provide a tool ID'));
    } else {
      await pretty.error('Please provide a tool ID');
    }
    process.exit(EXIT_CODES.INVALID_ARGUMENTS);
  }

  await builtinTools();
  const registry = getToolsRegistry();
  const saved = savedTools().find((tool) => tool.name === toolId);
  if (saved) {
    await loadTools(saved.name);
    toolId = registryId(saved);
  }
  const metadata = registry.getMetadata(toolId);

  if (!metadata) {
    const problem = await toolNotFound(toolId);
    if (outputFormat === 'json') {
      outputJson(formatError(ERROR_CODES.TOOL_NOT_FOUND, problem));
    } else {
      await pretty.error(problem);
    }
    process.exit(EXIT_CODES.RUNTIME_ERROR);
  }

  // Check dependencies
  const missingEnv = missingEnvOf(metadata);
  const packageName = packageOf(metadata);
  // A saved tool was loaded above.
  const install = saved || !packageName || isInstalled(packageName) ? undefined : metadata.install.npm;
  const lacks = [...(install ? ['package'] : []), ...(missingEnv.length > 0 ? ['env vars'] : [])].join(' and ');

  if (lacks && !options.live) {
    if (outputFormat === 'json') {
      outputJson(formatSuccess({
        toolId,
        status: 'dry_run',
        message: `Dry run completed. Missing ${lacks} for live test.`,
        missingEnv,
        ...(install && { missingPackage: packageName, install }),
      }));
    } else {
      await pretty.info(`Dry run for ${toolId}:`);
      await pretty.plain(`  Tool ID: ${metadata.id}`);
      await pretty.plain(`  Package: ${packageName ?? 'none needed'}`);
      if (install) await pretty.warn(`  Package not installed: ${install}`);
      if (missingEnv.length > 0) await pretty.warn(`  Missing env vars: ${missingEnv.join(', ')}`);
      await pretty.dim(`\nUse --live flag to run actual test (requires the ${lacks})`);
    }
    return;
  }

  if (options.live) {
    if (missingEnv.length > 0) {
      if (outputFormat === 'json') {
        outputJson(formatError(ERROR_CODES.MISSING_ARG, `Missing required env vars: ${missingEnv.join(', ')}`));
      } else {
        await pretty.error(`Cannot run live test. Missing env vars: ${missingEnv.join(', ')}`);
      }
      process.exit(EXIT_CODES.RUNTIME_ERROR);
    }

    try {
      const tool = registry.create(toolId);
      if (outputFormat !== 'json') await pretty.info(`Live test for ${toolId}...`);
      const result = await tool.execute(sampleInput(tool.parameters)).finally(() => tool.close?.());
      // Some tools answer with their error, so that a model can read it.
      const { success, error, stderr } = (result ?? {}) as { success?: boolean; error?: string; stderr?: string };
      if (success === false) throw new Error(error || stderr || 'the tool answered with success: false');
      
      if (outputFormat === 'json') {
        outputJson(formatSuccess({
          toolId,
          status: 'success',
          result,
        }));
      } else {
        await pretty.info('Test passed!');
        await pretty.plain(`Result: ${JSON.stringify(result, null, 2)}`);
      }
    } catch (error) {
      if (outputFormat === 'json') {
        outputJson(formatError(ERROR_CODES.RUNTIME_ERROR, `Test failed: ${error}`));
      } else {
        await pretty.error(`Test failed: ${error}`);
      }
      process.exit(EXIT_CODES.RUNTIME_ERROR);
    }
  } else {
    if (outputFormat === 'json') {
      outputJson(formatSuccess({
        toolId,
        status: 'dry_run',
        message: 'Dry run completed successfully.',
        metadata: {
          id: metadata.id,
          package: packageOf(metadata),
          envVars: metadata.requiredEnv,
        }
      }));
    } else {
      await pretty.info(`Dry run for ${toolId}: OK`);
      await pretty.plain(`  What it needs is in place, as far as can be told without a request`);
      await pretty.dim('\nUse --live flag to run actual API test');
    }
  }
}
