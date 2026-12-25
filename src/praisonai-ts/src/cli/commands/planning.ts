/**
 * Planning command - Task planning and todo management
 */

import { createPlan, TodoItem } from '../../planning';
import { cliPath, readJson, updateJson } from '../runtime/local-store';
import { outputJson, formatSuccess, formatError } from '../output/json';
import * as pretty from '../output/pretty';
import { EXIT_CODES } from '../spec/cli-spec';
import { ERROR_CODES, exitWithError, handleCommandError } from '../output/errors';

export interface PlanningOptions {
  verbose?: boolean;
  output?: 'json' | 'text' | 'pretty';
  json?: boolean;
}

interface SavedPlanning {
  plans: Array<{ id: string; name: string; status: string; createdAt: number }>;
  todos: Array<{ id: string; content: string; status: string; createdAt: number }>;
}
const file = () => cliPath('planning.json');
const nothing = (): SavedPlanning => ({ plans: [], todos: [] });

export async function execute(args: string[], options: PlanningOptions): Promise<void> {
  const action = args[0] || 'help';
  const actionArgs = args.slice(1);
  const outputFormat = options.json ? 'json' : (options.output || 'pretty');

  try {
    switch (action) {
      case 'create':
        await createNewPlan(actionArgs, outputFormat);
        break;
      case 'list':
        await listPlans(outputFormat);
        break;
      case 'todo':
        await manageTodo(actionArgs, outputFormat);
        break;
      case 'help':
      default:
        await showHelp(outputFormat);
        break;
    }
  } catch (error) {
    await handleCommandError(outputFormat, error);
  }
}

async function createNewPlan(args: string[], outputFormat: string): Promise<void> {
  const name = args.join(' ');
  if (!name) {
    if (outputFormat === 'json') {
      outputJson(formatError(ERROR_CODES.MISSING_ARG, 'Please provide a name for the plan'));
    } else {
      await pretty.error('Please provide a name for the plan');
    }
    process.exit(EXIT_CODES.INVALID_ARGUMENTS);
  }

  const plan = createPlan({
    name,
    description: name
  });
  await updateJson(file(), nothing(), ({ plans }) => {
    plans.push({ id: plan.id, name: plan.name, status: plan.status, createdAt: Date.now() });
  });

  if (outputFormat === 'json') {
    outputJson(formatSuccess({
      id: plan.id,
      name: plan.name,
      status: plan.status
    }));
  } else {
    await pretty.success(`Plan created: ${plan.id}`);
    await pretty.plain(`Name: ${name}`);
  }
}

async function listPlans(outputFormat: string): Promise<void> {
  const { plans } = readJson(file(), nothing());
  if (outputFormat === 'json') {
    outputJson(formatSuccess({ plans, count: plans.length }));
    return;
  }
  await pretty.heading('Plans');
  if (plans.length === 0) await pretty.info('No plans');
  for (const plan of plans) await pretty.plain(`  • ${plan.name} (${plan.id}, ${plan.status})`);
}

async function manageTodo(args: string[], outputFormat: string): Promise<void> {
  const subAction = args[0] || 'list';
  const todoArgs = args.slice(1);

  switch (subAction) {
    case 'add':
      const content = todoArgs.join(' ');
      if (!content) {
        if (outputFormat === 'json') {
          outputJson(formatError(ERROR_CODES.MISSING_ARG, 'Please provide todo content'));
        } else {
          await pretty.error('Please provide todo content');
        }
        process.exit(EXIT_CODES.INVALID_ARGUMENTS);
      }
      const newItem = new TodoItem({ content });
      await updateJson(file(), nothing(), ({ todos }) => {
        const { id, status, createdAt } = newItem;
        todos.push({ id, content, status, createdAt });
      });
      if (outputFormat === 'json') {
        outputJson(formatSuccess({ added: true, id: newItem.id, content: newItem.content }));
      } else {
        await pretty.success(`Todo added: ${content}`);
      }
      break;
    case 'help':
      return showHelp(outputFormat);
    case 'list':
      const items = readJson(file(), nothing()).todos;
      if (outputFormat === 'json') {
        outputJson(formatSuccess({ items, count: items.length }));
      } else {
        await pretty.heading('Todo List');
        if (items.length === 0) {
          await pretty.info('No todos');
        } else {
          for (const todo of items) {
            const status = todo.status === 'completed' ? '✓' : '○';
            await pretty.plain(`  ${status} ${todo.content}`);
          }
        }
      }
      break;
    default:
      await exitWithError(outputFormat, `Unknown subcommand: planning todo ${subAction}. Available: add, list`, { code: ERROR_CODES.INVALID_ARGS, exitCode: EXIT_CODES.INVALID_ARGUMENTS });
  }
}

async function showHelp(outputFormat: string): Promise<void> {
  const help = {
    command: 'planning',
    subcommands: [
      { name: 'create <goal>', description: 'Create a new plan' },
      { name: 'list', description: 'List saved plans' },
      { name: 'todo add <title>', description: 'Add a todo item' },
      { name: 'todo list', description: 'List todo items' },
      { name: 'help', description: 'Show this help' }
    ]
  };

  if (outputFormat === 'json') {
    outputJson(formatSuccess(help));
  } else {
    await pretty.heading('Planning Command');
    await pretty.plain('Task planning and todo management\n');
    await pretty.plain('Subcommands:');
    for (const cmd of help.subcommands) {
      await pretty.plain(`  ${cmd.name.padEnd(25)} ${cmd.description}`);
    }
  }
}
