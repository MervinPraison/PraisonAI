import { Agent as SimpleAgent, SimpleAgentConfig } from './simple';
import { AgentTeam as SimpleAgentTeam } from './team';
import { Agent as TaskAgent, TaskAgentTeam, TaskAgentConfig } from './types';
import { Task } from './types';
import { resolveModelInput } from './features/model-input';
import type { ChatCompletionTool } from 'openai/resources/chat/completions';

export interface ProxyAgentConfig extends Partial<SimpleAgentConfig>, Partial<Omit<TaskAgentConfig, 'llm'>> {
  task?: Task;
  tools?: any[];
  toolFunctions?: Record<string, Function>;
}

export class Agent {
  private simpleAgent: SimpleAgent | null = null;
  private taskAgent: TaskAgent | null = null;
  private instructions: string;

  constructor(config: ProxyAgentConfig) {
    this.instructions = config.instructions || '';
    
    // Auto-detect mode based on task presence
    if (config.task) {
      const llm = resolveModelInput('llm', config.llm);
      if (llm.provider) throw new TypeError('Agent llm: an Agent with a `task` takes a model name, not a model object.');
      const taskConfig: TaskAgentConfig = {
        name: config.name || 'TaskAgent',
        role: config.role || 'Assistant',
        goal: config.goal || 'Help complete the task',
        backstory: config.backstory || 'You are an AI assistant',
        verbose: config.verbose,
        // TaskAgent takes a model name; SimpleAgentConfig.llm may be an LLMConfig.
        llm: llm.name,
        markdown: config.markdown
      };
      this.taskAgent = new TaskAgent(taskConfig);
    } else {
      const simpleConfig: SimpleAgentConfig = {
        instructions: this.instructions,
        name: config.name,
        verbose: config.verbose,
        llm: config.llm,
        markdown: config.markdown,
        tools: config.tools,
        toolFunctions: config.toolFunctions
      };
      this.simpleAgent = new SimpleAgent(simpleConfig);
    }
    
    // Register tool functions if provided
    if (config.tools && this.simpleAgent) {
      // Look for tool functions in the global scope
      for (const tool of config.tools) {
        if (tool.type === 'function' && tool.function && tool.function.name) {
          const funcName = tool.function.name;
          // Check if function exists in global scope using a safer approach
          const globalAny = global as any;
          
          if (typeof globalAny[funcName] === 'function') {
            this.simpleAgent.registerToolFunction(funcName, globalAny[funcName]);
          } else if (typeof globalAny['get_' + funcName] === 'function') {
            // Try with 'get_' prefix (common convention)
            this.simpleAgent.registerToolFunction(funcName, globalAny['get_' + funcName]);
          } else {
            // Try to find the function in the global scope by iterating through all properties
            for (const key in globalAny) {
              if (key.toLowerCase() === funcName.toLowerCase() || 
                  key.toLowerCase() === 'get_' + funcName.toLowerCase()) {
                if (typeof globalAny[key] === 'function') {
                  this.simpleAgent.registerToolFunction(funcName, globalAny[key]);
                  break;
                }
              }
            }
          }
        }
      }
    }
  }

  getInstructions(): string {
    return this.instructions;
  }

  async execute(input: Task | string): Promise<any> {
    if (this.taskAgent) {
      const task = input as Task;
      const depResults = task.dependencies.map(dep => dep.result);
      return this.taskAgent.execute(task, depResults);
    } else if (this.simpleAgent) {
      return this.simpleAgent.execute(input as string);
    }
    throw new Error('No agent implementation available');
  }

  async start(prompt: string, previousResult?: string): Promise<string> {
    if (this.simpleAgent) {
      return this.simpleAgent.start(prompt, previousResult);
    } else if (this.taskAgent) {
      // For task agents, we'll use execute but wrap the prompt in a simple task
      const task = new Task({
        name: 'Start Task',
        description: prompt,
        expected_output: 'A response to the prompt',
        dependencies: []
      });
      return this.taskAgent.execute(task, [previousResult]);
    }
    throw new Error('No agent implementation available');
  }

  async chat(prompt: string, previousResult?: string): Promise<string> {
    if (this.simpleAgent) {
      return this.simpleAgent.chat(prompt, previousResult);
    } else if (this.taskAgent) {
      // For task agents, we'll use execute but wrap the prompt in a simple task
      const task = new Task({
        name: 'Chat Task',
        description: prompt,
        expected_output: 'A response to the chat prompt',
        dependencies: []
      });
      return this.taskAgent.execute(task, [previousResult]);
    }
    throw new Error('No agent implementation available');
  }
}

export class AgentTeam {
  private simpleImpl: SimpleAgentTeam | null = null;
  private taskImpl: TaskAgentTeam | null = null;

  constructor(config: any) {
    // Auto-detect mode based on tasks type
    if (Array.isArray(config.tasks)) {
      // If tasks are provided and are strings, use simple mode
      if (config.tasks.length > 0 && typeof config.tasks[0] === 'string') {
        this.simpleImpl = new SimpleAgentTeam({
          agents: config.agents,
          tasks: config.tasks,
          verbose: config.verbose,
          process: config.process
        });
      } else if (config.tasks.length > 0) {
        // If tasks are provided but not strings, use task mode
        this.taskImpl = new TaskAgentTeam({
          agents: config.agents,
          tasks: config.tasks,
          verbose: config.verbose,
          process: config.process,
          manager_llm: config.manager_llm
        });
      }
    }
    
    // If no tasks provided, create simple implementation with auto-generated tasks
    if (!this.simpleImpl && !this.taskImpl) {
      this.simpleImpl = new SimpleAgentTeam({
        agents: config.agents,
        verbose: config.verbose,
        process: config.process
      });
    }
  }

  async start(): Promise<string[]> {
    if (this.simpleImpl) {
      return this.simpleImpl.start();
    } else if (this.taskImpl) {
      return this.taskImpl.start();
    }
    throw new Error('No implementation available');
  }

  async chat(): Promise<string[]> {
    if (this.simpleImpl) {
      return this.simpleImpl.chat();
    } else if (this.taskImpl) {
      // For task-based implementation, start() is equivalent to chat()
      return this.taskImpl.start();
    }
    throw new Error('No implementation available');
  }
}

/**
 * PraisonAIAgents - Silent alias for AgentTeam (backward compatibility)
 * @deprecated Use AgentTeam instead
 */
export const PraisonAIAgents = AgentTeam;

/**
 * Agents - Silent alias for AgentTeam (backward compatibility)
 * @deprecated Use AgentTeam instead
 */
export const Agents = AgentTeam;

export { Task } from './types';
