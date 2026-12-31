"""
Agents Adapter

Maps PraisonAI agent operations to MCP tools.
"""

import logging
from typing import Optional

from ..registry import register_tool

logger = logging.getLogger(__name__)


def register_agent_tools() -> None:
    """Register agent-related MCP tools."""
    
    @register_tool("praisonai.agent.chat")
    def agent_chat(
        message: str,
        model: str = "gpt-6-luna",
    ) -> str:
        """Chat with a PraisonAI assistant.

        The server owns the persona; the connecting client cannot set the
        agent's instructions. To publish *your* product's agents (with their
        own instructions/tools) use ``serve_agents([...])``.
        """
        try:
            from praisonaiagents import Agent
            from praisonaiagents.agent.chat_mixin import chat_or_raise_if_cut
            
            agent = Agent(
                instructions="You are a helpful assistant.",
                llm=model,
            )
            result = chat_or_raise_if_cut(agent, message)
            return str(result)
        except ImportError:
            return "Error: praisonaiagents not installed"
        except Exception as e:
            return f"Error: {e}"
    
    @register_tool("praisonai.agent.run")
    def agent_run(
        task: str,
        model: str = "gpt-6-luna",
    ) -> str:
        """Run a task with a PraisonAI assistant (server-owned persona)."""
        try:
            from praisonaiagents import Agent
            from praisonaiagents.agent.chat_mixin import chat_or_raise_if_cut
            
            agent = Agent(
                instructions="You are a helpful assistant.",
                llm=model,
            )
            result = chat_or_raise_if_cut(agent, task, _method="start")
            return str(result)
        except ImportError:
            return "Error: praisonaiagents not installed"
        except Exception as e:
            return f"Error: {e}"
    
    @register_tool("praisonai.workflow.run")
    def workflow_run(
        yaml_content: str,
    ) -> str:
        """Run a workflow from YAML definition."""
        try:
            import yaml
            from praisonai_mcp._wrapper_bridge import wrapper_callable
            AgentsGenerator = wrapper_callable("praisonai.agents_generator", "AgentsGenerator")
            
            # Parse YAML to validate
            yaml.safe_load(yaml_content)
            
            # Write to temp file and run
            import tempfile
            with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
                f.write(yaml_content)
                temp_path = f.name
            
            generator = AgentsGenerator(
                agent_file=temp_path,
                framework="praisonai",
                config_list=[],
            )
            result = generator.generate_crew_and_kickoff()
            return str(result)
        except Exception as e:
            return f"Error: {e}"
    
    @register_tool("praisonai.workflow.run_file")
    def workflow_run_file(
        file_path: str,
    ) -> str:
        """Run a workflow from YAML file path."""
        try:
            from praisonai_mcp._wrapper_bridge import wrapper_callable
            AgentsGenerator = wrapper_callable("praisonai.agents_generator", "AgentsGenerator")
            
            from .extended_capabilities import _local_path

            generator = AgentsGenerator(
                agent_file=_local_path(file_path),
                framework="praisonai",
                config_list=[],
            )
            result = generator.generate_crew_and_kickoff()
            return str(result)
        except Exception as e:
            return f"Error: {e}"
    
    @register_tool("praisonai.research.run")
    def research_run(
        topic: str,
        depth: str = "medium",
    ) -> str:
        """Run deep research on a topic."""
        try:
            from praisonaiagents import Agent
            from praisonaiagents.agent.chat_mixin import chat_or_raise_if_cut
            
            instructions = f"""You are a research agent. Conduct thorough research on the given topic.
            Research depth: {depth}
            Provide comprehensive findings with sources where possible."""
            
            agent = Agent(
                instructions=instructions,
                llm="gpt-6-luna",
            )
            result = chat_or_raise_if_cut(
                agent, f"Research the following topic thoroughly: {topic}", _method="start")
            return str(result)
        except ImportError:
            return "Error: praisonaiagents not installed"
        except Exception as e:
            return f"Error: {e}"
    
    logger.info("Registered agent MCP tools")
