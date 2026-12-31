"""
A2A Agent Card Generation

Generate Agent Cards from PraisonAI Agents for A2A discovery.
"""

import inspect
from typing import TYPE_CHECKING, List, Optional

from praisonaiagents.ui.a2a.types import (
    AgentCard,
    AgentCapabilities,
    AgentSkill,
    SecurityScheme,
    HTTPAuthSecurityScheme,
)

if TYPE_CHECKING:
    from praisonaiagents import Agent


def extract_skills_from_tools(tools: Optional[List]) -> List[AgentSkill]:
    """
    Extract AgentSkill objects from a list of tools.
    
    Args:
        tools: List of tool functions or objects
        
    Returns:
        List of AgentSkill objects
    """
    if not tools:
        return []
    
    skills = []
    
    for tool in tools:
        # Skip non-callable items
        if not callable(tool):
            continue
        
        # Get function name; a tool object (BaseTool) has name, not __name__
        name = getattr(tool, '__name__', None) or getattr(tool, 'name', None)
        if not name or not isinstance(name, str):
            continue
        
        # Get description from docstring, else the tool's own description
        docstring = inspect.getdoc(tool)
        description = (
            docstring.split('\n')[0] if docstring
            else getattr(tool, 'description', None) or f"Tool: {name}"
        )
        
        # Create skill
        skill = AgentSkill(
            id=name,
            name=name,
            description=description,
            tags=["tool"],
        )
        skills.append(skill)
    
    return skills


def generate_agent_card(
    agent: "Agent",
    url: str,
    version: str = "1.0.0",
    streaming: bool = False,
    push_notifications: bool = False,
    auth_token: Optional[str] = None,
) -> AgentCard:
    """
    Generate an A2A Agent Card from a PraisonAI Agent.
    
    Args:
        agent: PraisonAI Agent instance
        url: URL where the A2A endpoint is hosted
        version: Version string for the agent
        streaming: Whether streaming is supported
        push_notifications: Whether push notifications are supported
        auth_token: If set, advertise Bearer auth in securitySchemes
        
    Returns:
        AgentCard object for A2A discovery
    """
    # Get agent name
    name = getattr(agent, 'name', None) or "PraisonAI Agent"
    
    # Build description from role, goal, or instructions
    description_parts = []
    
    role = getattr(agent, 'role', None)
    if role:
        description_parts.append(role)
    
    goal = getattr(agent, 'goal', None)
    if goal:
        description_parts.append(goal)
    
    instructions = getattr(agent, 'instructions', None)
    if instructions and not description_parts:
        # Use first line of instructions if no role/goal
        description_parts.append(instructions.split('\n')[0][:200])
    
    description = ". ".join(description_parts) if description_parts else "PraisonAI Agent"
    
    # Extract skills from tools
    tools = getattr(agent, 'tools', None)
    skills = extract_skills_from_tools(tools)
    
    # Build capabilities
    capabilities = AgentCapabilities(
        streaming=streaming,
        push_notifications=push_notifications,
        extended_agent_card=bool(auth_token),
    )
    
    # Build security schemes if auth is configured
    security_schemes = None
    security = None
    if auth_token:
        security_schemes = {
            "bearer": SecurityScheme(
                http=HTTPAuthSecurityScheme(
                    scheme="bearer",
                    bearer_format="token",
                )
            )
        }
        security = [{"bearer": []}]
    
    # Create Agent Card
    card = AgentCard(
        name=name,
        url=url,
        version=version,
        description=description,
        capabilities=capabilities,
        skills=skills if skills else None,
        provider={"name": "PraisonAI", "organization": "PraisonAI", "url": "https://praison.ai"},
        security_schemes=security_schemes,
        security=security,
    )
    
    return card
