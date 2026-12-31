"""
PlanningAgent for creating implementation plans.

Provides planning functionality similar to:
- CrewAI AgentPlanner
- Cursor Plan Mode
- Claude Code Plan Mode

Features:
- Analyze requests and create detailed plans
- Read-only mode for safe research
- Plan refinement based on feedback
- Context analysis
"""

import inspect
import json
from praisonaiagents._logging import get_logger
from typing import List, Optional, Dict, Any, TYPE_CHECKING

from .plan import Plan, PlanStep
from ..llm.model_providers import DEFAULT_MODEL

# Define READ_ONLY_TOOLS locally to avoid circular import
READ_ONLY_TOOLS = [
    "read_file",
    "list_directory",
    "search_codebase",
    "search_files",
    "grep_search",
    "find_files",
    "web_search",
    "get_file_content",
    "list_files",
    "read_document",
    "search_web",
    "fetch_url",
    "get_context",
]

if TYPE_CHECKING:
    from ..agent.agent import Agent
    from ..task.task import Task

logger = get_logger(__name__)

class PlanningAgent:
    """
    Agent specialized in creating implementation plans.
    
    The PlanningAgent analyzes requests, researches the codebase,
    and creates detailed step-by-step plans before execution.
    
    Attributes:
        llm_model: LLM model to use for planning
        read_only: Whether to restrict to read-only tools
        allowed_tools: List of tools available in planning mode
        verbose: Verbosity level
    """
    
    PLANNING_PROMPT = '''You are an expert planning specialist. Your task is to analyze the request and create a detailed, actionable implementation plan.

## Request
{request}

## Available Agents
{agents_info}

## Available Tasks (if any)
{tasks_info}

## Context
{context}

## Instructions
1. Analyze the request thoroughly
2. Break it down into clear, actionable steps
3. Assign appropriate agents to each step
4. Identify dependencies between steps
5. Consider potential risks and edge cases

## Output Format
Respond with a JSON object in this exact format:
{{
    "name": "Brief plan name",
    "description": "Detailed description of what this plan accomplishes",
    "steps": [
        {{
            "description": "Clear description of what this step does",
            "agent": "Name of the agent to execute this step (or null)",
            "tools": ["list", "of", "tools", "needed"],
            "dependencies": ["list of step IDs this depends on"]
        }}
    ]
}}

Important:
- Each step should be atomic and clearly defined
- Dependencies should reference step indices (e.g., "step_0", "step_1")
- Be specific about what each step accomplishes
- Consider the order of operations carefully'''

    REFINEMENT_PROMPT = '''You are refining an existing implementation plan based on feedback.

## Original Plan
{original_plan}

## Feedback
{feedback}

## Instructions
1. Review the original plan
2. Apply the feedback to improve the plan
3. Maintain the same JSON format
4. Keep steps that are still valid
5. Add, modify, or remove steps as needed

## Output Format
Respond with a JSON object in the same format as the original plan:
{{
    "name": "Updated plan name",
    "description": "Updated description",
    "steps": [...]
}}'''

    ANALYSIS_PROMPT = '''Analyze the following context and provide insights for planning:

## Context
{context}

## Instructions
1. Identify the key components and their relationships
2. Note any patterns or conventions
3. Highlight potential challenges
4. Suggest best practices to follow

Provide a concise analysis that will help in creating an implementation plan.'''

    def __init__(
        self,
        llm: str = DEFAULT_MODEL,
        read_only: bool = True,
        verbose: int = 0,
        tools: Optional[List] = None,
        reasoning: bool = False,
        max_reasoning_steps: int = 5
    ):
        """
        Initialize PlanningAgent.
        
        Args:
            llm: LLM model to use for planning
            read_only: Whether to restrict to read-only tools
            verbose: Verbosity level
            tools: Optional list of tools for research during planning
            reasoning: Whether to enable reasoning mode with chain-of-thought
            max_reasoning_steps: Maximum reasoning iterations (default 5)
        """
        self.llm_model = llm
        self.read_only = read_only
        self.verbose = verbose
        self.tools = tools or []
        self.reasoning = reasoning
        self.max_reasoning_steps = max_reasoning_steps
        self.allowed_tools = READ_ONLY_TOOLS.copy() if read_only else []
        self._llm = None
        self._agent = None
        self._model_options = {}
        self._completer = None
        self._count_usage = None  # the owning agent's, for the research agent's requests
        
    def _effective_verbose(self, verbose: Optional[bool] = None) -> int:
        if verbose is None:
            return int(self.verbose or 0)
        return int(verbose)

    def _llm_request_options(self, verbose: Optional[bool] = None) -> Dict[str, Any]:
        """Display options for direct LLM calls; a silent planner stays silent."""
        return {"verbose": bool(self._effective_verbose(verbose)), "stream": False}

    def _get_llm(self):
        """Lazy load LLM instance."""
        if self._llm is None:
            from ..llm import LLM
            self._llm = LLM(model=self.llm_model, **self._model_options)
            if not self.verbose and hasattr(self._llm, "verbose") and "verbose" not in self._model_options:
                self._llm.verbose = False
        return self._llm
    
    def _build_agent(self, verbose: Optional[bool] = None):
        from ..agent.agent import Agent

        effective_verbose = bool(self._effective_verbose(verbose))
        connection = {
            key: self._model_options[key]
            for key in ("base_url", "api_key", "auth")
            if key in self._model_options
        }
        model = self.llm_model
        if self._model_options.keys() - connection.keys():
            model = {"model": model, **self._model_options}
        agent = Agent(
            name="Planning Research Agent",
            role="Research and Planning Specialist",
            goal="Research information and create detailed implementation plans",
            model=model,
            tools=self.tools,
            output="verbose" if effective_verbose else "silent",
            **connection,
        )
        if self._count_usage is not None:
            agent._record_model_llm_usage = self._count_usage
        return agent

    def _get_agent(self, verbose: Optional[bool] = None):
        """
        Lazy load Agent instance for tool-enabled planning.

        When ``verbose`` differs from ``self.verbose``, returns a helper Agent
        configured with that verbosity without mutating ``self._agent``.

        Returns:
            Agent instance if tools are provided, None otherwise
        """
        if not self.tools:
            return None

        effective_verbose = bool(self._effective_verbose(verbose))
        if verbose is None or effective_verbose == bool(self.verbose):
            if self._agent is None:
                self._agent = self._build_agent(verbose=bool(self.verbose))
            return self._agent

        if self._agent is not None and bool(getattr(self._agent, "verbose", False)) == effective_verbose:
            return self._agent
        return self._build_agent(verbose=effective_verbose)

    def _format_agents_info(self, agents: List['Agent']) -> str:
        """
        Format agent information for the prompt.
        
        Args:
            agents: List of Agent instances
            
        Returns:
            Formatted string describing agents
        """
        if not agents:
            return "No agents specified"
            
        lines = []
        for agent in agents:
            name = getattr(agent, 'name', 'Unnamed')
            role = getattr(agent, 'role', 'General')
            goal = getattr(agent, 'goal', '')
            
            line = f"- **{name}** ({role})"
            if goal:
                line += f": {goal}"
            lines.append(line)
            
        return "\n".join(lines)
    
    def _format_tasks_info(self, tasks: Optional[List['Task']]) -> str:
        """
        Format task information for the prompt.
        
        Args:
            tasks: List of Task instances
            
        Returns:
            Formatted string describing tasks
        """
        if not tasks:
            return "No predefined tasks"
            
        lines = []
        for task in tasks:
            name = getattr(task, 'name', None) or getattr(task, 'description', 'Unnamed')[:50]
            desc = getattr(task, 'description', '')[:100]
            
            lines.append(f"- {name}: {desc}")
            
        return "\n".join(lines)
    
    def _parse_plan_response(self, response: str) -> Plan:
        """
        Parse LLM response into a Plan object.
        
        Args:
            response: JSON string from LLM
            
        Returns:
            Plan instance
        """
        try:
            # Try to extract JSON from response
            # Handle cases where LLM includes extra text
            json_start = response.find('{')
            json_end = response.rfind('}') + 1
            
            if json_start >= 0 and json_end > json_start:
                json_str = response[json_start:json_end]
                data = json.loads(json_str)
            else:
                raise ValueError("No JSON found in response")
                
            raw_steps = data.get("steps", [])
            if not isinstance(raw_steps, list):
                raise ValueError("Plan steps must be a list")

            steps = []
            for i, step_data in enumerate(raw_steps):
                if not isinstance(step_data, dict):
                    raise ValueError(f"Plan step {i} must be an object")
                description = step_data.get("description", "")
                agent = step_data.get("agent")
                tools = step_data.get("tools", [])
                dependencies = step_data.get("dependencies", [])
                if not isinstance(description, str) or (agent is not None and not isinstance(agent, str)):
                    raise ValueError(f"Plan step {i} has an invalid description or agent")
                for field, value in (("tools", tools), ("dependencies", dependencies)):
                    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
                        raise ValueError(f"Plan step {i} {field} must be a list of strings")
                steps.append(PlanStep(
                    id=f"step_{i}",
                    description=description,
                    agent=agent,
                    tools=tools,
                    dependencies=dependencies,
                ))
                
            return Plan(
                name=data.get("name", "Implementation Plan"),
                description=data.get("description", ""),
                steps=steps
            )
            
        except (json.JSONDecodeError, ValueError) as e:
            logger.warning(f"Failed to parse plan response: {e}")
            # Return a simple plan with the response as a single step
            return Plan(
                name="Implementation Plan",
                description="Auto-generated plan",
                steps=[PlanStep(description=response[:500])]
            )
    
    def _format_planning_prompt(self, request, agents, tasks, context, verbose: Optional[bool] = None):
        prompt = self.PLANNING_PROMPT.format(
            request=request,
            agents_info=self._format_agents_info(agents),
            tasks_info=self._format_tasks_info(tasks),
            context=context or "No additional context provided",
        )
        if self._effective_verbose(verbose) >= 2:
            logger.info(f"Creating plan for: {request[:100]}...")
        return prompt

    async def create_plan(
        self,
        request: str,
        agents: List['Agent'],
        tasks: Optional[List['Task']] = None,
        context: Optional[str] = None,
        verbose: Optional[bool] = None,
    ) -> Plan:
        """
        Create an implementation plan for the given request.
        
        Args:
            request: The user's request or goal
            agents: List of available agents
            tasks: Optional list of predefined tasks
            context: Optional additional context
            verbose: Optional per-call verbosity override
            
        Returns:
            Plan instance with steps
        """
        llm = self._get_llm()
        
        prompt = self._format_planning_prompt(request, agents, tasks, context, verbose=verbose)

        # Get LLM response
        response = await llm.get_response_async(prompt, **self._llm_request_options(verbose=verbose))
        
        # Parse response into Plan
        plan = self._parse_plan_response(response)
        
        if self._effective_verbose(verbose) >= 1:
            logger.info(f"Created plan '{plan.name}' with {len(plan.steps)} steps")
            
        return plan
    
    def create_plan_sync(
        self,
        request: str,
        agents: List['Agent'],
        tasks: Optional[List['Task']] = None,
        context: Optional[str] = None,
        verbose: Optional[bool] = None,
    ) -> Plan:
        """
        Synchronous version of create_plan.
        
        Args:
            request: The user's request or goal
            agents: List of available agents
            tasks: Optional list of predefined tasks
            context: Optional additional context
            verbose: Optional per-call verbosity override
            
        Returns:
            Plan instance with steps
        """
        # Format the prompt
        prompt = self._format_planning_prompt(request, agents, tasks, context, verbose=verbose)
        
        if self._completer is not None:
            if verbose is not None:
                response = self._completer(prompt, verbose=bool(verbose))
            else:
                response = self._completer(prompt)
        elif (agent := self._get_agent(verbose=verbose)) is not None:
            try:
                response = agent.chat(prompt)
            finally:
                if agent is not self._agent and hasattr(agent, "close"):
                    agent.close()
        else:
            response = self._get_llm().get_response(prompt, **self._llm_request_options(verbose=verbose))
        
        # Parse response into Plan
        plan = self._parse_plan_response(response)
        
        if self._effective_verbose(verbose) >= 1:
            logger.info(f"Created plan '{plan.name}' with {len(plan.steps)} steps")
            
        return plan
    
    async def refine_plan(
        self,
        plan: Plan,
        feedback: str,
        verbose: Optional[bool] = None,
    ) -> Plan:
        """
        Refine an existing plan based on feedback.
        
        Args:
            plan: Original plan to refine
            feedback: User feedback for refinement
            verbose: Optional per-call verbosity override
            
        Returns:
            Refined Plan instance
        """
        llm = self._get_llm()
        
        # Format the prompt
        prompt = self.REFINEMENT_PROMPT.format(
            original_plan=json.dumps(plan.to_dict(), indent=2),
            feedback=feedback
        )
        
        if self._effective_verbose(verbose) >= 2:
            logger.info(f"Refining plan based on feedback: {feedback[:100]}...")
            
        # Get LLM response
        response = await llm.get_response_async(prompt, **self._llm_request_options(verbose=verbose))
        
        # Parse response into Plan
        refined = self._parse_plan_response(response)
        
        # Preserve original ID
        refined.id = plan.id
        
        if self._effective_verbose(verbose) >= 1:
            logger.info(f"Refined plan '{refined.name}' with {len(refined.steps)} steps")
            
        return refined
    
    def refine_plan_sync(
        self,
        plan: Plan,
        feedback: str,
        verbose: Optional[bool] = None,
    ) -> Plan:
        """
        Synchronous version of refine_plan.
        
        Args:
            plan: Original plan to refine
            feedback: User feedback for refinement
            verbose: Optional per-call verbosity override
            
        Returns:
            Refined Plan instance
        """
        llm = self._get_llm()
        
        # Format the prompt
        prompt = self.REFINEMENT_PROMPT.format(
            original_plan=json.dumps(plan.to_dict(), indent=2),
            feedback=feedback
        )
        
        if self._effective_verbose(verbose) >= 2:
            logger.info(f"Refining plan based on feedback: {feedback[:100]}...")
            
        # Get LLM response
        response = llm.get_response(prompt, **self._llm_request_options(verbose=verbose))
        
        # Parse response into Plan
        refined = self._parse_plan_response(response)
        
        # Preserve original ID
        refined.id = plan.id
        
        if self._effective_verbose(verbose) >= 1:
            logger.info(f"Refined plan '{refined.name}' with {len(refined.steps)} steps")
            
        return refined
    
    async def analyze_context(
        self,
        context: str,
        verbose: Optional[bool] = None,
    ) -> str:
        """
        Analyze context and provide insights for planning.
        
        Args:
            context: Context to analyze (e.g., codebase summary)
            verbose: Optional per-call verbosity override
            
        Returns:
            Analysis string
        """
        llm = self._get_llm()
        
        prompt = self.ANALYSIS_PROMPT.format(context=context)
        
        if self._effective_verbose(verbose) >= 2:
            logger.info("Analyzing context...")
            
        response = await llm.get_response_async(prompt, **self._llm_request_options(verbose=verbose))
        
        return response
    
    def analyze_context_sync(
        self,
        context: str,
        verbose: Optional[bool] = None,
    ) -> str:
        """
        Synchronous version of analyze_context.
        
        Args:
            context: Context to analyze
            verbose: Optional per-call verbosity override
            
        Returns:
            Analysis string
        """
        llm = self._get_llm()
        
        prompt = self.ANALYSIS_PROMPT.format(context=context)
        
        if self._effective_verbose(verbose) >= 2:
            logger.info("Analyzing context...")
            
        response = llm.get_response(prompt, **self._llm_request_options(verbose=verbose))
        
        return response
    
    def is_tool_allowed(self, tool_name: str) -> bool:
        """
        Check if a tool is allowed in planning mode.
        
        Args:
            tool_name: Name of the tool to check
            
        Returns:
            True if tool is allowed
        """
        if not self.read_only:
            return True
        return tool_name in self.allowed_tools


def _accepts_verbose(fn) -> bool:
    """Return True if *fn* accepts a ``verbose`` keyword argument."""
    if getattr(fn, "__func__", None) in (
        PlanningAgent.create_plan,
        PlanningAgent.create_plan_sync,
    ):
        return True
    try:
        params = inspect.signature(fn).parameters.values()
    except (TypeError, ValueError):
        return False
    return any(
        p.name == "verbose" or p.kind is inspect.Parameter.VAR_KEYWORD
        for p in params
    )
