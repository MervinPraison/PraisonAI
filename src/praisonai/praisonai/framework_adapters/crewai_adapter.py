"""
CrewAI framework adapter.

Provides lazy-loaded, scoped integration with CrewAI framework.
"""

import logging
from typing import Dict, List, Any, Optional
from .base import BaseFrameworkAdapter, scoped_telemetry_disable, warn_unsupported_fields

logger = logging.getLogger(__name__)


class CrewAIAdapter(BaseFrameworkAdapter):
    """Adapter for CrewAI framework with scoped telemetry disabling."""
    
    name = "crewai"
    install_hint = 'pip install "praisonai-frameworks[crewai]"'
    requires_tools_extra = True
    # CrewAI exposes a native async entry point (crew.kickoff_async(), available
    # since crewai 0.28); arun awaits it directly instead of pinning a worker
    # thread. When an older crewai without kickoff_async is installed, arun
    # transparently falls back to the base thread-offload path.
    SUPPORTS_ASYNC = True
    # Extended YAML fields CrewAI actually consumes; the rest are dropped and
    # warned about via warn_unsupported_fields.
    SUPPORTED_YAML_FIELDS = frozenset({
        "allow_delegation", "max_iter", "max_rpm", "max_execution_time",
        "verbose", "cache", "system_template", "prompt_template",
        "response_template", "llm", "function_calling_llm",
    })
    
    def is_available(self) -> bool:
        """Check if CrewAI is available for import."""
        from .._framework_availability import is_available
        return is_available("crewai")

    def _crewai_llm(self, spec: Any, llm_config: Optional[List[Dict]]):
        """Build a ``crewai.LLM`` so the configured model name reaches CrewAI."""
        from crewai import LLM

        model, base, key = self._llm_settings(spec, llm_config)
        return LLM(model=model, base_url=base or None, api_key=key or None)

    def run(
        self,
        config: Dict[str, Any],
        llm_config: List[Dict],
        topic: str,
        *,
        tools_dict: Optional[Dict[str, Any]] = None,
        agent_callback = None,
        task_callback = None,
        cli_config: Optional[Dict[str, Any]] = None,
    ) -> str:
        """
        Run CrewAI with given configuration.
        
        Args:
            config: CrewAI configuration with agents and tasks
            llm_config: LLM configuration list
            topic: Topic for the tasks
            tools_dict: Available tools dictionary
            agent_callback: Callback for agent events
            task_callback: Callback for task events
            cli_config: CLI configuration
            
        Returns:
            Execution result as string
        """
        # Observability init/finalize is owned by the generator via the
        # observability_session context manager, so the adapter no longer
        # finalizes here — this keeps the lifecycle symmetric across every
        # adapter and prevents double-finalize.
        from crewai.telemetry import Telemetry

        crew = self._build_crew(
            config, llm_config, topic,
            tools_dict=tools_dict,
            agent_callback=agent_callback,
            task_callback=task_callback,
            cli_config=cli_config,
        )

        # Prefer per-instance telemetry shadowing around kickoff so the
        # opt-out is race-free even under concurrent runs. Falls back to
        # the (locked) class-level patch when the Crew does not expose a
        # per-instance telemetry object.
        crew_telemetry = getattr(crew, "_telemetry", None)
        disable_target = crew_telemetry if crew_telemetry is not None else Telemetry
        with scoped_telemetry_disable(disable_target):
            response = crew.kickoff()
        return f"### Task Output ###\n{response}"

    def _build_crew(
        self,
        config: Dict[str, Any],
        llm_config: List[Dict],
        topic: str,
        *,
        tools_dict: Optional[Dict[str, Any]] = None,
        agent_callback = None,
        task_callback = None,
        cli_config: Optional[Dict[str, Any]] = None,
    ):
        """Build a configured CrewAI ``Crew`` from YAML config.

        Shared by the sync ``run`` (``crew.kickoff()``) and the async ``arun``
        (``crew.kickoff_async()``) so both entry points construct agents/tasks
        identically — the only difference is which kickoff variant is awaited.
        """
        roles = config.get('roles') or {}
        if not roles:
            raise ValueError(
                "framework=crewai: no agents defined under 'roles:' (or 'agents:'). "
                "Define at least one agent in the YAML."
            )

        # Import CrewAI only when needed (availability already validated at CLI entry)
        from crewai import Agent, Task, Crew
        from crewai.telemetry import Telemetry

        # Suppress crewai.cli.config logger (scoped to when CrewAI is actually used)
        logging.getLogger('crewai.cli.config').setLevel(logging.ERROR)

        # Disable CrewAI telemetry while constructing agents/tasks/crew. The
        # class-level fallback is locked + reference counted, so concurrent
        # runs cannot corrupt the Telemetry class during this window.
        with scoped_telemetry_disable(Telemetry):
                from ._config_builder import build_agent_specs

                agents = {}
                tasks = []
                tasks_dict = {}

                # Single canonical YAML -> spec conversion (shared across adapters).
                # Honour per-agent tool_timeout budgets via the resolver threaded
                # from the generator through cli_config.
                agent_tool_wrap_resolver = (cli_config or {}).get("_agent_tool_wrap_resolver")
                specs = build_agent_specs(
                    config, topic, tools_dict, self._format_template,
                    agent_tool_wrap_resolver=agent_tool_wrap_resolver,
                )

                # Create agents from the normalized specs
                for spec in specs:
                    details = spec.extras

                    # Surface any extended YAML fields this backend silently drops
                    warn_unsupported_fields(self, details)

                    # crewai.LLM keeps the model name; a bare SDK client would be
                    # ignored and CrewAI would fall back to its default model.
                    llm = self._crewai_llm(details.get('llm'), llm_config)
                    fc_spec = details.get('function_calling_llm')
                    function_calling_llm = (
                        self._crewai_llm(fc_spec, llm_config) if fc_spec else None
                    )

                    # Create CrewAI agent with full feature set
                    agent = Agent(
                        role=spec.role,
                        goal=spec.goal,
                        backstory=spec.backstory,
                        tools=spec.tools,
                        allow_delegation=details.get('allow_delegation', False),
                        llm=llm,
                        function_calling_llm=function_calling_llm,
                        max_iter=details.get('max_iter') or 15,
                        max_rpm=details.get('max_rpm') or None,
                        max_execution_time=details.get('max_execution_time') or None,
                        verbose=details.get('verbose', True),
                        cache=details.get('cache', True),
                        system_template=details.get('system_template') or None,
                        prompt_template=details.get('prompt_template') or None,
                        response_template=details.get('response_template') or None,
                    )

                    # Set agent callback if provided
                    if agent_callback:
                        agent.step_callback = agent_callback

                    agents[spec.key] = agent

                    # Create tasks for the agent
                    for task_spec in spec.tasks:
                        task_details = task_spec.extras

                        task = Task(
                            description=task_spec.description,
                            expected_output=task_spec.expected_output,
                            agent=agent,
                            tools=task_spec.tools,
                            async_execution=task_details.get('async_execution', False),
                            context=[],
                            config=task_details.get('config', {}),
                            output_json=task_details.get('output_json'),
                            output_pydantic=task_details.get('output_pydantic'),
                            output_file=task_details.get('output_file', ""),
                            callback=task_details.get('callback'),
                            human_input=task_details.get('human_input', False),
                            create_directory=task_details.get('create_directory', False)
                        )

                        # Set task callback if provided
                        if task_callback:
                            task.callback = task_callback

                        tasks.append(task)
                        if task_spec.name in tasks_dict:
                            raise ValueError(
                                f"Duplicate CrewAI task name: {task_spec.name!r}. "
                                "Task names must be unique across roles so context "
                                "wiring resolves to the correct task."
                            )
                        tasks_dict[task_spec.name] = task

                # Set up task contexts
                for details in roles.values():
                    for task_name, task_details in details.get('tasks', {}).items():
                        task = tasks_dict[task_name]
                        context_tasks = [tasks_dict[ctx] for ctx in task_details.get('context', [])
                                       if ctx in tasks_dict]
                        task.context = context_tasks

                # Create the crew (kickoff is driven by run/arun so the same
                # crew can be executed synchronously or asynchronously).
                # Honour the top-level keys CrewAI supports natively instead of
                # silently dropping them.
                crew_kwargs = {
                    "agents": list(agents.values()),
                    "tasks": tasks,
                    "verbose": config.get('verbose', True),
                }
                if config.get('memory'):
                    crew_kwargs["memory"] = True
                if config.get('process') == 'hierarchical':
                    from crewai import Process
                    crew_kwargs["process"] = Process.hierarchical
                    crew_kwargs["manager_llm"] = self._crewai_llm(config.get('manager_llm'), llm_config)
                if config.get('planning'):
                    crew_kwargs["planning"] = True
                    crew_kwargs["planning_llm"] = self._crewai_llm(config.get('planning_llm'), llm_config)
                for key in ("max_rpm", "output_log_file", "embedder"):
                    if config.get(key):
                        crew_kwargs[key] = config[key]
                crew = Crew(**crew_kwargs)

                logger.debug("Final Crew Configuration:")
                logger.debug(f"Agents: {crew.agents}")
                logger.debug(f"Tasks: {crew.tasks}")

                return crew

    async def arun(
        self,
        config: Dict[str, Any],
        llm_config: List[Dict],
        topic: str,
        *,
        tools_dict: Optional[Dict[str, Any]] = None,
        agent_callback = None,
        task_callback = None,
        cli_config: Optional[Dict[str, Any]] = None,
    ) -> str:
        """Run CrewAI natively async via ``crew.kickoff_async()``.

        Avoids pinning a bounded-pool worker thread for the whole run (the base
        ``arun`` fallback). If the installed crewai is too old to expose
        ``kickoff_async``, transparently delegate to the base thread-offload
        path so behaviour degrades instead of breaking.
        """
        from crewai import Crew
        from crewai.telemetry import Telemetry

        # Decide the async path *before* constructing the Crew. kickoff_async is
        # a method on the Crew class, so this capability check is construction
        # -free — the fallback then builds exactly one Crew (inside run()),
        # never two.
        if not callable(getattr(Crew, "kickoff_async", None)):
            logger.debug(
                "Installed crewai lacks Crew.kickoff_async(); falling back to "
                "the bounded thread-offload path for arun."
            )
            return await self._thread_offload_run(
                config, llm_config, topic,
                tools_dict=tools_dict,
                agent_callback=agent_callback,
                task_callback=task_callback,
                cli_config=cli_config,
            )

        crew = self._build_crew(
            config, llm_config, topic,
            tools_dict=tools_dict,
            agent_callback=agent_callback,
            task_callback=task_callback,
            cli_config=cli_config,
        )

        crew_telemetry = getattr(crew, "_telemetry", None)
        disable_target = crew_telemetry if crew_telemetry is not None else Telemetry
        with scoped_telemetry_disable(disable_target):
            response = await crew.kickoff_async()
        return f"### Task Output ###\n{response}"
    
