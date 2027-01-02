import os
import time
import json
import logging
import collections
import contextlib
import contextvars
import threading
from praisonaiagents._logging import get_logger
from typing import Any, Deque, Dict, Literal, Optional, List, Tuple, Callable, Union, overload
from ..main import display_error, TaskOutput
from ..agent.agent import Agent
from ..agent.durable import RepeatKeys
from ..llm.model_providers import DEFAULT_MODEL
from ..task.task import Task
from ..process.process import Process, find_branches, task_choices
from .protocols import SpawnAnnounceProtocol, SpawnedSubAgent, SubAgentCompletionEvent
from ..bus.bus import EventBus
from ..bus.event import EventType, Event
import asyncio
import uuid
from enum import Enum

# Import token tracking
try:
    from ..telemetry.token_collector import get_token_collector
except ImportError:
    get_token_collector = None

from .._run_lock import ensure_run_lock

# Task status constants
class TaskStatus(Enum):
    """Enumeration for task status values to ensure consistency"""
    COMPLETED = "completed"
    IN_PROGRESS = "in progress"
    NOT_STARTED = "not started"
    FAILED = "failed"
    UNKNOWN = "unknown"

# Set up logger
logger = get_logger(__name__)


# Request authorisation + fail-closed bind guard are shared with Agent.launch
# so the single-agent and multi-agent serving paths cannot drift apart.
from ..agent.launch_security import (
    launch_auth_token as _launch_auth_token,
    authorise_launch_request as _authorise_launch_request,
    resolve_launch_host as _resolve_launch_host,
)


# Agent server registry for thread-safe server management.
# The registry class + its process-wide singleton live in agent/server_registry.py
# so Agent.launch() and PraisonAIAgents.launch() share ONE registry per port
# (one FastAPI app, one uvicorn server, one route table) instead of two disjoint
# ones that could double-bind a port or hide each other's endpoints.
from ..agent.server_registry import _AgentServerRegistry, _server_registry  # noqa: F401

def encode_file_to_base64(file_path: str) -> str:
    """Base64-encode a file."""
    import base64
    with open(file_path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")

def process_video(video_path: str, seconds_per_frame=2):
    """Split video into frames (base64-encoded)."""
    import cv2
    import base64
    base64_frames = []
    video = cv2.VideoCapture(video_path)
    total_frames = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = video.get(cv2.CAP_PROP_FPS)
    frames_to_skip = int(fps * seconds_per_frame)
    curr_frame = 0
    while curr_frame < total_frames:
        video.set(cv2.CAP_PROP_POS_FRAMES, curr_frame)
        success, frame = video.read()
        if not success:
            break
        _, buffer = cv2.imencode(".jpg", frame)
        base64_frames.append(base64.b64encode(buffer).decode("utf-8"))
        curr_frame += frames_to_skip
    video.release()
    return base64_frames

def get_multimodal_message(text_prompt: str, images: list) -> list:
    """
    Build multimodal message content for LLM with text and images.
    
    DRY helper - replaces duplicate _get_multimodal_message in aexecute_task/execute_task.
    
    Args:
        text_prompt: The text content of the message
        images: List of image paths (local or URL)
        
    Returns:
        List of content items for multimodal LLM message
    """
    content = [{"type": "text", "text": text_prompt}]
    
    for img in images:
        # If local file path for a valid image
        if os.path.exists(img):
            ext = os.path.splitext(img)[1].lower()
            # If it's a .mp4, convert to frames
            if ext == ".mp4":
                frames = process_video(img, seconds_per_frame=1)
                content.append({"type": "text", "text": "These are frames from the video."})
                for f in frames:
                    content.append({
                        "type": "image_url",
                        "image_url": {"url": f"data:image/jpg;base64,{f}"}
                    })
            else:
                encoded = encode_file_to_base64(img)
                content.append({
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:image/{ext.lstrip('.')};base64,{encoded}"
                    }
                })
        else:
            # Treat as a remote URL
            content.append({
                "type": "image_url",
                "image_url": {"url": img}
            })
    return content

def _prepare_task_prompt(task, task_description, context_text=None):
    """
    Prepare task prompt with context and memory (DRY helper).
    """
    # Build task prompt - only use "User Input/Topic" format if there's actual content
    if context_text and context_text.strip():
        task_prompt = f"""
User Input/Topic: {context_text}

Task: {task_description}
Expected Output: {task.expected_output}

IMPORTANT: Your response must be about the user's input/topic above. Incorporate it into your task."""
    else:
        task_prompt = f"""
You need to do the following task: {task_description}.
Expected Output: {task.expected_output}."""

    # Add memory context if available
    if task.memory:
        try:
            # Use cache-optimized context if available for better prompt caching
            if hasattr(task.memory, 'build_cache_optimized_context'):
                try:
                    cache_result = task.memory.build_cache_optimized_context(
                        task_descr=task.description,
                        include_cache_boundary=False  # Don't include boundary for agent task context
                    )
                    memory_context = cache_result.get('stable_prefix', '')
                except Exception as e:
                    # Fall back to standard context building
                    logger.debug(f"Cache-optimized context failed for task '{task.description or task.id}', falling back to standard: {e}")
                    memory_context = task.memory.build_context_for_task(task.description)
            else:
                memory_context = task.memory.build_context_for_task(task.description)
            if memory_context:
                # Log detailed memory context for debugging
                logger.debug(f"Memory context for task '{task.description}': {memory_context}")
                # Include actual memory content without verbose headers (essential for AI agent functionality)
                task_prompt += f"\n\n{memory_context}"
        except Exception as e:
            logger.error(f"Error getting memory context: {e}")

    task_prompt += "\nPlease provide only the final result of your work. Do not add any conversation or extra explanation."
    return task_prompt

def _execute_with_agent_sync(executor_agent, task_prompt, task, tools, stream=None, task_description=None):
    """
    Execute task with agent synchronously (DRY helper).

    ``task_description`` is the description with its variables filled in.
    """
    if task.images:
        return executor_agent.chat(
            get_multimodal_message(task_prompt, task.images),
            tools=tools,
            output_json=task.output_json,
            output_pydantic=task.output_pydantic,
            stream=stream,
            task_name=task.name,
            task_description=task_description or task.description,
            task_id=task.id
        )
    else:
        return executor_agent.chat(
            task_prompt,
            tools=tools,
            output_json=task.output_json,
            output_pydantic=task.output_pydantic,
            stream=stream,
            task_name=task.name,
            task_description=task_description or task.description,
            task_id=task.id
        )

async def _execute_with_agent_async(executor_agent, task_prompt, task, tools, stream=None, task_description=None):
    """
    Execute task with agent asynchronously (DRY helper).
    """
    if task.images:
        return await executor_agent.achat(
            get_multimodal_message(task_prompt, task.images),
            tools=tools,
            output_json=task.output_json,
            output_pydantic=task.output_pydantic,
            stream=stream,
            task_name=task.name,
            task_description=task_description or task.description,
            task_id=task.id
        )
    else:
        return await executor_agent.achat(
            task_prompt,
            tools=tools,
            output_json=task.output_json,
            output_pydantic=task.output_pydantic,
            stream=stream,
            task_name=task.name,
            task_description=task_description or task.description,
            task_id=task.id
        )


def _build_handler_context(agents_instance, task):
    """Build a lightweight context object for a Task.handler / should_run callable.

    Mirrors the WorkflowContext shape used by the Workflow engine so a handler
    written for either engine behaves identically.
    """
    variables = dict(getattr(agents_instance, 'variables', None) or {})
    task_vars = getattr(task, 'variables', None)
    if task_vars:
        variables.update(task_vars)
    try:
        from ..workflows.workflows import WorkflowContext
        return WorkflowContext(
            input=variables.get('input', ''),
            current_step=getattr(task, 'name', '') or '',
            variables=variables,
        )
    except Exception:
        return {'variables': variables, 'current_step': getattr(task, 'name', '')}


def _task_retry_limit(team, task):
    """An omitted task budget inherits the team's; explicit zero stays zero."""
    if getattr(task, "_inherit_team_retries", False):
        return getattr(team, "_inherited_task_retry_limit", getattr(team, "max_retries", 3))
    return getattr(task, "max_retries", getattr(team, "max_retries", 3))


def _task_has_custom_handler(task):
    """A handler-only task has no agent/agent_config but does have a handler."""
    return (
        getattr(task, 'handler', None) is not None
        and getattr(task, 'agent', None) is None
        and getattr(task, 'agent_config', None) is None
    )


_MISSING_TASK_VARIABLE = object()


def _requires_task_output_review(task):
    return bool(getattr(task, "_guardrail_fn", None) or getattr(task, "human_input", False))


def _publish_task_variable(team, task, output):
    """Expose the task result to dependent tasks and their conditions."""
    name = getattr(task, "output_variable", None)
    if not name:
        return
    if getattr(team, "variables", None) is None:
        team.variables = {}
    active = getattr(team, "_task_variable_publications", None)
    if active is None or active[0] is not team.variables:
        active = team._task_variable_publications = (team.variables, {})
    publications = active[1]
    current = team.variables.get(name, _MISSING_TASK_VARIABLE)
    previous, published = publications.get(name, (current, current))
    publications[name] = (previous if current is published else current, output.raw)
    team.variables[name] = output.raw


def _reparse_structured_output(agents_instance, task, task_id, task_output, raw_text):
    """Populate json_dict / pydantic on task_output from raw_text according to task schema.

    Returns:
        tuple: (json_parse_error, pydantic_parse_error)
    """
    cleaned = raw_text
    if task.output_json or task.output_pydantic:
        try:
            cleaned = agents_instance.clean_json_output(raw_text)
        except Exception as e:
            logger.warning(f"Warning: Could not clean output of task {task_id}: {e}")

    json_parse_error = None
    pydantic_parse_error = None

    if task.output_json:
        try:
            parsed = json.loads(cleaned)
            # Enforce the schema when output_json is a Pydantic model.
            if hasattr(task.output_json, "model_validate"):
                parsed = task.output_json.model_validate(parsed).model_dump(mode="json")
            if not isinstance(parsed, dict):
                raise TypeError("Task JSON output must be an object")
            task_output.json_dict = parsed
            task_output.output_format = "JSON"
        except Exception as e:
            json_parse_error = e
            logger.warning(f"Warning: Could not parse output of task {task_id} as JSON: {e}")
            logger.debug(f"Output that failed JSON parsing: {raw_text}")

    if task.output_pydantic:
        try:
            parsed = json.loads(cleaned)
            if hasattr(task.output_pydantic, "model_validate"):
                pyd_obj = task.output_pydantic.model_validate(parsed)
            else:
                pyd_obj = task.output_pydantic(**parsed)
            task_output.pydantic = pyd_obj
            task_output.output_format = "Pydantic"
        except Exception as e:
            pydantic_parse_error = e
            schema_name = getattr(task.output_pydantic, "__name__", str(task.output_pydantic))
            logger.warning(
                f"Warning: Could not parse output of task {task_id} as Pydantic Model "
                f"({schema_name}): {e}"
            )
            logger.debug(f"Output that failed Pydantic parsing: {raw_text}")

    return json_parse_error, pydantic_parse_error


def _finalize_task_handler_result(agents_instance, task, result):
    """Build the TaskOutput/TaskResult from a handler's return value.

    Shared by the sync and async handler executors so both paths store the same
    output shape and expose ``output_variable`` identically.
    """
    from .protocols import TaskResult

    raw = getattr(result, 'output', result)
    if raw is None:
        raw = ""
    raw = str(raw)

    task_output = TaskOutput(
        description=task.description or (getattr(task, 'name', '') or ''),
        summary=(task.description or getattr(task, 'name', '') or '')[:10],
        raw=raw,
        agent=getattr(task, 'name', '') or 'handler',
        output_format="RAW",
    )
    task.result = task_output

    if not _requires_task_output_review(task):
        _publish_task_variable(agents_instance, task, task_output)

    task.status = "completed"
    return TaskResult(task_output=task_output, success=True)


def _resolve_coroutine_sync(coro):
    """Run a coroutine to completion from a synchronous context.

    ``astart`` dispatches sync-marked tasks through the sync ``run_task`` path
    (in an executor), so an ``async def`` handler still lands here. Rather than
    stringifying the coroutine, drive it to completion via the shared bridge,
    which copies contextvars and surfaces the coroutine's errors unchanged.
    """
    from ..utils.async_bridge import run_coroutine_from_any_context

    return run_coroutine_from_any_context(coro, timeout=None)


_TERMINAL_ATTEMPT = object()


@contextlib.contextmanager
def _attempt_tool_check():
    """Yield a check for whether a turn started in this block ran a tool."""
    from ..agent.chat_mixin import _record_turns

    with _record_turns() as turns:
        yield lambda: any(turn["tools"] for turn in turns)


def _may_start_turn_again(error) -> bool:
    """Whether a turn that ran no tool may be retried after the ``error`` it kept.

    Only an error known to be permanent, or one after which the provider may
    already have acted, stops the retries.
    """
    from ..llm.error_classifier import (
        ErrorCategory, _classify_by_type_and_code, classify_error, is_replay_unsafe_chain,
    )

    # LLMResponseError only wraps the provider error in text.
    cause = error if hasattr(error, "is_retryable") else error.__cause__ or error
    retryable = getattr(cause, "is_retryable", None)
    if retryable is None:
        # classify_error also says PERMANENT for an error it does not know.
        retryable = (
            classify_error(cause) not in (ErrorCategory.AUTH, ErrorCategory.INVALID_REQUEST)
            and _classify_by_type_and_code(cause) is not ErrorCategory.PERMANENT
        )
    return retryable and not is_replay_unsafe_chain(error)


class _TaskStopped(Exception):
    """Internal control-flow signal raised when a failed task stops the team."""

    def __init__(self, task_id, task_name: str, cause: Optional[BaseException] = None):
        super().__init__(f"Task '{task_name}' failed with on_error='stop'")
        self.task_id = task_id
        self.task_name = task_name
        self.cause = cause


def _execute_task_handler(agents_instance, task_id):
    """Execute a Task.handler and store the result as the task output.

    Returns a TaskResult, mirroring _process_task_result so the sync/async
    execute paths can short-circuit before requiring an agent. Coroutine
    handlers are resolved here too, since ``astart`` runs sync-marked tasks
    through this synchronous path.
    """
    import asyncio
    from ..agent.chat_mixin import _start_handler

    task = agents_instance.tasks[task_id]
    context = _build_handler_context(agents_instance, task)
    with agents_instance._track_task_history(getattr(task, "agent", None)):
        result = _start_handler(task.handler, context)
        if asyncio.iscoroutine(result):
            result = _resolve_coroutine_sync(result)
    return _finalize_task_handler_result(agents_instance, task, result)


async def _aexecute_task_handler(agents_instance, task_id):
    """Async variant of _execute_task_handler that awaits coroutine handlers.

    Mirrors the Workflow engine's async path, which awaits handlers returning a
    coroutine so an ``async def`` handler runs instead of being stringified.
    """
    import asyncio
    from ..agent.chat_mixin import _start_handler

    task = agents_instance.tasks[task_id]
    context = _build_handler_context(agents_instance, task)
    with agents_instance._track_task_history(getattr(task, "agent", None)):
        result = _start_handler(task.handler, context)
        if asyncio.iscoroutine(result):
            result = await result
    return _finalize_task_handler_result(agents_instance, task, result)


def _record_skipped_task(agents_instance, task):
    """Record a stable, empty result for a task gated out by should_run.

    Without this the task would be marked completed with no ``task.result``,
    which makes ``start``/``astart`` fall through to returning the full results
    dict when the skipped task is the final one, and leaves callers unable to
    tell a skip from a genuine empty run.
    """
    task_output = TaskOutput(
        description=task.description or (getattr(task, 'name', '') or ''),
        summary=(task.description or getattr(task, 'name', '') or '')[:10],
        raw="",
        agent=getattr(task, 'name', '') or 'skipped',
        output_format="RAW",
    )
    task.result = task_output
    task.status = "completed"


def _trace_task_begin(agents_instance, task):
    """Emit ``task_start``; returns a span for ``_trace_task_end`` (None when off)."""
    from ..trace.context_events import get_context_emitter
    emitter = get_context_emitter()
    if not emitter._enabled:
        return None
    from ..workflows.diagram import task_node_id
    node_id = task_node_id(agents_instance.tasks, task)
    agent = getattr(getattr(task, "agent", None), "name", None)
    emitter.task_start(
        getattr(task, "name", None), getattr(task, "description", None),
        agent=agent, node_id=node_id,
    )
    return emitter, node_id, agent, time.perf_counter()


def _trace_task_end(span, task, status):
    """Emit ``task_end`` (completed / failed / skipped) for a ``_trace_task_begin`` span."""
    if span is None:
        return
    emitter, node_id, agent, started = span
    result = getattr(task, "result", None)
    emitter.task_end(
        getattr(task, "name", None),
        status,
        retries=getattr(task, "retry_count", 0) or 0,
        duration_ms=(time.perf_counter() - started) * 1000,
        output=getattr(result, "raw", None) if result is not None else None,
        agent=agent,
        node_id=node_id,
    )


def _task_should_skip(agents_instance, task):
    """Return True when a task's should_run gate evaluates falsy.

    Mirrors the Workflow engine's should_run behaviour so conditional tasks are
    honoured under PraisonAIAgents/AgentTeam as well. Coroutine results from an
    ``async def`` gate are resolved to completion here; the async path uses
    ``_atask_should_skip`` to await them natively.
    """
    should_run = getattr(task, 'should_run', None)
    if should_run is None:
        return False
    try:
        import asyncio
        context = _build_handler_context(agents_instance, task)
        result = should_run(context)
        if asyncio.iscoroutine(result):
            # astart runs sync-marked tasks through this sync gate; resolve the
            # coroutine rather than dropping it so async gates are still honoured.
            result = _resolve_coroutine_sync(result)
        return not result
    except Exception as e:
        logger.error(f"should_run failed for task {getattr(task, 'name', task)}: {e}")
        return False


async def _atask_should_skip(agents_instance, task):
    """Async variant of _task_should_skip that awaits coroutine gates."""
    import asyncio

    should_run = getattr(task, 'should_run', None)
    if should_run is None:
        return False
    try:
        context = _build_handler_context(agents_instance, task)
        result = should_run(context)
        if asyncio.iscoroutine(result):
            result = await result
        return not result
    except Exception as e:
        logger.error(f"should_run failed for task {getattr(task, 'name', task)}: {e}")
        return False


def _build_execution_context(agents_instance, task_id, skip_memory_init=False):
    """
    Build unified execution context for task execution (DRY helper).
    Eliminates duplication between sync/async execution paths.

    Args:
        skip_memory_init: When True, skip the synchronous ``initialize_memory()``
            call. The async path (``aexecute_task``) already attempts
            ``initialize_memory_async()`` beforehand, so this avoids blocking the
            event loop on a synchronous ``Memory()`` construction (and a
            duplicate backend attempt) if that async init failed.
    """
    from .protocols import ExecutionContext
    
    task = agents_instance.tasks[task_id]
    
    # Initialize memory before task execution. The async path (aexecute_task)
    # already attempts initialize_memory_async() and passes skip_memory_init=True
    # so we never block the event loop on a synchronous Memory() construction.
    if not task.memory and not skip_memory_init:
        task.memory = task.initialize_memory()

    executor_agent = task.agent
    
    # Create agent from agent_config if provided and no agent assigned
    if executor_agent is None and getattr(task, 'agent_config', None):
        executor_agent = agents_instance._create_agent_from_config(task.agent_config)
        executor_agent._made_by_team = True  # its whole history comes from the team's runs
        task.agent = executor_agent
        agents_instance._join_batch_item(executor_agent)
    
    # Validate executor agent exists
    if executor_agent is None:
        raise ValueError(
            f"Task {task_id} has no assigned agent. "
            "Set task.agent or provide task.agent_config before execution."
        )
    
    # Set current agent for token tracking.
    # Prefer the real LLM instance (executor_agent.llm is always a model-name
    # string, so it never exposes set_current_agent/last_token_metrics).
    llm = getattr(executor_agent, 'llm_instance', None)
    if llm is None:
        llm = getattr(executor_agent, 'llm', None)
    if llm and hasattr(llm, 'set_current_agent'):
        # Pass the agent's stable per-instance id so token usage is aggregated
        # by identity, not by (collidable) display name.
        agent_scope_id = getattr(executor_agent, '_approval_scope_id', None)
        llm.set_current_agent(executor_agent.display_name, agent_id=agent_scope_id)

    # Place the agent's tools BEFORE snapshotting them. This snapshot is passed
    # to chat() as an explicit `tools=`, which wins over `agent.tools` -- so if
    # the sandbox attaches later (inside chat()), the model is handed the
    # pre-attach list and every tool runs on the host while a sandbox sits
    # provisioned and unused. Silent, and worse than it sounds: in
    # start_for_each() row 1 got local tools and row 2 got the bridged set,
    # because row 1's chat() mutated agent.tools in time for row 2's snapshot.
    if executor_agent is not None and getattr(executor_agent, "tools_run_on", None) is not None:
        from ..agent.tools_placement import ensure_tools_placed

        ensure_tools_placed(executor_agent)
    getattr(executor_agent, "_ensure_skills_ready", lambda: None)()  # adds the skill tools

    # Ensure tools are available from both task and agent (create copy to avoid mutation)
    tools = list(task.tools or [])
    if executor_agent and executor_agent.tools:
        tools.extend(executor_agent.tools)

    # Substitute variables in task description if provided
    task_description = task.description
    variables = getattr(task, 'variables', None) or getattr(agents_instance, 'variables', None) or {}
    for key, value in variables.items():
        task_description = task_description.replace(f"{{{{{key}}}}}", str(value))

    # Build context first to include in task prompt
    context_text = ""
    # Inter-task context / validation feedback assembled by the workflow process
    # engine (Process._build_task_context) is stored on the task; fold it in so
    # downstream/retried tasks actually see upstream output and rejection reasons.
    context_builder = getattr(task, '_execution_context_builder', None)
    if context_builder is not None:
        task._execution_context = context_builder(task)
        task._execution_context_builder = None
    elif getattr(task, 'validation_feedback', None):
        # Fresh guardrail/reviewer feedback set after the builder was consumed
        # (any retry), or with no Process builder at all (sequential /
        # hierarchical): fold the rejection reason into this attempt's prompt so
        # the retry is not an identical re-ask (#6353). Kept local so it never
        # leaks into later runs of the task.
        fb = task.validation_feedback
        context_text = f"Previous attempt failed validation with reason: {fb.get('validation_response')}"
        if fb.get('rejected_output'):
            context_text += f"\nRejected output: {fb['rejected_output']}"
        context_text += "\nPlease try again, addressing this feedback."
        task.validation_feedback = None
    extra_context = getattr(task, '_execution_context', None)
    if extra_context:
        context_text = f"{context_text}\n\n{extra_context}" if context_text else extra_context
        # NOTE: We intentionally do NOT clear _execution_context here. Task
        # retries (guardrail/completion failures) re-enter this helper via the
        # run_task/arun_task retry loops, and clearing would strip the upstream
        # output + validation feedback the retry needs. The Process engine owns
        # this field's lifecycle: it rebuilds it for each workflow step and resets
        # every task's _execution_context to None before selecting the next task.
    if task.context:
        context_results = []  # Collect contexts then de-duplicate
        for context_item in task.context:
            result = getattr(context_item, "result", None)
            if extra_context and result and f"\n{context_item.name}: {result.raw}" in extra_context:
                continue  # the workflow process already added this output
            # Use the centralized helper function
            context_str = process_task_context(context_item, agents_instance.verbose, agents_instance.user_id)
            # Only add non-empty context strings
            if context_str and context_str.strip():
                context_results.append(context_str)
        
        # Join unique context results with proper formatting
        unique_contexts = list(dict.fromkeys(context_results))  # Remove duplicates
        if agents_instance.verbose >= 3:
            logger.info(f"Task {task_id} context items: {len(unique_contexts)}")
            for i, ctx in enumerate(unique_contexts):
                logger.debug(f"Context {i+1}: {ctx[:100]}...")
        context_separator = '\n\n'
        joined_contexts = context_separator.join(unique_contexts)
        if context_text and joined_contexts:
            context_text = context_text + context_separator + joined_contexts
        elif joined_contexts:
            context_text = joined_contexts
    
    # Build task prompt using DRY helper
    task_prompt = _prepare_task_prompt(task, task_description, context_text)

    if agents_instance.verbose >= 2:
        logger.info(f"Executing task {task_id}: {task_description} using {executor_agent.display_name}")
    logger.debug(f"Starting execution of task {task_id} with prompt:\n{task_prompt}")

    return ExecutionContext(
        task_id=task_id,
        task=task,
        executor_agent=executor_agent,
        tools=tools,
        task_description=task_description,
        context_text=context_text,
        task_prompt=task_prompt,
        llm=llm,
        verbose=agents_instance.verbose,
        stream=agents_instance.stream,
        user_id=agents_instance.user_id
    )


def _process_task_result(agents_instance, context, agent_output):
    """
    Process task execution result (DRY helper).
    Eliminates duplication in result processing between sync/async paths.
    """
    from .protocols import TaskResult
    
    task = context.task
    task_id = context.task_id
    executor_agent = context.executor_agent
    llm = context.llm
    from ..agent.chat_mixin import _emptied, _last_turn, _raise_if_cut, _turn_counters, _turn_error
    turns = (_turn_counters.get() or ((),))[-1]  # empty for a custom agent
    _raise_if_cut(turns, executor_agent, agent_output)
    task._last_agent_error = None if agent_output is not None else (
        _turn_error(turns, executor_agent) if turns else getattr(executor_agent, "_last_error", None)
    )
    
    # Agent.chat returns a model instance when output_pydantic is set; the
    # task pipeline below (TaskOutput.raw, memory, JSON parsing) is string
    # based, so serialise once and re-validate from JSON (#6353).
    if agent_output is not None and not isinstance(agent_output, str):
        if hasattr(agent_output, "model_dump_json"):
            agent_output = agent_output.model_dump_json()
        else:
            try:
                agent_output = json.dumps(agent_output)
            except (TypeError, ValueError):
                agent_output = str(agent_output)

    # An answer that the agent's guardrail emptied is a result, not missing output.
    task._guardrail_emptied = _emptied(_last_turn(turns, executor_agent), agent_output)
    if agent_output or task._guardrail_emptied:
        # Task.execute_callback stores the answer, once the guardrail and any
        # reviewer have settled its text.
        task_output = TaskOutput(
            description=task.description,
            summary=task.description[:10],
            raw=agent_output,
            agent=executor_agent.display_name,
            output_format="RAW"
        )
        
        # Add token metrics if available
        if llm and hasattr(llm, 'last_token_metrics'):
            # The turn's own, if known: forks of an agent use one llm at the same time.
            token_metrics = (_last_turn(turns, executor_agent) or {}).get("token_metrics") or llm.last_token_metrics
            if token_metrics:
                task_output.token_metrics = token_metrics

        json_parse_error, pydantic_parse_error = _reparse_structured_output(
            agents_instance, task, task_id, task_output, agent_output
        )

        task.result = task_output

        if not _requires_task_output_review(task):
            _publish_task_variable(agents_instance, task, task_output)

        # Fail-closed: when structured output was requested but not produced,
        # the task did not fulfil its contract. Surface it as a failed result so
        # callers relying on TaskResult.success (and the retry loop, which uses
        # completion_checker) do not treat freeform prose as a success.
        if task.output_pydantic and task_output.pydantic is None:
            schema_name = getattr(task.output_pydantic, "__name__", str(task.output_pydantic))
            detail = f" ({pydantic_parse_error})" if pydantic_parse_error is not None else ""
            return TaskResult(
                task_output=task_output,
                success=False,
                error=f"Structured output validation failed for {schema_name}: could not parse agent output as the requested Pydantic model.{detail}",
            )
        if task.output_json and task_output.json_dict is None:
            detail = f" ({json_parse_error})" if json_parse_error is not None else ""
            return TaskResult(
                task_output=task_output,
                success=False,
                error=f"Structured output validation failed: could not parse agent output as JSON.{detail}",
            )

        return TaskResult(task_output=task_output, success=True)
    else:
        task.status = "failed"
        return TaskResult(task_output=None, success=False, error="Agent did not produce any output.")

def process_task_context(context_item, verbose=0, user_id=None):
    """
    Process a single context item for task execution.
    This helper function avoids code duplication between async and sync execution methods.
    Args:
        context_item: The context item to process (can be string, list, task object, or dict)
        verbose: Verbosity level for logging
        user_id: User ID for database queries
        
    Returns:
        str: Formatted context string for this item
    """
    if isinstance(context_item, str):
        return f"Input Content:\n{context_item}"
    elif isinstance(context_item, list):
        return f"Input Content: {' '.join(str(x) for x in context_item)}"
    elif hasattr(context_item, 'result'):  # Task object
        # Ensure the previous task is completed before including its result
        task_status = getattr(context_item, 'status', None)
        task_name = context_item.name if context_item.name else context_item.description
        
        if context_item.result and task_status == TaskStatus.COMPLETED.value:
            # Log detailed result for debugging
            logger.debug(f"Previous task '{task_name}' result: {context_item.result.raw}")
            # Return actual result content without verbose label (essential for task chaining)
            return context_item.result.raw
        elif task_status == TaskStatus.COMPLETED.value and not context_item.result:
            return ""  # No result to include
        else:
            return ""  # Task not completed, no context to include
    elif isinstance(context_item, dict) and ("vector_store" in context_item or "embedding_db_config" in context_item):
        from ..knowledge.knowledge import Knowledge
        try:
            # Handle both string and dict configs - support both vector_store and embedding_db_config keys for backward compatibility
            cfg = context_item.get("vector_store") or context_item.get("embedding_db_config")
            if isinstance(cfg, str):
                cfg = json.loads(cfg)
            
            knowledge = Knowledge(config={"vector_store": cfg}, verbose=verbose)
            
            # Only use user_id as filter
            db_results = knowledge.search(
                context_item.get("query", ""),  # Use query from context if available
                user_id=user_id if user_id else None
            )
            
            # Log knowledge results for debugging (always available for troubleshooting)
            logger.debug(f"Knowledge search results ({len(db_results)} items): {str(db_results)}")
            
            # Return actual content without verbose "[DB Context]:" prefix
            return str(db_results)
        except Exception as e:
            # Log error for debugging (always available for troubleshooting)
            logger.debug(f"Vector DB Error: {e}")
            
            # Return empty string to avoid exposing error details in AI prompts
            # Error details are preserved in debug logs for troubleshooting
            return ""
    else:
        return str(context_item)  # Fallback for unknown types

class AgentTeam(SpawnAnnounceProtocol):
    """
    Multi-agent coordinator that manages and delegates work to multiple agents.
    
    AgentTeam orchestrates the execution of tasks across multiple Agent instances,
    supporting sequential, parallel, and hierarchical execution patterns.
    
    Example:
        from praisonaiagents import Agent, AgentTeam, Task
        
        researcher = Agent(role="Researcher", instructions="Research topics")
        writer = Agent(role="Writer", instructions="Write content")
        
        task1 = Task(description="Research AI trends", agent=researcher)
        task2 = Task(description="Write article", agent=writer)
        
        team = AgentTeam(
            agents=[researcher, writer],
            tasks=[task1, task2],
            process="sequential"
        )
        result = team.start()
    
    Note:
        The class was renamed from `AgentManager` to `AgentTeam` in v1.0.
        `AgentManager` and `Agents` remain as silent aliases for backward compatibility.
    """

    @staticmethod
    def _adapt_single_agent_execution_config(execution, multi_agent_cls):
        """Accept the single-agent ``ExecutionConfig`` on a team, loudly.

        ``ExecutionConfig`` is exported at the package top level;
        ``MultiAgentExecutionConfig`` is not, so ``AgentTeam(execution=
        ExecutionConfig(max_iter=99))`` is an easy and natural mistake. It used
        to be resolved against the wrong class and silently discarded whole.

        Shared fields are carried over (``max_iter``; ``max_retry_limit`` ->
        ``max_retries``) and a ``UserWarning`` names the right class and lists
        any settings that have no team-level counterpart. A shared field is only
        carried when the caller actually changed it, so the team keeps its own
        defaults for anything left untouched (``ExecutionConfig.max_retry_limit``
        defaults to 2, but the team default ``max_retries`` is 5 — an
        ``ExecutionConfig(max_iter=99)`` must not silently drop team retries).
        """
        if execution is None or multi_agent_cls is None:
            return execution
        if isinstance(execution, multi_agent_cls):
            return execution
        try:
            from ..config.feature_configs import ExecutionConfig
        except ImportError:
            return execution
        if not isinstance(execution, ExecutionConfig):
            return execution

        import warnings
        from dataclasses import fields as _dc_fields

        defaults = ExecutionConfig()
        shared = {"max_iter", "max_retry_limit"}

        def _is_set(name):
            # A user object with an exotic __eq__ must not blow up the warning
            # path; treat an uncomparable value as explicitly set.
            try:
                return getattr(execution, name) != getattr(defaults, name)
            except Exception:
                return True

        # Only carry a shared field when the caller changed it; otherwise let
        # the team config keep its own (different) default.
        carried = {}
        if _is_set("max_iter"):
            carried["max_iter"] = execution.max_iter
        if _is_set("max_retry_limit"):
            carried["max_retries"] = execution.max_retry_limit

        dropped = sorted(
            f.name for f in _dc_fields(execution)
            if f.name not in shared and _is_set(f.name)
        )
        message = (
            "AgentTeam(execution=...) expects MultiAgentExecutionConfig, not the "
            "single-agent ExecutionConfig. max_iter and max_retry_limit were "
            "carried over; pass MultiAgentExecutionConfig(max_iter=..., "
            "max_retries=...) at the team level and ExecutionConfig(...) to the "
            "individual Agent(...) instances."
        )
        if dropped:
            message += (
                " These settings have no team-level counterpart and were "
                f"ignored: {', '.join(dropped)}."
            )
        warnings.warn(message, UserWarning, stacklevel=3)
        return multi_agent_cls(**carried)

    def __init__(
        self,
        agents,
        tasks=None,
        process="sequential",
        manager_llm=None,
        name: Optional[str] = None,
        variables: Optional[Dict[str, Any]] = None,
        llm: Optional[str] = None,  # Deprecated alias for model=
        model: Optional[str] = None,  # Default model for members that did not name one
        # Consolidated feature params (agent-centric API)
        memory: Optional[Any] = False,  # Union[bool, MultiAgentMemoryConfig]
        planning: Optional[Any] = False,  # Union[bool, MultiAgentPlanningConfig]
        context: Optional[Any] = False,  # Union[bool, ManagerConfig, ContextManager]
        output: Optional[Any] = None,  # Union[str, MultiAgentOutputConfig]
        execution: Optional[Any] = None,  # Union[str, MultiAgentExecutionConfig]
        hooks: Optional[Any] = None,  # MultiAgentHooksConfig
        # Additional consolidated params for feature parity with Agent
        autonomy: Optional[Any] = None,  # Union[bool, AutonomyConfig] - agent autonomy
        knowledge: Optional[Any] = None,  # Union[bool, List[str], KnowledgeConfig] - RAG
        guardrails: Optional[Any] = None,  # Union[bool, Callable, GuardrailConfig] - validation
        web: Optional[Any] = None,  # Union[bool, WebConfig] - web search/fetch
        reflection: Optional[Any] = None,  # Union[bool, ReflectionConfig] - self-reflection
        caching: Optional[Any] = None,  # Union[bool, CachingConfig] - caching
        learn: Optional[Any] = None,  # Union[bool, LearnConfig] - continuous learning
        # Union[str, ComputeProviderProtocol] - where every agent's shell/file
        # tools run: "docker", "e2b", "modal", "daytona", "flyio", "tenki",
        # "local", "subprocess", "sandlock", "ssh", "novita". The team shares
        # ONE sandbox and one working directory, so files written by one agent
        # are visible to the others. Orchestration and thinking stay local.
        # Pass a configured provider instance to customise resources.
        tools_run_on: Optional[Any] = None,
        # Accepted only to fail with a useful message -- see resolve_placement.
        run_on: Optional[Any] = None,
        manager_model: Optional[str] = None,  # Same as manager_llm=, named like model=
    ):
        """
        Initialize AgentManager with consolidated feature parameters.
        
        Args:
            agents: List of Agent instances
            tasks: Optional list of Task instances (auto-generated from agents if None)
            process: Execution process type ("sequential", "workflow", "hierarchical").
                For parallel fan-out, set async_execution=True on individual Task
                objects within a "workflow" or "sequential" process.
            manager_llm: Model name or LLM configuration dictionary for the hierarchical
                manager only. Member model settings are controlled by model=/llm=.
            manager_model: Same as manager_llm=. Passing both raises TypeError.
            llm: Deprecated alias for model=. Passing both raises TypeError.
            model: Default model for members that did not name one themselves.
                An agent constructed with its own llm=/model=/auth= keeps it.
            name: Name for this agent collection
            variables: Global variables for substitution
            memory: Memory configuration (bool | MultiAgentMemoryConfig)
            planning: Planning configuration (bool | MultiAgentPlanningConfig)
            context: Context management (bool | ManagerConfig | ContextManager)
            output: Output configuration (str | MultiAgentOutputConfig)
            execution: Execution configuration (str | MultiAgentExecutionConfig)
            hooks: Hooks configuration (MultiAgentHooksConfig)
            autonomy: Autonomy configuration (bool | AutonomyConfig)
            knowledge: Knowledge/RAG configuration (bool | List[str] | KnowledgeConfig)
            guardrails: Guardrails configuration (bool | Callable | GuardrailConfig)
            web: Web search/fetch configuration (bool | WebConfig)
            reflection: Self-reflection configuration (bool | ReflectionConfig)
            learn: Continuous learning configuration (bool | LearnConfig)
        """
        # Store new params for propagation to agents
        self._learn = learn
        # model= is the canonical name; llm= is the deprecated alias. Passing
        # both is refused rather than silently resolved (see resolve_model_alias).
        # The resolved value is the default model for the members: applied to
        # every agent that never named a model of its own; an agent that did
        # keeps it. Same rule AgentFlow uses for the agents it builds.
        # Must UNWRAP, not just alias-resolve: this value is pushed into every
        # member via _apply_default_llm, and a member holding an LLMConfig fails
        # inside chat() with "'LLMConfig' object has no attribute 'lower'".
        from ..utils.model_alias import resolve_model_name
        self.llm = resolve_model_name(llm, model, type(self).__name__)
        if llm is not None and model is None:
            from ..utils import warn_deprecated_param
            warn_deprecated_param(
                "llm", since="1.0.0", removal="2.0.0", stacklevel=3,
                alternative="use 'model' instead. Example: AgentTeam(agents=[...], model='gpt-6-luna')")
        if manager_llm is not None and manager_model is not None:
            raise TypeError(f"{type(self).__name__}() received both manager_llm= and manager_model=; "
                            "they are the same parameter. Pass only manager_model=.")
        manager_llm = manager_model if manager_model is not None else manager_llm
        if self.llm:
            for _member in (agents.values() if isinstance(agents, dict) else (agents or [])):
                _apply = getattr(_member, "_apply_default_llm", None)
                if callable(_apply):
                    _apply(self.llm)
        self._autonomy = autonomy
        self._knowledge = knowledge
        self._guardrails = guardrails
        self._web = web
        self._reflection = reflection
        self._caching = caching
        # Warn about params that are accepted for API symmetry with Agent but are
        # not yet applied at the team level, so a truthy value stops being a silent
        # no-op. Pass these to individual Agent(...) instances instead.
        _unwired = {
            "guardrails": guardrails, "web": web, "reflection": reflection,
            "caching": caching, "learn": learn, "knowledge": knowledge,
        }
        _set = [k for k, v in _unwired.items() if v]
        if _set:
            logger.warning(
                f"AgentTeam received {_set} but does not yet apply them at the team "
                "level; pass these to individual Agent(...) instances instead."
            )
        # ─────────────────────────────────────────────────────────────────────
        # Extract values from consolidated params using UNIFIED CANONICAL resolver
        # Precedence: Instance > Config > Dict > Array > String > Bool > Default
        # ─────────────────────────────────────────────────────────────────────
        
        # Import canonical resolver and presets
        from ..config.param_resolver import resolve, ArrayMode
        from ..config.presets import (
            MULTI_AGENT_OUTPUT_PRESETS, MULTI_AGENT_EXECUTION_PRESETS,
            MEMORY_PRESETS, MEMORY_URL_SCHEMES,
        )
        
        # Import config classes for type checking
        try:
            from ..config.feature_configs import (
                MultiAgentMemoryConfig, MultiAgentPlanningConfig,
                MultiAgentOutputConfig, MultiAgentExecutionConfig,
                MultiAgentHooksConfig
            )
        except ImportError:
            MultiAgentMemoryConfig = None
            MultiAgentPlanningConfig = None
            MultiAgentOutputConfig = None
            MultiAgentExecutionConfig = None
            MultiAgentHooksConfig = None
        
        # ─────────────────────────────────────────────────────────────────────
        # Resolve OUTPUT param using canonical resolver
        # Supports: None, str preset, list [preset, overrides], Config, dict
        # ─────────────────────────────────────────────────────────────────────
        _output_config = resolve(
            value=output,
            param_name="output",
            config_class=MultiAgentOutputConfig,
            presets=MULTI_AGENT_OUTPUT_PRESETS,
            array_mode=ArrayMode.PRESET_OVERRIDE,
            default=MultiAgentOutputConfig() if MultiAgentOutputConfig else None,
        )
        if _output_config and hasattr(_output_config, 'verbose'):
            _verbose = _output_config.verbose
            _stream = _output_config.stream
        else:
            _verbose = 0
            _stream = False
        
        # ─────────────────────────────────────────────────────────────────────
        # Resolve EXECUTION param using canonical resolver
        # Supports: None, str preset, list [preset, overrides], Config, dict
        # ─────────────────────────────────────────────────────────────────────
        # The top-level-exported ``ExecutionConfig`` is the *single-agent* class;
        # this container's own class is ``MultiAgentExecutionConfig``. Passing
        # the exported one used to be resolved against the wrong class and
        # dropped whole - including ``max_iter``, which both classes define -
        # with no error and no warning. Adapt the shared fields and say so.
        execution = self._adapt_single_agent_execution_config(
            execution, MultiAgentExecutionConfig
        )
        _exec_config = resolve(
            value=execution,
            param_name="execution",
            config_class=MultiAgentExecutionConfig,
            presets=MULTI_AGENT_EXECUTION_PRESETS,
            array_mode=ArrayMode.PRESET_OVERRIDE,
            default=MultiAgentExecutionConfig() if MultiAgentExecutionConfig else None,
        )
        if _exec_config and hasattr(_exec_config, 'max_iter'):
            _max_iter = _exec_config.max_iter
            _max_retries = _exec_config.max_retries
        else:
            _max_iter = 10
            _max_retries = 5
        
        # ─────────────────────────────────────────────────────────────────────
        # Resolve HOOKS param using canonical resolver
        # Supports: None, list, Config, dict
        # ─────────────────────────────────────────────────────────────────────
        _hooks_config = resolve(
            value=hooks,
            param_name="hooks",
            config_class=MultiAgentHooksConfig,
            array_mode=ArrayMode.PASSTHROUGH,
            default=None,
        )
        if _hooks_config and hasattr(_hooks_config, 'completion_checker'):
            _completion_checker = _hooks_config.completion_checker
            _on_task_start = _hooks_config.on_task_start
            _on_task_complete = _hooks_config.on_task_complete
        else:
            _completion_checker = None
            _on_task_start = None
            _on_task_complete = None
        
        # ─────────────────────────────────────────────────────────────────────
        # Resolve MEMORY param using canonical resolver
        # Supports: None, bool, str preset/URL, list, Config, dict, Instance
        # ─────────────────────────────────────────────────────────────────────
        _memory_config_resolved = resolve(
            value=memory,
            param_name="memory",
            config_class=MultiAgentMemoryConfig,
            presets=MEMORY_PRESETS,
            url_schemes=MEMORY_URL_SCHEMES,
            instance_check=lambda v: hasattr(v, 'database_url'),
            array_mode=ArrayMode.SINGLE_OR_LIST,
            default=None,
        )
        
        # Extract values from resolved memory config
        _user_id, _user_named = "praison", False
        _memory_config = None
        _embedder = None
        if _memory_config_resolved is not None:
            if hasattr(_memory_config_resolved, 'database_url'):
                # db() instance - pass through
                _memory_config = {"db_instance": _memory_config_resolved}
            elif MultiAgentMemoryConfig and isinstance(_memory_config_resolved, MultiAgentMemoryConfig):
                _user_named = bool(_memory_config_resolved.user_id)
                _user_id = _memory_config_resolved.user_id or "praison"
                _memory_config = _memory_config_resolved.config
                _embedder = _memory_config_resolved.embedder
            elif isinstance(_memory_config_resolved, dict):
                # Dict from preset resolution
                _memory_config = _memory_config_resolved
        
        # ─────────────────────────────────────────────────────────────────────
        # Resolve PLANNING param using canonical resolver
        # Supports: None, bool, str LLM, list, Config, dict
        # ─────────────────────────────────────────────────────────────────────
        _planning_config = resolve(
            value=planning,
            param_name="planning",
            config_class=MultiAgentPlanningConfig,
            string_mode="llm_model",
            array_mode=ArrayMode.PRESET_OVERRIDE,
            default=None,
        )
        
        # Extract values from resolved planning config
        _planning_llm = DEFAULT_MODEL
        _auto_approve_plan = False
        _planning_tools = None
        _planning_reasoning = False
        if _planning_config is not None:
            if MultiAgentPlanningConfig and isinstance(_planning_config, MultiAgentPlanningConfig):
                _planning_llm = _planning_config.llm or DEFAULT_MODEL
                _auto_approve_plan = _planning_config.auto_approve
                _planning_tools = _planning_config.tools
                _planning_reasoning = _planning_config.reasoning
        
        # ─────────────────────────────────────────────────────────────────────
        # Memory dependency check
        # ─────────────────────────────────────────────────────────────────────
        if memory:
            try:
                from ..memory.memory import Memory
            except ImportError:
                raise ImportError(
                    "Memory features requested but memory dependencies not installed. "
                    "Please install with: pip install \"praisonaiagents[memory]\""
                )

        # Validate the tasks container before anything iterates it.
        if isinstance(tasks, str):
            raise TypeError(
                "AgentTeam.tasks must be a list of Task instances, not str. "
                "Wrap the description in Task(description=...) or pass tasks=None "
                "to auto-generate tasks from agents."
            )
        if tasks is not None and not isinstance(tasks, (list, tuple)):
            raise TypeError(
                f"AgentTeam.tasks must be a list of Task instances, not {type(tasks).__name__}"
            )

        if not agents:
            # Handler-only tasks (task.handler with no agent) don't need an agent,
            # mirroring the Workflow engine. Allow a team built solely from them.
            has_handler_only_task = any(
                _task_has_custom_handler(t) for t in (tasks or [])
            )
            # An empty team is legitimate for the spawn-announce pattern:
            # AgentTeam.spawn_sub_agent and SpawnAnnounceProtocol are exported
            # public API, and their documented use is a team created with no
            # agents that spawns them dynamically at runtime. Refusing to
            # construct one made that shipped feature unusable. The mistake
            # this guard exists to catch -- forgetting to pass agents -- is
            # still caught loudly by _require_runnable_agents() before any
            # work starts.
            self._constructed_without_agents = not has_handler_only_task
        
        # ─────────────────────────────────────────────────────────────────────
        # Core initialization
        # ─────────────────────────────────────────────────────────────────────
        self.run_id = str(uuid.uuid4())
        self.user_id = _user_id
        self.max_iter = _max_iter

        # Pass user_id and autonomy to each agent
        self._user_named = _user_named
        for agent in agents:
            own_user_id = None
            # Once the agent or its team named a user, it never searches knowledge without one.
            if hasattr(agent, "_team_named_user"):  # a member of another class may not have it
                agent._team_named_user = _user_named
                own_user_id = agent._own_user_id
            # A user named by the team wins; its default does not replace a user the agent named.
            agent.user_id = self.user_id if _user_named else own_user_id or self.user_id
            # Propagate autonomy config to agents that don't already have it
            if self._autonomy is not None and self._autonomy is not False:
                if not agent.autonomy_enabled:
                    retained_hooks = getattr(agent, "_verification_hooks", None)
                    agent._init_autonomy(self._autonomy)
                    if retained_hooks:
                        # Keep agent hooks first and run each shared instance once.
                        hooks_by_identity = {
                            id(hook): hook
                            for hook in (*retained_hooks, *agent._verification_hooks)
                        }
                        agent._verification_hooks = list(hooks_by_identity.values())

        self.agents: List[Agent] = agents
        self.tasks: Dict[int, Task] = {}
        if _max_retries < 0:
            raise ValueError("max_retries must be non-negative")
        if _max_retries < 3:
            import warnings
            warnings.warn(
                "Team max_retries below 3 is now honored instead of clamped to 3.",
                DeprecationWarning, stacklevel=2,
            )
        self.completion_checker = _completion_checker if _completion_checker else self.default_completion_checker
        self.task_id_counter = 0
        # Last task that a workflow ran, or last user-supplied task id of a hierarchical
        # run, so the return path never surfaces the synthetic manager_task's output.
        self._last_real_task_id = None
        self._task_id_lock = threading.Lock()  # Thread-safe task ID assignment
        self._team_stopped = False
        self._stop_error: Optional[BaseException] = None  # why, if it was a task's error
        self._graceful_after_stop: set[int] = set()
        self._task_forks = {}  # task id -> its own fork of an Agent shared in the batch
        self._state_lock = threading.Lock()  # Thread-safe state mutations
        self.verbose = _verbose
        self.max_retries = _max_retries
        # The public team-config default is 5, but untouched tasks historically
        # execute at most 3 attempts. A max_iter-only config must not add calls.
        # Default-valued dataclasses have no constructor provenance; preserve
        # their legacy count. A dictionary key or named preset explicitly
        # selects a budget, including a preset-plus-override list.
        execution_parts = execution if isinstance(execution, list) else [execution]
        retry_key_supplied = any(
            (isinstance(part, dict) and "max_retries" in part)
            or (isinstance(part, str) and "max_retries" in MULTI_AGENT_EXECUTION_PRESETS.get(part, {}))
            for part in execution_parts
        )
        published_default = MultiAgentExecutionConfig.max_retries if MultiAgentExecutionConfig else 5
        self._inherited_task_retry_limit = (
            _max_retries if retry_key_supplied or _max_retries != published_default else 3
        )
        _VALID_PROCESSES = {"workflow", "sequential", "hierarchical"}
        if process not in _VALID_PROCESSES:
            raise ValueError(
                f"Unknown process type {process!r}. Valid values are: "
                f"{sorted(_VALID_PROCESSES)}. Note: parallel fan-out is achieved "
                f"by setting async_execution=True on individual Task objects within "
                f"a 'workflow' or 'sequential' process, not via process=\"parallel\"."
            )
        self.process = process
        self.stream = _stream
        self.name = name
        # Remote execution: one shared sandbox for every agent on this team.
        from ..agent.placement import resolve_placement

        resolve_placement(
            "AgentTeam", run_on=run_on, tools_run_on=tools_run_on,
            supports_run_on=False,
        )
        self.tools_run_on = tools_run_on
        # Kept readable rather than removed. `team.run_on` used to exist, and
        # code doing getattr(team, "run_on", None) for introspection or
        # serialisation would otherwise start raising AttributeError. None is
        # the honest value: a team orchestrates locally, so nothing about it
        # runs wholly on a managed runtime.
        self.run_on = None

        # Callbacks for workflow execution
        self.on_task_start = _on_task_start
        self.on_task_complete = _on_task_complete
        self.variables = variables if variables else {}
        
        # Spawn-announce pattern support
        self._spawned_agents: Dict[str, SpawnedSubAgent] = {}
        self._completion_callbacks: Dict[str, Callable[[SubAgentCompletionEvent], Any]] = {}
        # Bounded so long-lived teams don't retain every sub-agent result forever
        self._completion_events: Deque[SubAgentCompletionEvent] = collections.deque(maxlen=1000)
        self._event_bus: Optional[EventBus] = None
        self._spawn_lock = threading.RLock()  # Thread-safe spawn operations (reentrant)
        # Strong references to fire-and-forget async spawn tasks. The event loop
        # keeps only a weak reference to tasks from asyncio.create_task(), so
        # without this a running sub-agent task can be garbage-collected mid-run.
        self._bg_spawn_tasks: set = set()
        self._team_id = str(uuid.uuid4())  # Unique team identifier
        # Aggregate stream emitter (lazy). Fans in member agents' per-step
        # StreamEventEmitter events, tagging each with the emitting agent's id,
        # so a single consumer can attribute activity to a specific team member.
        self.__stream_emitter = None
        self.__stream_fanin_wired = False
        
        # Check for manager_llm in environment variable if not provided
        self.manager_llm = manager_llm or os.getenv('OPENAI_MODEL_NAME', DEFAULT_MODEL)
        
        # Set logger level based on verbose
        if _verbose >= 5:
            logger.setLevel(10)  # DEBUG
        elif _verbose >= 3:
            logger.setLevel(20)  # INFO
        else:
            logger.setLevel(30)  # WARNING

        # Also set third-party loggers to WARNING
        import logging as _logging
        get_logger('chromadb').setLevel(_logging.WARNING)
        get_logger('openai').setLevel(_logging.WARNING)
        get_logger('httpx').setLevel(_logging.WARNING)
        get_logger('httpcore').setLevel(_logging.WARNING)

        if self.verbose:
            manager_model_name = (
                self.manager_llm.get("model") if isinstance(self.manager_llm, dict) else self.manager_llm
            )
            logger.info("Using model %s for manager", manager_model_name)
        
        # If no tasks provided, generate them from agents
        if tasks is None:
            tasks = []
            for agent in self.agents:
                task = agent.generate_task()
                tasks.append(task)
            logger.info(f"Auto-generated {len(tasks)} tasks from agents")
        else:
            if isinstance(tasks, (str, bytes)):
                raise TypeError(
                    "tasks must be a sequence of Task instances, not "
                    f"{type(tasks).__name__}. Pass tasks=None to auto-generate from "
                    "agents, or tasks=[Task(...)]."
                )
            try:
                tasks = list(tasks)
            except TypeError:
                raise TypeError(
                    f"tasks must be a sequence of Task instances, got {type(tasks).__name__}"
                )
            if not tasks:
                raise ValueError("If tasks are provided, at least one task must be present")
            for i, item in enumerate(tasks):
                if not isinstance(item, Task):
                    raise TypeError(
                        f"tasks[{i}] must be a Task instance, got {type(item).__name__}"
                    )
            logger.info(f"Using {len(tasks)} provided tasks")
        
        # Sequential runs tasks in list order, so order it by depends_on/context.
        # Workflow/hierarchical keep their order (start task, feedback loops).
        if process == "sequential":
            tasks = self._order_tasks_by_dependencies(tasks)

        # Add tasks and set their status
        for task in tasks:
            self.add_task(task)
            task.status = "not started"
            task.result = None  # of a run in another team
            
        # Set up sequential flow if needed
        if len(tasks) > 1 and (process == "sequential" or all(task.next_tasks == [] for task in tasks)):
            # Inferred workflow edges route by name. Leave explicitly routed
            # workflows alone so unnamed graph nodes keep their IDs and labels.
            if process == "workflow":
                used_names = {task.name for task in tasks if task.name}
                first_by_name = {}
                for task in tasks:
                    if task.name and first_by_name.setdefault(task.name, task) is not task:
                        # A shared name would lead back to the first task, again and again.
                        base, number = task.name, 2
                        while f"{base} ({number})" in used_names:
                            number += 1
                        task.name = f"{base} ({number})"
                        used_names.add(task.name)
                        logger.warning(
                            "process='workflow' runs tasks by name, and two of its tasks are named "
                            "%r. The later one is now %r. Give each task its own name.", base, task.name,
                        )
                    if not task.name:
                        name = f"task_{task.id}"
                        while name in used_names:
                            name += "_"
                        task.name = name
                        used_names.add(name)

            pairs, branches = self._workflow_pairs(tasks) if process == "workflow" else (zip(tasks, tasks[1:]), {})

            # Only infer edges the user did not declare and stay idempotent
            # when the same Task objects are passed to another team.
            for prev, nxt in pairs:
                # Navigation: process="workflow" follows next_tasks, so link
                # every task that declared none; keep user routing as-is.
                inferred = not prev.next_tasks
                if inferred:
                    prev.next_tasks = [nxt.name]
                elif nxt.name not in prev.next_tasks:
                    continue
                # Context: keep a user-set context, and leave adjacent
                # async_execution tasks independent so they run in parallel.
                # The task after a branch waits for it and gets its result.
                if prev.async_execution and nxt.async_execution and prev.name not in branches:
                    if inferred and not nxt.context:
                        # Navigation only: the workflow process must not turn
                        # this inferred link into a previous_tasks dependency.
                        nxt._navigation_only_prev = prev.name
                    continue
                if not nxt.context:
                    nxt.context = [prev]
            logger.info("Set up sequential flow with automatic context passing")
        
        self._state = {}
        
        # Context management
        self._context_param = context
        self._context_manager = None
        self._context_manager_initialized = False
        
        # Planning mode
        self.planning = planning
        self.planning_llm = _planning_llm
        self.auto_approve_plan = _auto_approve_plan
        self.planning_tools = _planning_tools
        self.planning_reasoning = _planning_reasoning
        self._current_plan = None
        self._todo_list = None
        self._planning_agent = None
        
        # Memory system
        self.shared_memory = None
        if memory:
            try:
                from ..memory.memory import Memory
                
                mem_cfg = _memory_config
                if not mem_cfg:
                    mem_cfg = next((t.config.get('memory_config') for t in tasks if hasattr(t, 'config') and t.config), None)
                if not mem_cfg:
                    from ..paths import get_project_data_dir
                    _pd = str(get_project_data_dir())
                    mem_cfg = {
                        "provider": "rag",
                        "use_embedding": True,
                        "storage": {
                            "type": "sqlite",
                            "path": f"{_pd}/memory.db"
                        },
                        "rag_db_path": f"{_pd}/chroma_db"
                    }
                if _embedder:
                    if isinstance(_embedder, dict):
                        mem_cfg = mem_cfg or {}
                        mem_cfg["embedder"] = _embedder
                    else:
                        mem_cfg = mem_cfg or {}
                        mem_cfg["embedder_function"] = _embedder

                if mem_cfg:
                    self.shared_memory = Memory(config=mem_cfg, verbose=_verbose)
                    if _verbose >= 5:
                        logger.info("Initialized shared memory for Agents")
            except Exception as e:
                logger.error(f"Failed to initialize shared memory: {e}")
        
        if self.shared_memory:
            for task in tasks:
                    task.memory = self.shared_memory
                    logger.info(f"Assigned shared memory to task {task.id}")

        # Telemetry
        try:
            from ..telemetry import get_telemetry
            self._telemetry = get_telemetry()
        except (ImportError, AttributeError):
            self._telemetry = None

    @property
    def stream_emitter(self):
        """Aggregate ``StreamEventEmitter`` fanning in member agents' events.

        Lazily created on first access. On creation it registers a forwarding
        callback on each member agent's own ``stream_emitter`` so per-step
        events (tool calls, text/reasoning deltas, retries, errors) surface on a
        single team-level emitter, each tagged with the emitting agent's
        ``agent_id``. This gives a single attach point (e.g. the CLI
        ``--output stream-json`` bridge) parity with single-agent runs.

        Zero-overhead when unused: nothing is wired unless this property is
        accessed, and forwarding only tags ``agent_id`` when the source event
        did not already carry one.
        """
        if self.__stream_emitter is None:
            try:
                from ..streaming.events import StreamEventEmitter
            except ImportError:
                return None
            self.__stream_emitter = StreamEventEmitter()
        if not self.__stream_fanin_wired:
            self._wire_stream_fanin()
        return self.__stream_emitter

    def _wire_stream_fanin(self):
        """Forward each member agent's stream events onto the team emitter.

        Best-effort and idempotent: an agent whose emitter is unavailable is
        skipped, and a forwarding callback is attached at most once per team.
        """
        team_emitter = self.__stream_emitter
        if team_emitter is None:
            return
        self.__stream_fanin_wired = True
        for agent in self.agents:
            member_emitter = getattr(agent, "stream_emitter", None)
            if member_emitter is None or not hasattr(member_emitter, "add_callback"):
                continue
            agent_id = getattr(agent, "agent_id", None) or getattr(agent, "display_name", None)
            member_emitter.add_callback(self._make_fanin_callback(team_emitter, agent_id))

    @staticmethod
    def _make_fanin_callback(team_emitter, agent_id):
        """Build a callback that re-emits an event on the team emitter."""
        def _forward(event):
            try:
                if agent_id is not None and getattr(event, "agent_id", None) is None:
                    try:
                        event.agent_id = agent_id
                    except (AttributeError, TypeError):
                        pass
                team_emitter.emit(event)
            except Exception:
                logger.debug("AgentTeam stream fan-in forward failed", exc_info=True)
        return _forward

    def add_task(self, task):
        with self._task_id_lock:
            task_id = self.task_id_counter
            task.id = task_id
            self.tasks[task_id] = task
            self.task_id_counter += 1
            return task_id

    def _last_hierarchical_task_id(self):
        """Return the last user-supplied task id before hierarchical injection.

        The hierarchical process injects a synthetic ``manager_task`` that always
        lands last in the insertion-ordered ``self.tasks`` dict. Snapshotting the
        real task ids up front lets the return path surface the final delegated
        task's result instead of the Manager's own generic answer.

        A ``manager_task`` from a prior run of the same team can still be present
        in ``self.tasks`` (it is not removed after a run), so it is explicitly
        skipped here; otherwise a second ``.start()`` would return the previous
        run's Manager output instead of the final user-task result.
        """
        for task_id in reversed(self.tasks):
            task = self.tasks.get(task_id)
            if getattr(task, "_synthetic_manager_task", False) is True:
                continue
            return task_id
        return None

    def _final_task_id(self, tasks):
        """Id of the task whose result the team returns. A workflow that a choice ended uses the last in the list."""
        last_id = getattr(self, "_last_real_task_id", None)
        if last_id in tasks and not (self.process == "workflow" and Process._chooses(tasks[last_id])):
            return last_id
        return next(reversed(tasks), None)

    def clean_json_output(self, output: str) -> str:
        """Clean JSON output while preserving the legacy team method."""
        from ..main import clean_triple_backticks

        return clean_triple_backticks(output)

    @property
    def context_manager(self):
        """
        ContextManager instance for unified context management across all agents.
        
        Lazy initialized on first access when context=True or context=ManagerConfig.
        Returns None when context=False (zero overhead).
        
        For multi-agent scenarios, uses MultiAgentContextManager for per-agent isolation.
        """
        if self._context_manager_initialized:
            return self._context_manager
        
        # Initialize based on context param type
        if self._context_param is False or self._context_param is None:
            # Zero overhead - no context management
            self._context_manager = None
            self._context_manager_initialized = True
            return None
        
        # Lazy import to avoid overhead when not used
        try:
            from ..context import MultiAgentContextManager, ManagerConfig
        except ImportError:
            # Context module not available
            self._context_manager = None
            self._context_manager_initialized = True
            return None
        
        if self._context_param is True:
            # Enable with safe defaults for multi-agent
            self._context_manager = MultiAgentContextManager()
        elif isinstance(self._context_param, ManagerConfig):
            # Use provided config for all agents
            self._context_manager = MultiAgentContextManager(config=self._context_param)
        elif hasattr(self._context_param, 'get_agent_manager'):
            # Already a MultiAgentContextManager instance
            self._context_manager = self._context_param
        else:
            # Unknown type, disable
            self._context_manager = None
        
        self._context_manager_initialized = True
        return self._context_manager

    def default_completion_checker(self, task, agent_output):
        # Fail-closed for structured output: if a structured model was requested
        # but not produced, the task is NOT complete. Returning False here drives
        # the existing retry loop and, once retries are exhausted, leaves the task
        # in a "failed" state instead of silently succeeding with freeform prose.
        if task.output_json:
            return task.result is not None and task.result.json_dict is not None
        if task.output_pydantic:
            return task.result is not None and task.result.pydantic is not None
        return len(agent_output.strip()) > 0 or getattr(task, "_guardrail_emptied", False) is True

    async def aexecute_task(self, task_id):
        """Async version of execute_task method - now using DRY helpers"""
        if task_id not in self.tasks:
            display_error(f"Error: Task with ID {task_id} does not exist")
            return
        task = self.tasks[task_id]
        
        # Only import multimodal dependencies if task has images
        if task.images and task.status == "not started":
            try:
                import cv2  # noqa: F401 - availability check
                import base64  # noqa: F401 - availability check
                from moviepy import VideoFileClip  # noqa: F401 - availability check
            except ImportError as e:
                display_error(f"Error: Missing required dependencies for image/video processing: {e}")
                display_error("Please install with: pip install opencv-python moviepy")
                task.status = "failed"
                return None

        if task.status == "not started":
            task.status = "in progress"

        # Handler-only tasks (no agent/agent_config) run their custom callable
        # instead of an LLM, mirroring the Workflow engine. Await here so an
        # ``async def`` handler actually runs instead of being stringified.
        if _task_has_custom_handler(task):
            task_result = await _aexecute_task_handler(self, task_id)
            return task_result.task_output

        # Initialize memory asynchronously to avoid blocking the event loop on
        # synchronous Memory() construction. The shared helper's own
        # `if not task.memory:` guard makes this a safe no-op for the sync path.
        if not task.memory:
            await task.initialize_memory_async()

        # Build execution context using DRY helper. skip_memory_init=True prevents
        # the helper from falling back to the *synchronous* initialize_memory()
        # (which would block the event loop and duplicate a failed backend attempt)
        # when the async init above did not populate task.memory.
        pending = getattr(task.agent, '_skills_pending', None)
        if pending is not None and pending() is True:  # reads skill files, so not on the event loop
            await asyncio.to_thread(task.agent._ensure_skills_ready)
        context = _build_execution_context(self, task_id, skip_memory_init=True)
        if task_id in self._task_forks:  # see _run_async_batch; a retry keeps its fork
            if self._task_forks[task_id] is None:
                self._task_forks[task_id] = context.executor_agent._fork_history()
            context.executor_agent = self._task_forks[task_id]

        # Execute with agent using DRY helper. The permit from the
        # ConcurrencyRegistry (no-op when no limit is set) is keyed on the
        # resolved agent, so agent_config tasks are capped too, and it covers
        # only the agent call, so guardrails and callbacks run outside it.
        from ..agent.chat_mixin import _record_turns
        from ..agent.concurrency import get_concurrency_registry

        with _record_turns():
            async with get_concurrency_registry().throttle(context.executor_agent.name):
                with self._track_task_history(context.executor_agent):
                    agent_output = await _execute_with_agent_async(
                        context.executor_agent, context.task_prompt, context.task,
                        context.tools, stream=self.stream,
                        task_description=context.task_description
                    )

            # Process result using DRY helper
            task_result = _process_task_result(self, context, agent_output)
        if not task_result.success:
            task._last_error = RuntimeError(task_result.error)
        return task_result.task_output

    def _apply_human_review(self, task, task_id, task_output):
        """Ask a person to approve this task's OUTPUT before the next task uses it.

        Fills a real gap between the two things that already existed: the
        approval system gates a TOOL CALL, and guardrails validate
        automatically. Neither let an orchestrator say "a person must sign this
        off". Python parity target: CrewAI's ``Task(human_input=True)``.

        Reuses the approval backends rather than prompting directly, so this
        works wherever approvals already do -- console, callback, bot, UI --
        instead of hard-wiring input() and breaking every non-TTY caller.

        Returns:
            tuple: (task_output, should_retry)
        """
        if not getattr(task, "human_input", False):
            return task_output, False

        try:
            from ..approval import ApprovalRequest, get_approval_registry
        except ImportError:
            # Never silently skip a review a caller asked for: a task that was
            # supposed to be signed off and simply was not is the failure this
            # feature exists to prevent.
            raise RuntimeError(
                f"Task {task_id} sets human_input=True but praisonaiagents.approval "
                f"is unavailable, so the output cannot be reviewed. Install it, or "
                f"remove human_input."
            )

        backend = get_approval_registry().get_backend()
        prompt = task.human_review_prompt or (
            f"Approve the output of task {getattr(task, 'name', None) or task_id}?"
        )
        request = ApprovalRequest(
            tool_name=f"task_output:{getattr(task, 'name', None) or task_id}",
            arguments={"output": str(getattr(task_output, "raw", task_output))[:4000]},
            risk_level="high",
            agent_name=getattr(getattr(task, "agent", None), "name", None),
            context={"kind": "task_output_review", "prompt": prompt},
        )
        from ..trace.context_events import _approval_begin, _approval_end, get_context_emitter
        _approval = None
        if get_context_emitter()._enabled:
            from ..workflows.diagram import task_node_id
            _approval = _approval_begin(
                request, kind="task_output_review", node_id=task_node_id(self.tasks, task),
            )
        try:
            decision = backend.request_approval_sync(request)
        except BaseException as exc:
            _approval_end(_approval, error=exc)
            raise
        _approval_end(_approval, decision)

        if getattr(decision, "approved", False) is True:
            return task_output, False
        reason = getattr(decision, "reason", None) or "a reviewer rejected this output"
        # Reuse the slot the guardrail retry already fills, so the reviewer's
        # reason reaches the re-run's prompt through machinery that exists.
        # Must be the SAME shape the guardrail writes: Process._build_task_context
        # indexes feedback['validation_response'], so a bare string would raise
        # the moment the workflow engine consumed it.
        task.validation_feedback = {
            'validation_response': reason,
            'validated_task': getattr(task, 'name', None) or getattr(task, 'description', None),
            'rejected_output': str(getattr(task_output, 'raw', task_output)),
        }
        if task.retry_count >= _task_retry_limit(self, task):
            task.status = "failed"
            raise Exception(
                f"Task {task_id} was rejected by a reviewer after "
                f"{_task_retry_limit(self, task)} retries. Last reason: {reason}"
            )
        # Reported in task_errors if this was the last attempt; the next one clears it.
        task._last_error = RuntimeError(f"Task output was rejected by a reviewer: {reason}")
        task.retry_count += 1
        task.status = "in progress"
        return task_output, True

    def _apply_task_guardrail(self, task, task_id, task_output):
        """Validate the task result and signal whether the runner should retry."""
        if not task._guardrail_fn:
            return task_output, False

        original_output = task_output
        original_raw = task_output.raw
        processing_error = None
        try:
            guardrail_result = task._process_guardrail(task_output)
        except Exception as exc:
            processing_error = exc
            error = str(exc)
        else:
            error = None
            if not guardrail_result.success:
                error = guardrail_result.error or "Guardrail validation failed"
            else:
                result = guardrail_result.result
                if isinstance(result, TaskOutput):
                    task_output = result
                elif isinstance(result, str):
                    task_output.raw = result
                elif result is not None:
                    error = f"Guardrail returned {type(result).__name__}, expected text or a TaskOutput"

                if task_output is not original_output or task_output.raw != original_raw:
                    if task.output_json or task.output_pydantic:
                        task_output.json_dict = None
                        task_output.pydantic = None
                        task_output.output_format = "RAW"
                        json_error, pydantic_error = _reparse_structured_output(
                            self, task, task_id, task_output, task_output.raw
                        )
                        if task.output_pydantic and task_output.pydantic is None:
                            detail = pydantic_error or "no model instance was produced"
                            error = f"Guardrail-modified output failed Pydantic validation: {detail}"
                        elif task.output_json and task_output.json_dict is None:
                            detail = json_error or "no JSON result was produced"
                            error = f"Guardrail-modified output failed JSON validation: {detail}"

        if error is None:
            task.result = task_output
            logger.info("Task %s: Guardrail validation passed", task_id)
            return task_output, False

        task.validation_feedback = {
            "validation_response": error,
            "validated_task": task.name or task.description,
            "rejected_output": task_output.raw,
        }
        if task.retry_count >= _task_retry_limit(self, task):
            task.status = "failed"
            failure = "due to guardrail processing error" if processing_error else "guardrail validation"
            raise Exception(
                f"Task failed {failure} after {task.retry_count} retries. Last error: {error}"
            ) from processing_error

        # Reported in task_errors if this was the last attempt; the next one clears it.
        task._last_error = RuntimeError(f"Task guardrail validation failed: {error}")
        task.retry_count += 1
        task.status = "in progress"
        logger.warning("Task %s: Guardrail validation failed (retry %s): %s", task_id, task.retry_count, error)
        return task_output, True

    async def _aapply_task_guardrail(self, task, task_id, task_output):
        """Async wrapper for _apply_task_guardrail.

        A string/LLMGuardrail guardrail fires a *blocking* LLM call inside
        _apply_task_guardrail. Offload it to a thread so it does not stall the
        event loop (and every other task running concurrently under
        asyncio.gather in arun_all_tasks/astart), mirroring the executor-offload
        pattern used for synchronous memory calls in async_memory_mixin.
        """
        loop = asyncio.get_event_loop()
        # Preserve contextvars (trace emission, session context) across the
        # executor thread so a custom task guardrail sees the same contextual
        # state as the synchronous path, matching every other run_in_executor
        # call site in this module.
        from ..trace.context_events import copy_context_to_callable
        return await loop.run_in_executor(
            None,
            copy_context_to_callable(
                lambda: self._apply_task_guardrail(task, task_id, task_output)
            ),
        )

    async def _aapply_human_review(self, task, task_id, task_output):
        """Async wrapper for _apply_human_review.

        The approval backend's ``request_approval_sync`` blocks (console input,
        a bot round-trip, a UI wait). Offload it to a thread so the review does
        not stall the event loop and every other task running concurrently under
        asyncio.gather, mirroring _aapply_task_guardrail.
        """
        if not getattr(task, "human_input", False):
            return task_output, False
        loop = asyncio.get_event_loop()
        from ..trace.context_events import copy_context_to_callable
        return await loop.run_in_executor(
            None,
            copy_context_to_callable(
                lambda: self._apply_human_review(task, task_id, task_output)
            ),
        )

    def _run_task_start_hook(self, task, task_id):
        """Run the on_task_start hook and propagate global variables to the task.

        Shared by run_task (sync) and arun_task (async) so the lifecycle hooks
        and variable propagation stay consistent across both paths.
        """
        task._last_agent_error = None
        if self.on_task_start:
            try:
                self.on_task_start(task, task_id)
            except Exception as e:
                logger.error(f"Error in on_task_start callback: {e}")

        self._propagate_variables(task, task_id)

    def _propagate_variables(self, task, task_id):
        """Apply global variables to a task that has none of its own.

        Uses a shallow copy so a task mutating its variables doesn't leak back
        into the shared AgentTeam state. The copy is remembered so a later fresh
        ``start()`` can drop it (and re-propagate current values) without
        touching caller-defined ``Task.variables``.
        """
        if self.variables and not getattr(task, 'variables', None):
            task.variables = self.variables.copy()
            if not hasattr(self, "_propagated_variables"):
                self._propagated_variables = {}
            self._propagated_variables[task_id] = task.variables

    def _run_task_complete_hook(self, task, task_output):
        """Run the on_task_complete hook. Shared by run_task and arun_task."""
        if self.on_task_complete:
            try:
                self.on_task_complete(task, task_output)
            except Exception as e:
                logger.error(f"Error in on_task_complete callback: {e}")

    async def _arun_task_start_hook(self, task, task_id):
        """Async-aware on_task_start hook for arun_task.

        Awaits coroutine callbacks and offloads synchronous ones to the executor so
        a blocking hook can't stall the event loop. Falls back to the sync helper's
        variable propagation.
        """
        if self.on_task_start:
            try:
                if asyncio.iscoroutinefunction(self.on_task_start):
                    await self.on_task_start(task, task_id)
                else:
                    loop = asyncio.get_running_loop()
                    await loop.run_in_executor(None, self.on_task_start, task, task_id)
            except Exception as e:
                logger.error(f"Error in on_task_start callback: {e}")

        self._propagate_variables(task, task_id)

    async def _arun_task_complete_hook(self, task, task_output):
        """Async-aware on_task_complete hook for arun_task (see _arun_task_start_hook)."""
        if self.on_task_complete:
            try:
                if asyncio.iscoroutinefunction(self.on_task_complete):
                    await self.on_task_complete(task, task_output)
                else:
                    loop = asyncio.get_running_loop()
                    await loop.run_in_executor(None, self.on_task_complete, task, task_output)
            except Exception as e:
                logger.error(f"Error in on_task_complete callback: {e}")


    async def arun_task(self, task_id):
        """Async version of run_task method"""
        if task_id not in self.tasks:
            display_error(f"Error: Task with ID {task_id} does not exist")
            return
        task = self.tasks[task_id]
        if task.status == "completed":
            logger.info(f"Task with ID {task_id} is already completed")
            return

        if getattr(self, "_team_stopped", False) and task_id not in self._graceful_after_stop:
            return

        _span = _trace_task_begin(self, task)
        _status = "failed"
        try:
            if await self._arun_task_body(task_id, task) == "skipped":
                _status = "skipped"
            elif task.status == "completed":
                _status = "completed"
        finally:
            _trace_task_end(_span, task, _status)

    async def _arun_task_body(self, task_id, task):
        """Body of :meth:`arun_task`; returns ``"skipped"`` for a gated-out task."""
        # Call on_task_start callback and propagate variables (async-aware, mirrors run_task)
        await self._arun_task_start_hook(task, task_id)

        # Honour the should_run conditional gate (mirrors the Workflow engine).
        if await _atask_should_skip(self, task):
            logger.info(f"Task {task_id} skipped by should_run gate")
            _record_skipped_task(self, task)
            return "skipped"

        # A zero-retry task still gets its initial attempt.
        task_max = _task_retry_limit(self, task)
        attempt_limit = 1 if task_max == 0 else task_max
        retries = 0
        tool_keys = RepeatKeys()  # a tool call that a retry repeats keeps its idempotency key
        while task.status != "completed" and retries < attempt_limit:
            logger.debug(f"Attempt {retries+1} for task {task_id}")
            if task.status in ["not started", "in progress"]:
                with tool_keys.attempt():
                    task_output = await self._aattempt_execute_task(task_id, task)
                if task_output is _TERMINAL_ATTEMPT:
                    break
                if task_output and self.completion_checker(task, task_output.raw):
                    try:
                        # Apply guardrail validation using shared helper (offloaded to
                        # a thread so a blocking LLM guardrail does not stall the loop)
                        task_output, should_retry = await self._aapply_task_guardrail(task, task_id, task_output)
                        if not should_retry:
                            # A person reviews only what already passed the automatic
                            # checks, mirroring run_task. Without this an async task
                            # with human_input=True would release unreviewed output.
                            task_output, should_retry = await self._aapply_human_review(task, task_id, task_output)
                    except Exception as exc:
                        # An explicitly graceful task can end after validation
                        # exhaustion. The default exception contract is unchanged.
                        if task.status != "failed" or not self._should_continue_on_dep_failure(task_id):
                            raise
                        task._last_error = exc
                        break
                    if should_retry:
                        retries += 1
                        continue
                    
                    task.status = "completed"
                    task._last_error = None
                    if _requires_task_output_review(task):
                        _publish_task_variable(self, task, task_output)
                    # Run execute_callback for memory operations
                    try:
                        await task.execute_callback(task_output)
                    except Exception as e:
                        logger.error(f"Error executing memory callback for task {task_id}: {e}")
                        logger.exception(e)
                        # Respect task failure policies - re-raise if configured
                        if hasattr(task, 'fail_on_callback_error') and task.fail_on_callback_error:
                            raise
                        if hasattr(task, 'fail_on_memory_error') and task.fail_on_memory_error:
                            raise
                            
                    self.save_output_to_file(task, task_output)

                    # Call on_task_complete callback (async-aware, mirrors run_task)
                    await self._arun_task_complete_hook(task, task_output)

                    if self.verbose >= 1:
                        logger.info(f"Task {task_id} completed successfully.")
                else:
                    task.status = "in progress"
                    if retries + 1 < attempt_limit:
                        if self.verbose >= 1:
                            logger.info(f"Task {task_id} not completed, retrying")
                        delay = getattr(task, 'retry_delay', 1)
                        max_delay = getattr(task, 'max_retry_delay', 300)
                        await asyncio.sleep(min(delay * (2 ** retries), max_delay))
                    retries += 1
            else:
                if task.status == "failed":
                    logger.info("Task is failed, resetting to in-progress for another try...")
                    task.status = "in progress"
                else:
                    logger.info("Invalid Task status")
                    break

        if retries == attempt_limit and task.status != "completed":
            task.status = "failed"  # Set failed status to match sync behavior
            logger.info(f"Task {task_id} failed after {retries} attempts.")
        self._enforce_on_error(task_id, task)

    async def _run_async_batch(self, batch):
        """Run queued ``(task_id, coroutine)`` pairs at the same time.

        An Agent takes one turn at a time and shows each turn the ones before
        it. Tasks of this batch that share an Agent get a fork each, so they
        overlap and do not see each other's prompts. Their turns are added to
        the Agent's history afterwards, in task order. An Agent with a stored
        session, or a backend that keeps the conversation, still takes the
        turns itself, so its transcript stays in order.
        """
        by_agent = {}
        for task_id, _ in batch:
            agent = self.tasks[task_id].agent
            if hasattr(agent, "_fork_history") and not any(
                getattr(agent, name, None) for name in (
                    "_db", "_session_id", "_history_session_id", "auto_save", "backend", "_cli_backend", "_runtime_config")
            ):
                by_agent.setdefault(id(agent), (agent, []))[1].append(task_id)
        shared = []
        for agent, ids in by_agent.values():
            if len(ids) > 1:
                agent.agent_id  # made on first use: before the forks, so that they keep it
                shared.append((agent, ids, {id(m): m for m in agent.chat_history}))
        self._task_forks = {task_id: None for _, ids, _ in shared for task_id in ids}
        try:
            return await self._gather_with_isolation([coro for _, coro in batch])
        finally:
            forks, self._task_forks = self._task_forks, {}
            for agent, ids, known in shared:
                for fork in filter(None, map(forks.get, ids)):
                    with self._track_task_history(agent):
                        agent._adopt_fork(fork, known)

    async def _gather_with_isolation(self, coros):
        """Gather async tasks with exception isolation.

        Uses return_exceptions=True so a single failure does not orphan its
        siblings (leaving them running in the background to mutate shared state).
        Propagate exceptions once all siblings have settled. A later sibling
        can permit a graceful dependent to run even if an earlier one stopped.
        """
        results = await asyncio.gather(*coros, return_exceptions=True)
        stopped = None
        for result in results:
            if isinstance(result, _TaskStopped):
                if stopped is None:
                    stopped = result
            elif isinstance(result, BaseException):
                raise result
        if stopped is not None and not self._graceful_after_stop:
            raise stopped
        return results

    @staticmethod
    def _order_tasks_by_dependencies(tasks):
        """Return ``tasks`` in a stable topological order of ``context``/``depends_on``.

        A list whose dependencies already come first is returned unchanged.
        Dependencies outside ``tasks`` are ignored. On a cycle a warning is
        logged and the original list order is kept.
        """
        member_ids = {id(t) for t in tasks}

        def deps(t):
            return [d for d in (t.context or []) if isinstance(d, Task) and d is not t]

        # Iterative DFS so long dependency chains don't hit the recursion limit.
        order, done, visiting = [], set(), set()
        for root in tasks:
            if id(root) in done:
                continue
            visiting.add(id(root))
            stack = [(root, iter(deps(root)))]
            while stack:
                t, it = stack[-1]
                for d in it:
                    if id(d) not in member_ids or id(d) in done:
                        continue
                    if id(d) in visiting:
                        logger.warning(
                            f"Circular task dependency involving '{d.name}'; "
                            "keeping list order"
                        )
                        return list(tasks)
                    visiting.add(id(d))
                    stack.append((d, iter(deps(d))))
                    break
                else:
                    stack.pop()
                    visiting.discard(id(t))
                    done.add(id(t))
                    order.append(t)
        return order

    @staticmethod
    def _workflow_pairs(tasks):
        """The (task, next task) links and the branches of a workflow without ``next_tasks``.

        Only a choice starts a branch: every link goes to the first later task that is not one.
        """
        branches, names = find_branches(tasks), {task.name for task in tasks}
        pairs, nxt = [], None
        for i, task in reversed(list(enumerate(tasks))):
            choices = names.intersection(task_choices(task))
            outcomes = [task.then_task] if task.when is None else [task.then_task, task.else_task]
            always_chooses = choices and (task.task_type == "decision" or names.issuperset(outcomes))
            for name in set(task_choices(task)) - names - {"exit", ""}:
                logger.warning("Task %r can choose %r, but no task has that name.", task.name, name)
            if nxt is not None and not always_chooses:
                pairs.append((task, nxt))
            if task.name in branches:
                # It gets the results of the tasks that can choose it.
                task.previous_tasks += [t.name for t in branches[task.name] if t.name not in task.previous_tasks]
                task.context = task.context or [tasks[i - 1]]
                continue
            nxt = task
        return pairs[::-1], branches

    def _depends_on_pending(self, task, pending):
        """True if ``task`` depends on a task still pending in the batch.

        ``pending`` is a list of ``(task_id, coroutine)`` pairs already queued
        for parallel execution. If one of the task's dependencies is in that
        set, its result isn't available yet, so the batch must be flushed before
        queuing this task (otherwise the dependent builds its prompt from an
        empty result for the still-in-progress dependency).

        Two dependency edges are checked, since ``_build_task_context`` reads
        from both:
          - ``task.context``: explicit context tasks (by object ``id``).
          - ``task.previous_tasks``: workflow ``next_tasks`` edges, stored as
            task *names*; without this a workflow successor could be queued in
            the same async batch as its predecessor and read an empty result.
        """
        if not pending:
            return False
        pending_ids = {tid for tid, _ in pending}

        deps = getattr(task, 'context', None) or []
        if any(getattr(dep, 'id', None) in pending_ids for dep in deps):
            return True

        previous = getattr(task, 'previous_tasks', None) or []
        if previous:
            pending_names = {
                self.tasks[tid].name
                for tid in pending_ids
                if tid in self.tasks
            }
            if any(name in pending_names for name in previous):
                return True

        return False

    def _deps_failed(self, task_id):
        """True if any dependency of ``task_id`` finished in a failed state.

        asequential()/aworkflow() run their own failure check inside the
        generator, but async tasks are buffered and drained later, so an
        upstream async task may not have failed yet when the generator yielded
        the dependent. Re-checking here — after pending async tasks are flushed
        — makes the failure cascade fire for the async_execution path too, for
        both dependency edges ``_build_task_context`` reads (context tasks and
        workflow ``previous_tasks``).
        """
        task = self.tasks.get(task_id)
        if task is None:
            return False

        for dep in getattr(task, 'context', None) or []:
            dep_id = getattr(dep, 'id', None)
            if (
                dep_id in self.tasks
                and self.tasks[dep_id].status == "failed"
                and not self._should_continue_on_dep_failure(dep_id)
            ):
                return True

        previous = getattr(task, 'previous_tasks', None) or []
        if previous:
            by_name = {t.name: t for t in self.tasks.values()}
            if any(
                name in by_name
                and by_name[name].status == "failed"
                and not self._should_continue_on_dep_failure(by_name[name].id)
                for name in previous
            ):
                return True

        return False

    def _should_continue_on_dep_failure(self, task_id):
        """True if the task opted into graceful degradation via its own flags.

        Honors the documented per-task flow-control knobs ``skip_on_failure``
        and ``on_error`` (``"continue"``). When set, a dependent task still runs
        (in degraded mode) instead of being force-failed when an upstream
        dependency fails.
        """
        task = self.tasks.get(task_id)
        if task is None:
            return False
        return bool(getattr(task, 'skip_on_failure', False)) or \
            getattr(task, 'on_error', 'stop') == 'continue'

    def _handle_task_attempt_error(self, task_id, task, exc: Exception, tool_ran=False):
        from ..errors import BudgetExceededError, LLMError, ToolExecutionError
        from ..llm import LLMResponseError
        from ..llm.error_classifier import is_replay_unsafe_chain

        if isinstance(exc, InterruptedError):
            from ..agent.chat_mixin import _cut_by_limit, _run_is_over, _turn_counters
            turns = (_turn_counters.get() or ((),))[-1]
            if _cut_by_limit(turns, None, exc) and not _run_is_over():
                return self._end_attempts(task, exc)  # the agent's own time limit
        if isinstance(exc, (BudgetExceededError, InterruptedError)):
            raise exc

        provider_response = getattr(exc, "status_code", None) is not None and hasattr(exc, "response")
        terminal = (
            provider_response
            or isinstance(exc, (LLMError, LLMResponseError))
            or (isinstance(exc, ToolExecutionError) and not exc.is_retryable)
            or is_replay_unsafe_chain(exc)
        )
        if terminal:
            # A task can permit the team to continue without replaying the
            # failed turn. Provider retry policy still belongs to the model.
            if not (self._should_continue_on_dep_failure(task_id) or self._graceful_dependents(task)):
                raise exc
            return self._end_attempts(task, exc)

        logger.warning(f"Task {task_id} attempt failed: {exc}")
        if tool_ran:
            return self._end_attempts(task, exc)
        task._last_error = exc
        return None

    @staticmethod
    def _end_attempts(task, exc):
        """Fail the task with ``exc`` and tell the attempt loop not to try again."""
        task._last_agent_error = task._last_error = exc
        task.status = "failed"
        return _TERMINAL_ATTEMPT

    def _check_attempt_output(self, task, task_output, tool_ran):
        """Retry an attempt without output only if its turn is safe to start again.

        The agent returns None for a failed LLM call and keeps the error. A new
        turn would repeat any tool this one ran.
        """
        if task_output is not None:
            return task_output
        error = task._last_agent_error
        if tool_ran or (error is not None and not _may_start_turn_again(error)):
            return self._end_attempts(task, error or RuntimeError(
                "Agent did not produce any output after running a tool; "
                "not retried, because that would run the tool again."
            ))
        task._last_error = error or task._last_error
        return None

    def _attempt_execute_task(self, task_id, task):
        """Run one sync attempt of ``task_id``, turning non-fatal errors into retries."""
        task._last_agent_error = task._last_error = None
        with _attempt_tool_check() as tool_ran:
            try:
                task_output = self.execute_task(task_id)
            except Exception as exc:
                return self._handle_task_attempt_error(task_id, task, exc, tool_ran())
            return self._check_attempt_output(task, task_output, tool_ran())

    async def _aattempt_execute_task(self, task_id, task):
        """Run one async attempt of ``task_id``, turning non-fatal errors into retries."""
        task._last_agent_error = task._last_error = None
        with _attempt_tool_check() as tool_ran:
            try:
                task_output = await self.aexecute_task(task_id)
            except Exception as exc:
                return self._handle_task_attempt_error(task_id, task, exc, tool_ran())
            return self._check_attempt_output(task, task_output, tool_ran())

    def _graceful_dependents(self, failed_task) -> set[int]:
        """Return the direct dependents that opted into continuing."""
        failed_id = getattr(failed_task, "id", None)
        failed_name = getattr(failed_task, "name", None)
        allowed = set()
        for other_id, other in self.tasks.items():
            if other is failed_task:
                continue
            if not self._should_continue_on_dep_failure(other_id):
                continue
            deps = getattr(other, "context", None) or []
            if any(getattr(dep, "id", None) == failed_id for dep in deps):
                allowed.add(other_id)
            prevs = getattr(other, "previous_tasks", None) or []
            if failed_name and failed_name in prevs:
                allowed.add(other_id)
        return allowed

    def _enforce_on_error(self, task_id, task):
        """Halt the team when a failed task has ``on_error='stop'`` (the default)."""
        if getattr(task, "status", None) != "failed":
            return
        if _requires_task_output_review(task):
            # Workflow routing and context read task.result independently of variables.
            # A rejected candidate belongs in validation feedback, never in results.
            task.result = None
        # In hierarchical mode, the Manager agent owns flow control and may
        # re-delegate after a worker task exhausts its retry budget.
        if self.process == "hierarchical":
            return
        if (
            getattr(task, "on_error", "stop") == "stop"
            and not getattr(task, "skip_on_failure", False)
        ):
            if not self._team_stopped:  # the first task that stops the team is the reason
                self._stop_error = getattr(task, "_last_error", None)
            self._team_stopped = True
            self._graceful_after_stop.update(self._graceful_dependents(task))
            if self._graceful_after_stop:
                return
            for other_id, other in self.tasks.items():
                if other is task or getattr(other, "status", None) != "not started":
                    continue
                if self._deps_failed(other_id) and not self._should_continue_on_dep_failure(other_id):
                    other.status = "failed"
            raise _TaskStopped(
                task_id,
                getattr(task, "name", None) or str(task_id),
                getattr(task, "_last_error", None),
            )

    def _loop_failed(self, task_id):
        """True for a loop whose file cannot be read. It has no row to run, so the team applies ``on_error``."""
        task = self.tasks[task_id]
        return task.task_type == "loop" and task.status == "failed"

    async def arun_all_tasks(self):
        """Async version of run_all_tasks method"""
        self._team_stopped = False
        self._graceful_after_stop = set()
        # Sync tasks run in executor threads that outlive a cancelled await;
        # signal stop only when the await is cancelled so normal completion
        # does not cancel detached background work (Issue #6266).
        from ..agent.chat_mixin import _stop_scope
        from ..agent.tool_execution import abandoned_stop
        abandoned = abandoned_stop()
        with _stop_scope(abandoned):
            try:
                return await self._arun_all_tasks()
            except _TaskStopped as stopped:
                self._team_stopped = True
                logger.info(f"Stopping team execution: {stopped}")
                return None
            except BaseException as exc:
                if not isinstance(exc, Exception):
                    abandoned.set()
                raise

    async def _arun_all_tasks(self):
        process = Process(
            tasks=self.tasks,
            agents=self.agents,
            manager_llm=self.manager_llm,
            verbose=self.verbose,
            max_iter=self.max_iter,
        )
        
        if self.process == "workflow":
            tasks_to_run = []  # list of (task_id, coroutine)
            async for task_id in process.aworkflow():
                task = self.tasks[task_id]
                self._last_real_task_id = task_id
                if self._loop_failed(task_id):
                    if tasks_to_run:
                        await self._run_async_batch(tasks_to_run)
                        tasks_to_run = []
                    self._enforce_on_error(task_id, task)
                    continue
                if task.async_execution:
                    # If this async task depends on another async task still
                    # pending in the current batch, flush first so its context
                    # is available before this one reads it.
                    if self._depends_on_pending(task, tasks_to_run):
                        await self._run_async_batch(tasks_to_run)
                        tasks_to_run = []
                    # The predecessor may have run synchronously (no batch),
                    # or may just have finished in the batch flushed above.
                    if self._deps_failed(task_id) and not self._should_continue_on_dep_failure(task_id):
                        task.status = "failed"
                        continue
                    tasks_to_run.append((task_id, self.arun_task(task_id)))
                    if process._chooses(task):
                        # Its result chooses the next task, so wait for it.
                        await self._run_async_batch(tasks_to_run)
                        tasks_to_run = []
                else:
                    # If we encounter a sync task, we must wait for the previous async tasks to finish.
                    if tasks_to_run:
                        await self._run_async_batch(tasks_to_run)
                        tasks_to_run = []
                    if self._deps_failed(task_id) and not self._should_continue_on_dep_failure(task_id):
                        task.status = "failed"
                        continue
                    
                    # Run sync task in an executor to avoid blocking the event loop
                    # Use copy_context_to_callable to propagate contextvars (needed for trace emission)
                    from ..trace.context_events import copy_context_to_callable
                    loop = asyncio.get_running_loop()
                    await loop.run_in_executor(None, copy_context_to_callable(lambda tid=task_id: self.run_task(tid)))

            if tasks_to_run:
                await self._run_async_batch(tasks_to_run)
                
        elif self.process == "sequential":
            async_tasks_to_run = []  # list of (task_id, coroutine)
            
            async def flush_async_tasks():
                """Execute all pending async tasks"""
                nonlocal async_tasks_to_run
                if async_tasks_to_run:
                    await self._run_async_batch(async_tasks_to_run)
                    async_tasks_to_run = []

            async for task_id in process.asequential():
                task = self.tasks[task_id]
                if task.async_execution:
                    # If this async task depends on another async task still
                    # pending in the current batch, flush first so its context
                    # is available before this one reads it (avoids a same-batch
                    # race that silently substitutes empty dependency context).
                    if self._depends_on_pending(task, async_tasks_to_run):
                        await flush_async_tasks()
                        # A just-flushed prerequisite may now be failed; don't
                        # queue a dependent that would run with missing context
                        # unless it opted into graceful degradation.
                        if self._deps_failed(task_id) and not self._should_continue_on_dep_failure(task_id):
                            self.tasks[task_id].status = "failed"
                            continue
                    # Collect async tasks to run in parallel
                    async_tasks_to_run.append((task_id, self.arun_task(task_id)))
                else:
                    # Before running a sync task, execute all pending async tasks
                    await flush_async_tasks()
                    # A just-flushed async prerequisite may now be failed; skip
                    # the dependent so we don't run it with missing upstream
                    # context, unless it opted into graceful degradation.
                    if self._deps_failed(task_id) and not self._should_continue_on_dep_failure(task_id):
                        self.tasks[task_id].status = "failed"
                        continue
                    # Run sync task in an executor to avoid blocking the event loop
                    # Use copy_context_to_callable to propagate contextvars (needed for trace emission)
                    from ..trace.context_events import copy_context_to_callable
                    loop = asyncio.get_running_loop()
                    await loop.run_in_executor(None, copy_context_to_callable(lambda tid=task_id: self.run_task(tid)))
            
            # Execute any remaining async tasks at the end
            await flush_async_tasks()
        elif self.process == "hierarchical":
            # Snapshot the real (user-supplied) task ids before the hierarchical
            # generator injects its synthetic manager_task. The manager_task is
            # always added last (highest id), so relying on dict-insertion order
            # in the return path would surface the Manager's own generic answer
            # instead of the final delegated task's result.
            self._last_real_task_id = self._last_hierarchical_task_id()
            # Drive the generator manually so the real id assigned to the yielded
            # synthetic manager_task is sent back via .asend(). A plain `async for`
            # only calls __anext__() (i.e. asend(None)), leaving manager_task_id
            # permanently None and defeating the generator's self-delegation guard.
            gen = process.ahierarchical()
            try:
                task_id = await gen.__anext__()
                while True:
                    if isinstance(task_id, Task):
                        # Register the placeholder manager task, but do not run it.
                        # Routing decisions come from Process manager LLM calls.
                        task_id = await gen.asend(self.add_task(task_id))
                        continue
                    if self.tasks[task_id].async_execution:
                        await self.arun_task(task_id)
                    else:
                        # Run sync task in an executor to avoid blocking the event loop
                        # Use copy_context_to_callable to propagate contextvars (needed for trace emission)
                        from ..trace.context_events import copy_context_to_callable
                        loop = asyncio.get_running_loop()
                        await loop.run_in_executor(None, copy_context_to_callable(lambda tid=task_id: self.run_task(tid)))
                    task_id = await gen.asend(task_id)
            except StopAsyncIteration:
                pass


    # ── shared sandbox lifetime ──────────────────────────────────────────────
    # A ContextVar, not an instance attribute: the previous version set
    # `self.run_on = None` for the duration of the run, so a second caller
    # inspecting the team mid-run saw "no sandbox" and any concurrent start()
    # executed every tool on the host. Depth lives with the caller, not on the
    # shared object, so the team's declared placement is always readable.
    #
    # The depth is keyed PER TEAM, not shared class-wide. A single integer here
    # meant any team started while another team's run was on the stack saw
    # depth==1 and skipped its own sandbox entirely -- so a nested team ran on
    # the host, and a team sharing an agent with the outer run executed on the
    # OUTER team's sandbox.
    #
    # ContextVar, not threading.local: two coroutines that `astart()` the SAME
    # team under one asyncio.gather run on one thread, so thread-local state is
    # shared between them -- the second saw the first's depth==1, skipped its
    # own sandbox, and ran against a sandbox the first could tear down mid-flight.
    # A ContextVar is copied per task at gather/create_task time, so each run
    # gets its own depth map; it is also per-thread, so sync callers stay
    # isolated too. The value is an immutable frozen mapping replaced via .set()
    # (never mutated in place), because a copied context shares the *reference*
    # to a mutable dict and in-place mutation would leak straight back across
    # the tasks the copy was meant to separate.
    _tools_scope_depths: "contextvars.ContextVar" = contextvars.ContextVar(
        "praisonai_tools_scope_depths", default=()
    )
    # The open sandbox of each team, per run like the depths above.
    _open_tools_sandboxes: "contextvars.ContextVar" = contextvars.ContextVar(
        "praisonai_open_tools_sandboxes", default=()
    )

    # ── re-entrancy ownership ────────────────────────────────────────────────
    # A ContextVar, not an instance attribute keyed by threading.get_ident():
    # every asyncio Task scheduled on one event loop shares a single OS thread
    # id, so two coroutines that astart() the SAME team under one asyncio.gather
    # would both see current == _run_owner_ident and take the re-entrant branch,
    # bypassing the lock and interleaving writes to shared task state. Same
    # reasoning as _tools_scope_depths above. The sync threading.Lock still
    # blocks genuinely concurrent OS threads; the ContextVar only fixes the
    # asyncio-tasks-on-one-thread case. Value is id(self) so nested runs on the
    # same team pass through while unrelated tasks each get their own ownership.
    _run_owner: "contextvars.ContextVar" = contextvars.ContextVar(
        "praisonai_run_owner", default=None
    )

    def _needs_tools_scope(self) -> bool:
        """True when this call should provision the team's shared sandbox."""
        if getattr(self, "tools_run_on", None) is None:
            return False
        return dict(self._tools_scope_depths.get()).get(id(self), 0) == 0

    @contextlib.contextmanager
    def _shared_tools_scope(self):
        """Hold one sandbox for everything nested inside.

        Re-entrant by design: ``start_for_each`` opens the scope once for the
        whole batch, so the ``start()`` call it makes per input row finds the
        scope already open and reuses that sandbox instead of provisioning and
        destroying one per row.
        """
        from ..managed.shared_compute import SharedCompute

        key = id(self)
        depths = dict(self._tools_scope_depths.get())
        depths[key] = depths.get(key, 0) + 1
        token = self._tools_scope_depths.set(tuple(sorted(depths.items())))
        try:
            with SharedCompute(self.tools_run_on) as shared:
                made = [t.agent for t in self.tasks.values()
                        if getattr(t.agent, "_made_from_task_config", False)]
                shared.attach(list(self.agents or []) + made)
                opened = dict(self._open_tools_sandboxes.get())
                opened[key] = shared
                held = self._open_tools_sandboxes.set(tuple(opened.items()))
                try:
                    yield shared
                finally:
                    self._open_tools_sandboxes.reset(held)
        finally:
            self._tools_scope_depths.reset(token)

    @property
    def _execution_lock(self):
        """Lazily-created re-entrancy lock for start()/astart() (zero overhead until used).

        AgentTeam shares its Task objects and its ``tasks`` dict (aliased, not
        copied, by ``Process.__init__``) plus instance attributes like
        ``_last_real_task_id`` across every run. Concurrent runs on the same
        instance would interleave task status transitions, duplicate
        ``previous_tasks`` entries, and swap results between callers, so refuse
        re-entrancy loudly instead of corrupting shared state. Mirrors the guard
        already used by Workflow. Creation is serialized through a module-level
        guard (double-checked locking) so two threads racing into start()/astart()
        observe the same lock object.
        """
        return ensure_run_lock(self)

    def _execution_identity(self):
        """Identity of the current execution for re-entrancy checks.

        Pins ``id(self)`` to the *acquiring* thread and asyncio task so a child
        task (which copies the parent ContextVar and would inherit the plain
        ``id(self)`` marker) cannot be mistaken for legitimate same-execution
        nesting and bypass the held lock. A synchronous batch → per-item run
        stays on the same thread and task, so it still re-enters as intended.
        """
        try:
            task = asyncio.current_task()
        except RuntimeError:
            task = None
        return (id(self), threading.get_ident(), id(task) if task is not None else None)

    @contextlib.contextmanager
    def _guard_execution(self):
        """Refuse concurrent runs on the same instance, re-entrant for one owner.

        A plain non-reentrant ``threading.Lock`` would deadlock when a batch
        (``start_for_each``) holds the guard for its whole lifecycle and then
        calls ``start()`` per item. Track the owning thread so nested runs on the
        *same* thread (batch → item) pass through, while a genuinely concurrent
        run from a *different* thread is rejected loudly. ``start_for_each`` needs
        to hold the guard across the whole batch so its shared-state mutations
        (``variables``/task snapshot) can never interleave with a competing run.
        """
        lock = self._execution_lock
        owner = self._execution_identity()
        if self._run_owner.get() == owner:
            # Re-entrant on the owning asyncio task / thread (e.g. batch →
            # per-item start()). Tracked via ContextVar, not threading.get_ident(),
            # so coroutines sharing one OS thread under asyncio.gather don't
            # falsely see each other as the same owner and bypass the lock. The
            # identity also pins the acquiring thread + asyncio task id, so a
            # child task (which copies the parent context and would otherwise
            # inherit the owner marker) does NOT falsely re-enter and bypass the
            # held lock when a tool/guardrail starts the same team.
            yield
            return
        if not lock.acquire(blocking=False):
            raise RuntimeError(
                "This AgentTeam instance is already running; an AgentTeam is not "
                "safe to run concurrently on the same object. Create a separate "
                "AgentTeam/PraisonAIAgents instance per concurrent run."
            )
        token = self._run_owner.set(owner)
        try:
            yield
        finally:
            self._run_owner.reset(token)
            lock.release()

    def _require_runnable_agents(self):
        """Fail before execution if the team has nothing that can run.

        Construction of an empty team is allowed so the spawn-announce pattern
        works, so the "you forgot the agents" error moves here, where we can
        also see anything spawned in the meantime.
        """
        if not getattr(self, "_constructed_without_agents", False):
            return
        if self.agents:
            return
        if getattr(self, "_spawned_agents", None):
            return
        raise ValueError(
            "At least one agent must be provided. This team was created with "
            "an empty agents list and nothing was spawned into it before "
            "starting -- pass agents=[...] or call spawn_sub_agent() first."
        )

    @overload
    async def astart(self, content: Any = None, *, return_dict: Literal[True], **kwargs: Any) -> Dict[str, Any]: ...
    @overload
    async def astart(self, content: Any = None, return_dict: bool = ..., **kwargs: Any) -> Union[str, Dict[str, Any]]: ...
    async def astart(self, content=None, return_dict=False, **kwargs) -> Union[str, Dict[str, Any]]:
        """Async version of start method.
        
        Args:
            content: Optional content to add to all tasks' context
            return_dict: If True, returns the full results dictionary instead of only the final response
            **kwargs: Additional arguments
        """
        self._require_runnable_agents()
        # Same shared sandbox as start(). Without this, an async team with
        # tools_run_on= ran every tool on the host and said nothing.
        if self._needs_tools_scope():
            with self._shared_tools_scope():
                return await self.astart(content=content, return_dict=return_dict, **kwargs)

        # Refuse concurrent re-entrancy: shared Task/tasks state is not safe to
        # run twice at once on the same instance. Acquired after the tools-scope
        # recursion so the re-invocation (not this outer frame) holds the lock.
        # Re-entrant on the owning thread so batch runs (astart_for_each) can hold
        # the guard across the whole batch while still calling astart() per item.
        with self._guard_execution():
            fresh = getattr(self, "_previous_run_finished", False)
            self._reset_if_previous_run_finished()
            try:
                from ..trace.context_events import _workflow_scope
                with _workflow_scope("team", self._replay_name(), self.process,
                                     graph_fn=self.to_graph, run_id=self.run_id) as _run, \
                        self._agent_histories(fresh):
                    result = await self._astart_impl(content=content, return_dict=return_dict, **kwargs)
                    self._mark_run_status(_run)
                    return result
            finally:
                self._previous_run_finished = True

    async def _astart_impl(self, content=None, return_dict=False, **kwargs):
        # Track execution via telemetry
        if hasattr(self, '_telemetry') and self._telemetry:
            self._telemetry.track_agent_execution(self.name, success=True, async_mode=True)
            
        if content:
            # Add content to context of all tasks
            for task in self.tasks.values():
                if isinstance(content, (str, list)):
                    if not task.context:
                        task.context = []
                    task.context.append(content)
                    self._injected_content.append((task, content))

        if self.planning:
            await self._arun_with_planning()
        else:
            await self.arun_all_tasks()

        self._show_token_usage_if_asked()

        # When planning ran, results live in the executed plan-step tasks
        # (self.tasks is restored to the user's original set for reuse).
        result_tasks = getattr(self, "_plan_tasks", None) if self.planning else None
        if not result_tasks:
            result_tasks = self.tasks

        # Get results
        results = self._collect_results(result_tasks)
        
        # By default, return only the final agent's response
        if not return_dict and not getattr(self, "_team_stopped", False):
            last_task_id = self._final_task_id(result_tasks)
            if last_task_id is not None:
                last_task = result_tasks.get(last_task_id)
                if getattr(last_task, "status", None) != "failed":
                    last_result = self.get_task_result(last_task_id, result_tasks)
                    if last_result:
                        return last_result.raw
                    
        # Return full results dict if return_dict is True or if no final result was found
        return results

    def save_output_to_file(self, task, task_output):
        if task.output_file:
            try:
                from ..utils.output_file import write_output_file
                saved = write_output_file(
                    task.output_file, str(task_output), create_dirs=task.create_directory
                )
                if saved and self.verbose >= 1:
                    logger.info(f"Task output saved to {task.output_file}")
            except Exception as e:
                display_error(f"Error saving task output to file: {e}")

    def execute_task(self, task_id):
        """Synchronous version of execute_task method - now using DRY helpers"""
        if task_id not in self.tasks:
            display_error(f"Error: Task with ID {task_id} does not exist")
            return
        task = self.tasks[task_id]
        
        logger.info(f"Starting execution of task {task_id}")
        logger.info(f"Task config: {task.config}")
        
        # Only import multimodal dependencies if task has images
        if task.images and task.status == "not started":
            try:
                import cv2  # noqa: F401 - availability check
                import base64  # noqa: F401 - availability check
                from moviepy import VideoFileClip  # noqa: F401 - availability check
            except ImportError as e:
                display_error(f"Error: Missing required dependencies for image/video processing: {e}")
                display_error("Please install with: pip install opencv-python moviepy")
                task.status = "failed"
                return None

        if task.status == "not started":
            task.status = "in progress"

        # Handler-only tasks (no agent/agent_config) run their custom callable
        # instead of an LLM, mirroring the Workflow engine.
        if _task_has_custom_handler(task):
            task_result = _execute_task_handler(self, task_id)
            return task_result.task_output

        # Build execution context using DRY helper
        context = _build_execution_context(self, task_id)

        # Execute with agent using DRY helper
        from ..agent.chat_mixin import _record_turns

        with _record_turns():
            with self._track_task_history(context.executor_agent):
                agent_output = _execute_with_agent_sync(
                    context.executor_agent, context.task_prompt, context.task,
                    context.tools, stream=self.stream,
                    task_description=context.task_description
                )

            # Process result using DRY helper
            task_result = _process_task_result(self, context, agent_output)
        if not task_result.success:
            task._last_error = RuntimeError(task_result.error)
        return task_result.task_output

    def run_task(self, task_id):
        """Synchronous version of run_task method"""
        if task_id not in self.tasks:
            display_error(f"Error: Task with ID {task_id} does not exist")
            return
        task = self.tasks[task_id]
        if task.status == "completed":
            logger.info(f"Task with ID {task_id} is already completed")
            return

        if getattr(self, "_team_stopped", False) and task_id not in self._graceful_after_stop:
            return

        _span = _trace_task_begin(self, task)
        _status = "failed"
        try:
            if self._run_task_body(task_id, task) == "skipped":
                _status = "skipped"
            elif task.status == "completed":
                _status = "completed"
        finally:
            _trace_task_end(_span, task, _status)

    def _run_task_body(self, task_id, task):
        """Body of :meth:`run_task`; returns ``"skipped"`` for a gated-out task."""
        # Call on_task_start callback and propagate variables (shared with arun_task)
        self._run_task_start_hook(task, task_id)

        # Honour the should_run conditional gate (mirrors the Workflow engine).
        if _task_should_skip(self, task):
            logger.info(f"Task {task_id} skipped by should_run gate")
            _record_skipped_task(self, task)
            return "skipped"

        # A zero-retry task still gets its initial attempt.
        task_max = _task_retry_limit(self, task)
        attempt_limit = 1 if task_max == 0 else task_max
        retries = 0
        tool_keys = RepeatKeys()  # a tool call that a retry repeats keeps its idempotency key
        while task.status != "completed" and retries < attempt_limit:
            logger.debug(f"Attempt {retries+1} for task {task_id}")
            if task.status in ["not started", "in progress"]:
                with tool_keys.attempt():
                    task_output = self._attempt_execute_task(task_id, task)
                if task_output is _TERMINAL_ATTEMPT:
                    break
                if task_output and self.completion_checker(task, task_output.raw):
                    try:
                        # Apply guardrail validation using shared helper
                        task_output, should_retry = self._apply_task_guardrail(task, task_id, task_output)
                        if not should_retry:
                            # A person reviews only what already passed the automatic
                            # checks: waking someone to reject output a guardrail
                            # would have caught wastes the one resource this feature
                            # spends.
                            task_output, should_retry = self._apply_human_review(task, task_id, task_output)
                    except Exception as exc:
                        # An explicitly graceful task can end after validation
                        # exhaustion. The default exception contract is unchanged.
                        if task.status != "failed" or not self._should_continue_on_dep_failure(task_id):
                            raise
                        task._last_error = exc
                        break
                    if should_retry:
                        retries += 1
                        continue
                    
                    task.status = "completed"
                    task._last_error = None
                    if _requires_task_output_review(task):
                        _publish_task_variable(self, task, task_output)
                    # Run execute_callback for memory operations
                    try:
                        # Use the new sync wrapper to avoid pending coroutine issues
                        task.execute_callback_sync(task_output)
                    except Exception as e:
                        logger.error(f"Error executing memory callback for task {task_id}: {e}")
                        logger.exception(e)
                        # Respect task failure policies - re-raise if configured
                        # (mirrors arun_task so sync/async surfaces behave identically)
                        if hasattr(task, 'fail_on_callback_error') and task.fail_on_callback_error:
                            raise
                        if hasattr(task, 'fail_on_memory_error') and task.fail_on_memory_error:
                            raise

                    self.save_output_to_file(task, task_output)

                    # Call on_task_complete callback (shared with arun_task)
                    self._run_task_complete_hook(task, task_output)

                    if self.verbose >= 1:
                        logger.info(f"Task {task_id} completed successfully.")
                else:
                    task.status = "in progress"
                    if retries + 1 < attempt_limit:
                        if self.verbose >= 1:
                            logger.info(f"Task {task_id} not completed, retrying")
                        delay = getattr(task, 'retry_delay', 1)
                        max_delay = getattr(task, 'max_retry_delay', 300)
                        time.sleep(min(delay * (2 ** retries), max_delay))
                    retries += 1
            else:
                if task.status == "failed":
                    logger.info("Task is failed, resetting to in-progress for another try...")
                    task.status = "in progress"
                else:
                    logger.info("Invalid Task status")
                    break

        if retries == attempt_limit and task.status != "completed":
            task.status = "failed"  # Set failed status
            logger.info(f"Task {task_id} failed after {retries} attempts.")
        self._enforce_on_error(task_id, task)

    def run_all_tasks(self):
        """Synchronous version of run_all_tasks method"""
        self._team_stopped = False
        self._graceful_after_stop = set()
        # The sync entry point (.start()/.run()) drives tasks one at a time and
        # cannot batch async_execution=True tasks via asyncio.gather the way
        # arun_all_tasks does. Warn once so the parallel fan-out feature the
        # constructor docstring/ValueError advertise doesn't silently degrade to
        # sequential execution -- point the caller at the async entry point.
        if self.process in ("workflow", "sequential") and any(
            getattr(t, 'async_execution', False) for t in self.tasks.values()
        ):
            logger.warning(
                "One or more tasks have async_execution=True, but the synchronous "
                "entry point (.start()/.run()) runs them sequentially -- use "
                "`await team.astart()` for parallel fan-out."
            )

        process = Process(
            tasks=self.tasks,
            agents=self.agents,
            manager_llm=self.manager_llm,
            verbose=self.verbose,
            max_iter=self.max_iter,
        )
        
        try:
            if self.process == "workflow":
                for task_id in process.workflow():
                    self._last_real_task_id = task_id
                    if self._loop_failed(task_id):
                        self._enforce_on_error(task_id, self.tasks[task_id])
                        continue
                    if self._deps_failed(task_id) and not self._should_continue_on_dep_failure(task_id):
                        self.tasks[task_id].status = "failed"
                        continue
                    self.run_task(task_id)
            elif self.process == "sequential":
                for task_id in process.sequential():
                    self.run_task(task_id)
            elif self.process == "hierarchical":
                # See arun_all_tasks: capture the last real task id before the
                # synthetic manager_task is injected so the return path doesn't
                # surface the Manager's own generic output.
                self._last_real_task_id = self._last_hierarchical_task_id()
                # Drive the generator manually so the real id assigned to the yielded
                # synthetic manager_task is sent back via .send(). A plain `for` only
                # calls __next__() (i.e. send(None)), leaving manager_task_id
                # permanently None and defeating the generator's self-delegation guard.
                gen = process.hierarchical()
                try:
                    task_id = next(gen)
                    while True:
                        if isinstance(task_id, Task):
                            # Register the placeholder manager task, but do not run it.
                            # Routing decisions come from Process manager LLM calls.
                            task_id = gen.send(self.add_task(task_id))
                            continue
                        self.run_task(task_id)
                        task_id = gen.send(task_id)
                except StopIteration:
                    pass
        except _TaskStopped as stopped:
            self._team_stopped = True
            logger.info(f"Stopping team execution: {stopped}")

    def to_graph(self) -> Dict[str, Any]:
        """This team's definition as graph data (``praisonai.graph/1``).

        Covers agents, tasks (context/depends_on, next_tasks, conditions),
        tools, hand-offs, human review and the hierarchical manager. Node ids
        are stable across processes and match replay events' ``node_id``.
        """
        from ..workflows.diagram import to_graph
        return to_graph(self)

    def to_mermaid(self) -> str:
        """Render this team's definition as a mermaid diagram."""
        from ..workflows.diagram import graph_to_mermaid, to_graph
        return graph_to_mermaid(to_graph(self))

    def get_task_status(self, task_id):
        if task_id in self.tasks:
            return self.tasks[task_id].status
        return None

    def get_all_tasks_status(self):
        return {task_id: self.tasks[task_id].status for task_id in self.tasks}

    def get_task_result(self, task_id, tasks=None):
        source = tasks if tasks is not None else self.tasks
        if task_id in source:
            return source[task_id].result
        return None

    def _collect_results(self, tasks):
        """Results dict of a run; ``task_errors`` holds why each failed task failed."""
        errors = {
            tid: getattr(t, "_last_error", None)
            for tid, t in tasks.items() if getattr(t, "status", None) == "failed"
        }
        from ..secrets import redact_outbound
        return {
            "task_status": {tid: getattr(t, "status", "not started") for tid, t in tasks.items()},
            "task_results": {tid: self.get_task_result(tid, tasks) for tid in tasks},
            # Text, so the dict stays JSON-friendly; the exception is on the task.
            "task_errors": {tid: redact_outbound(f"{type(e).__name__}: {e}") for tid, e in errors.items() if e is not None},
        }

    def get_task_details(self, task_id):
        if task_id in self.tasks:
            return str(self.tasks[task_id])
        return None

    def get_agent_details(self, agent_name):
        agent = [task.agent for task in self.tasks.values() if task.agent and task.agent.name == agent_name]
        if agent:
            return str(agent[0])
        return None

    def __repr__(self):
        """Show where this team's work happens, not just its name."""
        from ..agent.execution_location import repr_fields

        return (
            f"AgentTeam(name={self.name!r}, agents={len(self.agents or [])}, "
            f"{repr_fields(self, shared=True)})"
        )

    def where_does_it_run(self) -> str:
        """Plain-English answer to "where does my code actually run?"."""
        from ..agent.execution_location import explain

        return explain(self, shared=True)

    @overload
    def start(self, content: Any = None, *, return_dict: Literal[True], output: Optional[str] = None, **kwargs: Any) -> Dict[str, Any]: ...
    @overload
    def start(self, content: Any = None, return_dict: bool = ..., output: Optional[str] = None, **kwargs: Any) -> Union[str, Dict[str, Any]]: ...
    def start(self, content=None, return_dict=False, output=None, **kwargs) -> Union[str, Dict[str, Any]]:
        """Start agent execution with verbose output (beginner-friendly).
        
        Shows Rich panels with workflow progress when in TTY. Use .run() for
        silent execution in production/scripts.
        
        Args:
            content: Optional content to add to all tasks' context
            return_dict: If True, returns the full results dictionary
            output: Output preset - "silent", "verbose", "normal", etc.
                    Default in TTY: "verbose" (shows progress)
                    Default non-TTY: "silent"
            **kwargs: Additional arguments
            
        Example:
            ```python
            # Interactive - shows Rich panels
            agents = AgentManager(agents=[agent1, agent2])
            result = agents.start()  # Verbose output by default
            
            # Force silent mode
            result = agents.start(output="silent")
            ```
        """
        self._require_runnable_agents()
        # Remote execution: provision ONE sandbox shared by every agent on the
        # team, and tear it down even if execution raises.
        if self._needs_tools_scope():
            with self._shared_tools_scope():
                return self.start(content=content, return_dict=return_dict,
                                  output=output, **kwargs)

        # Refuse concurrent re-entrancy: shared Task/tasks state is not safe to
        # run twice at once on the same instance. Acquired after the tools-scope
        # recursion so the re-invocation (not this outer frame) holds the lock.
        # Re-entrant on the owning thread so batch runs (start_for_each) can hold
        # the guard across the whole batch while still calling start() per item.
        with self._guard_execution():
            fresh = getattr(self, "_previous_run_finished", False)
            self._reset_if_previous_run_finished()
            try:
                from ..trace.context_events import _workflow_scope
                with _workflow_scope("team", self._replay_name(), self.process,
                                     graph_fn=self.to_graph, run_id=self.run_id) as _run, \
                        self._agent_histories(fresh):
                    result = self._start_impl(content=content, return_dict=return_dict,
                                              output=output, **kwargs)
                    self._mark_run_status(_run)
                    return result
            finally:
                self._previous_run_finished = True

    def _replay_name(self) -> str:
        """Run label for Replay: the team's name, else its agents joined ("A + B")."""
        if self.name:
            return self.name
        names = [getattr(a, "name", None) or "Agent" for a in (self.agents or [])]
        return " + ".join(names) if names else "Agent team"

    def _mark_run_status(self, run_state):
        """Record a failed replay run when any task ended failed (tracing on only)."""
        if run_state is not None and any(
            getattr(t, "status", None) == "failed" for t in self.tasks.values()
        ):
            run_state["status"] = "failed"

    def _start_impl(self, content=None, return_dict=False, output=None, **kwargs):
        # Track execution via telemetry
        if hasattr(self, '_telemetry') and self._telemetry:
            self._telemetry.track_agent_execution(self.name, success=True)
        import sys
        from ..main import PRAISON_COLORS
        
        # Determine if we're in an interactive TTY
        is_tty = sys.stdout.isatty()
        
        # Resolve output mode (TTY-aware)
        if output is None:
            # Default: verbose in TTY (beginner-friendly), silent otherwise
            # Note: Don't check self.verbose here - start() is for interactive use
            show_verbose = is_tty
        elif output == "silent":
            show_verbose = False
        elif output in ("verbose", "debug", "normal"):
            show_verbose = True
        else:
            show_verbose = is_tty
        
        # Add content to context if provided
        if content:
            for task in self.tasks.values():
                if isinstance(content, (str, list)):
                    if not task.context:
                        task.context = []
                    task.context.append(content)
                    self._injected_content.append((task, content))
        
        # ─────────────────────────────────────────────────────────────
        # Verbose Mode: Show Rich panels for multi-agent workflow
        # ─────────────────────────────────────────────────────────────
        if show_verbose and is_tty:
            from rich.panel import Panel
            from rich.console import Console
            console = Console()
            import time as time_module
            
            # Show workflow overview panel
            agent_names = " → ".join([a.display_name for a in self.agents])
            workflow_info = f"[bold {PRAISON_COLORS['metrics']}]Process:[/] {self.process}\n"
            workflow_info += f"[bold {PRAISON_COLORS['metrics']}]Agents:[/] {agent_names}"
            
            console.print(Panel(
                workflow_info,
                title="[bold]Multi-Agent Workflow[/]",
                border_style=PRAISON_COLORS["agent"],
                padding=(1, 2)
            ))
            console.print()
            
            # Use callbacks for verbose display while maintaining process orchestration
            total_agents = len(self.agents)
            workflow_start_time = time_module.time()
            task_times = {}
            task_idx = {}
            
            # Set up index mapping for tasks
            for idx, task_id in enumerate(self.tasks.keys(), 1):
                task_idx[task_id] = idx
            
            # Define callbacks to display progress while using proper orchestration
            def verbose_task_start_callback(task, task_id):
                try:
                    agent = task.agent
                    agent_name = agent.display_name if agent else "Unknown"
                    agent_model = getattr(agent, 'llm', DEFAULT_MODEL) if agent else "unknown"
                    idx = task_idx.get(task_id, 0)
                    
                    # Show agent task panel with model info
                    task_desc = task.description[:100] + "..." if len(task.description) > 100 else task.description
                    panel_content = f"[bold {PRAISON_COLORS['task_text']}]📋 Task:[/] {task_desc}\n"
                    panel_content += f"[dim]🤖 Model: {agent_model}[/dim]"
                    console.print(Panel.fit(
                        panel_content,
                        title=f"[bold]Agent [{idx}/{total_agents}]: {agent_name}[/]",
                        border_style=PRAISON_COLORS["task"]
                    ))
                    
                    # Store start time for this task
                    task_times[task_id] = time_module.time()
                    
                    # Show working spinner
                    console.print(f"[bold yellow]Working...[/]  {agent_name} generating response...")
                except Exception as e:
                    logger.debug(f"Error in verbose task start callback: {e}")
            
            def verbose_task_complete_callback(task, task_output):
                try:
                    task_id = getattr(task, 'id', 'unknown')
                    start_time = task_times.get(task_id, time_module.time())
                    elapsed = time_module.time() - start_time
                    idx = task_idx.get(task_id, 0)
                    
                    # Show response panel - FULL response, no truncation
                    if task_output:
                        response_text = str(task_output.raw)
                        # No truncation - show full response in verbose mode
                        from rich.markdown import Markdown
                        console.print(Panel(
                            Markdown(response_text),
                            title=f"[bold]Agent [{idx}/{total_agents}] Complete ({elapsed:.1f}s)[/]",
                            border_style=PRAISON_COLORS["response"],
                            padding=(1, 2)
                        ))
                    console.print()
                except Exception as e:
                    logger.debug(f"Error in verbose task complete callback: {e}")
            
            # Set callbacks for verbose display (compose with existing callbacks)
            original_on_task_start = self.on_task_start
            original_on_task_complete = self.on_task_complete
            
            def composed_on_task_start(task, task_id):
                try:
                    verbose_task_start_callback(task, task_id)
                except Exception as e:
                    logger.debug(f"Error in verbose task start callback: {e}")
                if original_on_task_start:
                    try:
                        original_on_task_start(task, task_id)
                    except Exception as e:
                        logger.debug(f"Error in original task start callback: {e}")
            
            def composed_on_task_complete(task, task_output):
                try:
                    verbose_task_complete_callback(task, task_output)
                except Exception as e:
                    logger.debug(f"Error in verbose task complete callback: {e}")
                if original_on_task_complete:
                    try:
                        original_on_task_complete(task, task_output)
                    except Exception as e:
                        logger.debug(f"Error in original task complete callback: {e}")
            
            self.on_task_start = composed_on_task_start
            self.on_task_complete = composed_on_task_complete
            
            # Use proper process orchestration with verbose callbacks
            try:
                if self.planning:
                    self._run_with_planning(show_progress=True)
                else:
                    self.run_all_tasks()
            finally:
                # Restore original callbacks
                self.on_task_start = original_on_task_start
                self.on_task_complete = original_on_task_complete
            
            # Workflow summary panel
            total_elapsed = time_module.time() - workflow_start_time
            console.print(Panel.fit(
                f"[bold green]Total Time:[/] {total_elapsed:.1f}s\n"
                f"[bold green]Agents Run:[/] {total_agents}/{total_agents}",
                title="[bold]✅ Workflow Complete[/]",
                border_style="green"
            ))
            console.print()
        else:
            # Silent mode: Run tasks without display
            if self.planning:
                self._run_with_planning(show_progress=False)
            else:
                self.run_all_tasks()
        
        self._show_token_usage_if_asked()

        # When planning ran, results live in the executed plan-step tasks
        # (self.tasks is restored to the user's original set for reuse).
        result_tasks = getattr(self, "_plan_tasks", None) if self.planning else None
        if not result_tasks:
            result_tasks = self.tasks

        # Get results
        results = self._collect_results(result_tasks)
        
        # By default, return only the final agent's response
        if not return_dict and not getattr(self, "_team_stopped", False):
            last_task_id = self._final_task_id(result_tasks)
            if last_task_id is not None:
                last_task = result_tasks.get(last_task_id)
                if getattr(last_task, "status", None) != "failed":
                    last_result = self.get_task_result(last_task_id, result_tasks)
                    if last_result:
                        return last_result.raw
                    
        return results

    @overload
    def run(self, content: Any = None, *, return_dict: Literal[True], **kwargs: Any) -> Dict[str, Any]: ...
    @overload
    def run(self, content: Any = None, return_dict: bool = ..., **kwargs: Any) -> Union[str, Dict[str, Any]]: ...
    def run(self, content=None, return_dict=False, **kwargs) -> Union[str, Dict[str, Any]]:
        """Run agents silently (production use).
        
        Unlike .start() which shows verbose output, .run() executes silently
        for programmatic/production use.
        
        Args:
            content: Optional content to add to all tasks' context
            return_dict: If True, returns the full results dictionary
            **kwargs: Additional arguments
        """
        # Always run silently - no verbose output
        return self.start(content=content, return_dict=return_dict, output="silent", **kwargs)

    @overload
    async def arun(self, content: Any = None, *, return_dict: Literal[True], **kwargs: Any) -> Dict[str, Any]: ...
    @overload
    async def arun(self, content: Any = None, return_dict: bool = ..., **kwargs: Any) -> Union[str, Dict[str, Any]]: ...
    async def arun(self, content=None, return_dict=False, **kwargs) -> Union[str, Dict[str, Any]]:
        """Async version of run(): same as astart(), which shows no progress panels.

        Gives AgentTeam the same start/astart/run/arun set as Agent and AgentFlow.
        """
        return await self.astart(content=content, return_dict=return_dict, **kwargs)

    def _snapshot_task_state(self):
        """Snapshot per-task run state so a batch can restore it afterwards.

        Captures the fields that ``run_task``/``arun_task`` mutate during a run
        (``status``, ``result``, ``retry_count``, validation feedback) plus caller-defined
        ``variables``, keeping the public Task API backward-compatible.
        ``propagated`` records whether those variables were copied from the
        team's ``variables`` so a restore keeps that ownership tracking.
        """
        snapshot = {}
        propagated = getattr(self, "_propagated_variables", {})
        for task_id, task in getattr(self, "tasks", {}).items():
            variables = getattr(task, "variables", None)
            snapshot[task_id] = {
                "status": getattr(task, "status", None),
                "result": getattr(task, "result", None),
                "retry_count": getattr(task, "retry_count", None),
                "validation_feedback": getattr(task, "validation_feedback", None),
                "non_fatal_errors": list(getattr(task, "non_fatal_errors", None) or []),
                "variables": variables,
                "propagated": variables is not None and propagated.get(task_id) is variables,
            }
        return snapshot

    def _reset_task_state_for_item(self):
        """Reset per-task run state before each batch item executes.

        Without this, ``run_task``/``arun_task`` see ``status == "completed"``
        from the previous item and skip execution, returning stale results.
        Clearing ``variables`` lets the current item's global ``variables``
        re-propagate (see ``_run_task_start_hook``).
        """
        self._task_variable_publications = None
        self._team_stopped = False
        for task in self.tasks.values():
            task.status = "not started"
            task.result = task._last_error = None
            task.validation_feedback = None
            task.non_fatal_errors = []
            if hasattr(task, "retry_count"):
                task.retry_count = 0
            task.variables = {}

    def _restore_variable_inputs(self, variables):
        """Remove the previous run's publications, keeping caller inputs and edits."""
        active = getattr(self, "_task_variable_publications", None)
        if active is None or active[0] is not self.variables:
            return
        for name, (previous, published) in active[1].items():
            if variables.get(name, _MISSING_TASK_VARIABLE) is published:
                if previous is _MISSING_TASK_VARIABLE:
                    variables.pop(name)
                else:
                    variables[name] = previous

    @contextlib.contextmanager
    def _agent_histories(self, fresh):
        """Scope of one run: a fresh one starts without the messages of earlier runs."""
        from ..agent.agent import _run_histories
        prev = getattr(self, "_active_run_history", None)
        with _run_histories(
            lambda: [*(self.agents or []), *(task.agent for task in self.tasks.values())],
            self.__dict__.setdefault("_histories_of_last_run", {}),
            fresh,
            per_step=True,
        ) as tracker:
            self._active_run_history = tracker
            try:
                yield tracker
            finally:
                self._active_run_history = prev

    @contextlib.contextmanager
    def _track_task_history(self, agent):
        """Attribute only messages added during this task execution to the active run."""
        tracker = getattr(self, "_active_run_history", None)
        if tracker is None:
            yield
            return
        with tracker.step(agent):
            yield

    def _reset_if_previous_run_finished(self):
        """Make a repeated ``start()``/``astart()`` a fresh run.

        ``run_task``/``arun_task`` skip tasks whose status is "completed", so
        without this a second ``start()`` on the same team executed nothing and
        returned the previous run's output. Resetting only once a previous run
        has finished keeps ``restore_session_state()`` + ``start()`` resuming,
        and also drops the ``content`` earlier runs appended to task context.
        Caller-defined ``Task.variables`` are kept; only copies propagated from
        the team's ``variables`` are cleared so current values re-propagate.
        """
        injected = getattr(self, "_injected_content", [])
        if getattr(self, "_previous_run_finished", False):
            self._restore_variable_inputs(self.variables)
            self._task_variable_publications = None
            propagated = getattr(self, "_propagated_variables", {})
            for task_id, task in self.tasks.items():
                task.status = "not started"
                task.result = task._last_error = None
                task.validation_feedback = None
                task.non_fatal_errors = []
                if hasattr(task, "retry_count"):
                    task.retry_count = 0
                if task_id in propagated and getattr(task, "variables", None) is propagated[task_id]:
                    task.variables = {}
            propagated.clear()
            for task, item in injected:
                try:
                    task.context.remove(item)
                except (AttributeError, ValueError):
                    pass
            injected = []
        # A resumed run keeps the tracked entries so the next fresh run removes them.
        self._previous_run_finished = False
        self._injected_content = injected

    def _restore_task_state(self, snapshot):
        """Restore per-task run state captured by ``_snapshot_task_state``."""
        propagated = {}
        for task_id, state in snapshot.items():
            task = self.tasks.get(task_id)
            if task is None:
                continue
            task.status = state["status"]
            task.result = state["result"]
            task.validation_feedback = state["validation_feedback"]
            task.non_fatal_errors = list(state.get("non_fatal_errors") or [])
            if state["retry_count"] is not None:
                task.retry_count = state["retry_count"]
            task.variables = state["variables"]
            if state.get("propagated"):
                propagated[task_id] = task.variables
        self._propagated_variables = propagated

    def _raise_if_stopped(self):
        """Raise why a failed task stopped the last run; ``start()`` itself returns normally."""
        if self._team_stopped:
            raise self._stop_error or RuntimeError("A failed task stopped the team.")

    def _build_batch_result(self, batch_id, items):
        """Aggregate per-item results into a batch summary dict.

        ``token_usage_total`` is the session-level summary from the shared token
        collector (cumulative, not batch-scoped) — kept lightweight; use
        per-item outputs for finer accounting.
        """
        succeeded = sum(1 for item in items if item["success"])
        return {
            "batch_id": batch_id,
            "items": items,
            "outputs": [item["output"] for item in items],
            "succeeded": succeeded,
            "failed": len(items) - succeeded,
            "total": len(items),
            "token_usage_total": self.get_token_usage_summary(),
        }

    @staticmethod
    def _validate_batch_input(item_input, index):
        """Coerce/validate a single batch input into a dict of variables."""
        if item_input is None:
            return {}
        if not isinstance(item_input, dict):
            raise ValueError(
                f"inputs[{index}] must be a dict of variables, got "
                f"{type(item_input).__name__}"
            )
        return item_input

    @contextlib.contextmanager
    def _batch_item_histories(self, states=None):
        """Scope in which the agents keep one batch item's messages from the next item."""
        from ..agent.agent import _agents_with_private_history, _isolate_agent_histories
        agents = _agents_with_private_history([*(self.agents or []), *(task.agent for task in self.tasks.values())])
        # A Session() object saves its agents' history itself, after the batch.
        agents = [agent for agent in agents if getattr(agent, "_owner_session_id", None) is None]
        with _isolate_agent_histories(agents, None, states) as self._batch_item_agent_ids:
            try:
                yield
            finally:
                self._batch_item_agent_ids = None

    @contextlib.contextmanager
    def _conversation_histories(self, histories):
        """Scope in which the agents see only ``histories``, the messages of one conversation."""
        from ..agent.agent import AsyncSafeState, _agents_with_private_history
        members = {id(a): a for a in [*(self.agents or []), *(task.agent for task in self.tasks.values())]
                   if isinstance(a, Agent)}
        stored = set(members) - {id(a) for a in _agents_with_private_history(members.values())}
        if stored and not getattr(self, "_warned_stored_history", False):
            self._warned_stored_history = True
            logger.warning(
                "%s of this team keep a stored session. All callers of this server share it: "
                "leave the session out to keep them apart.",
                ", ".join(repr(members[key].name) for key in stored),
            )
        for key in set(members) - stored:  # a stored session keeps its own messages
            histories.setdefault(key, AsyncSafeState([]))
        try:
            with self._batch_item_histories(histories):
                yield
        finally:
            # An agent that the run made stays if a task keeps it (agent_config); the others' ids are free again.
            kept = set(members) | {id(task.agent) for task in self.tasks.values()}
            for key in set(histories) - kept:
                del histories[key]

    def _join_batch_item(self, agent):
        """Keep the messages of an agent that a batch item created in that item too."""
        agent_ids = getattr(self, "_batch_item_agent_ids", None)
        if agent_ids is not None:
            from ..agent.agent import _agents_with_private_history
            agent_ids.update(id(a) for a in _agents_with_private_history([agent]))

    def start_for_each(
        self,
        inputs,
        *,
        on_error="continue",
        output="silent",
        **kwargs,
    ):
        """Run this team once per input dict, interpolating ``{{key}}`` placeholders.

        Each input dict is applied as per-run ``variables`` (existing
        ``{{placeholder}}`` interpolation in task descriptions), so the original
        task templates are never permanently mutated.

        Args:
            inputs: List of dicts; each runs the team once with those variables.
            on_error: "continue" (default) collects errors per item and keeps
                going; "fail_fast" re-raises on the first failing item.
            output: Output preset forwarded to ``start`` (default "silent").
            **kwargs: Additional arguments forwarded to ``start``.

        Returns:
            dict with ``batch_id``, ``items`` (per-item ``index``/``input``/
            ``success``/``output``/``error``), ``outputs``, ``succeeded``,
            ``failed``, ``total`` and ``token_usage_total``.
        """
        if on_error not in ("continue", "fail_fast"):
            raise ValueError("on_error must be 'continue' or 'fail_fast'")

        # One sandbox for the whole batch. Without this the per-row start()
        # call provisions and destroys its own, so a 50-row batch paid for 50
        # sandboxes and no row could see what an earlier row wrote.
        if self._needs_tools_scope():
            with self._shared_tools_scope():
                return self.start_for_each(
                    inputs, on_error=on_error, output=output, **kwargs
                )

        batch_id = f"batch_{uuid.uuid4().hex[:12]}"
        # Hold the execution guard for the WHOLE batch so the per-item
        # self.variables / task-state mutations below can never interleave with a
        # competing run on another thread. The per-item start() re-enters the
        # guard on this same thread (see _guard_execution) rather than deadlocking.
        with self._guard_execution():
            saved_variables = self.variables
            saved_publications = getattr(self, "_task_variable_publications", None)
            base_variables = dict(saved_variables)
            self._restore_variable_inputs(base_variables)
            task_snapshot = self._snapshot_task_state()
            items = []
            try:
                for index, item_input in enumerate(inputs):
                    result = {"index": index, "input": item_input, "success": False,
                              "output": None, "error": None}
                    try:
                        item_vars = self._validate_batch_input(item_input, index)
                        self.variables = {**base_variables, **item_vars}
                        self._reset_task_state_for_item()
                        with self._batch_item_histories():
                            result["output"] = self.start(output=output, **kwargs)
                        self._raise_if_stopped()
                        result["success"] = True
                    except Exception as exc:  # noqa: BLE001
                        if on_error == "fail_fast":
                            raise
                        result["error"] = str(exc)
                    items.append(result)
            finally:
                self.variables = saved_variables
                self._task_variable_publications = saved_publications
                self._restore_task_state(task_snapshot)

        return self._build_batch_result(batch_id, items)

    async def astart_for_each(
        self,
        inputs,
        *,
        on_error="continue",
        **kwargs,
    ):
        """Async twin of :meth:`start_for_each` (sequential per-item execution)."""
        if on_error not in ("continue", "fail_fast"):
            raise ValueError("on_error must be 'continue' or 'fail_fast'")

        # One sandbox for the whole batch -- see start_for_each.
        if self._needs_tools_scope():
            with self._shared_tools_scope():
                return await self.astart_for_each(
                    inputs, on_error=on_error, **kwargs
                )

        batch_id = f"batch_{uuid.uuid4().hex[:12]}"
        # Hold the execution guard across the whole batch (see start_for_each).
        # astart_for_each runs items sequentially on this event-loop thread, so
        # the per-item astart() re-enters the guard on the same thread ident.
        with self._guard_execution():
            saved_variables = self.variables
            saved_publications = getattr(self, "_task_variable_publications", None)
            base_variables = dict(saved_variables)
            self._restore_variable_inputs(base_variables)
            task_snapshot = self._snapshot_task_state()
            items = []
            try:
                for index, item_input in enumerate(inputs):
                    result = {"index": index, "input": item_input, "success": False,
                              "output": None, "error": None}
                    try:
                        item_vars = self._validate_batch_input(item_input, index)
                        self.variables = {**base_variables, **item_vars}
                        self._reset_task_state_for_item()
                        with self._batch_item_histories():
                            result["output"] = await self.astart(**kwargs)
                        self._raise_if_stopped()
                        result["success"] = True
                    except Exception as exc:  # noqa: BLE001
                        if on_error == "fail_fast":
                            raise
                        result["error"] = str(exc)
                    items.append(result)
            finally:
                self.variables = saved_variables
                self._task_variable_publications = saved_publications
                self._restore_task_state(task_snapshot)

        return self._build_batch_result(batch_id, items)

    def set_state(self, key: str, value: Any) -> None:
        """Set a state value"""
        with self._state_lock:
            self._state[key] = value

    def get_state(self, key: str, default: Any = None) -> Any:
        """Get a state value"""
        return self._state.get(key, default)

    def update_state(self, updates: Dict) -> None:
        """Update multiple state values"""
        with self._state_lock:
            self._state.update(updates)

    def clear_state(self) -> None:
        """Clear all state values"""
        with self._state_lock:
            self._state.clear()
    
    # Convenience methods for enhanced state management
    def has_state(self, key: str) -> bool:
        """Check if a state key exists"""
        return key in self._state
    
    def get_all_state(self) -> Dict[str, Any]:
        """Get a copy of the entire state dictionary"""
        return self._state.copy()
    
    def delete_state(self, key: str) -> bool:
        """Delete a state key if it exists. Returns True if deleted, False if key didn't exist."""
        with self._state_lock:
            if key in self._state:
                del self._state[key]
                return True
            return False
    
    def increment_state(self, key: str, amount: float = 1, default: float = 0) -> float:
        """Increment a numeric state value. Creates the key with default if it doesn't exist."""
        with self._state_lock:
            current = self._state.get(key, default)
            if not isinstance(current, (int, float)):
                raise TypeError(f"Cannot increment non-numeric value at key '{key}': {type(current).__name__}")
            new_value = current + amount
            self._state[key] = new_value
            return new_value
    
    def append_to_state(self, key: str, value: Any, max_length: Optional[int] = None) -> List[Any]:
        """Append a value to a list state. Creates the list if it doesn't exist.
        
        Args:
            key: State key
            value: Value to append
            max_length: Optional maximum length for the list
            
        Returns:
            The updated list
            
        Raises:
            TypeError: If the existing value is not a list and convert_to_list=False
        """
        with self._state_lock:
            if key not in self._state:
                self._state[key] = []
            elif not isinstance(self._state[key], list):
                # Be explicit about type conversion for better user experience
                current_value = self._state[key]
                self._state[key] = [current_value]
            
            self._state[key].append(value)
            
            # Trim list if max_length is specified
            if max_length and len(self._state[key]) > max_length:
                self._state[key] = self._state[key][-max_length:]
            
            return self._state[key]
    
    def _team_state_payload(self, session_id: str) -> Dict[str, Any]:
        """Build the serialisable team-state payload for durable persistence."""
        with self._state_lock:
            state_copy = dict(self._state)
        return {
            "session_id": session_id,
            "user_id": self.user_id,
            "run_id": self.run_id,
            "state": state_copy,
            "agents": [agent.display_name for agent in self.agents],
            "process": self.process,
            # Task status and outputs, so a resumed team can SKIP work it has
            # already done. Without these the payload carried only the shared
            # _state dict, and a team that died on task 9 of 12 restarted from
            # task 1 -- re-paying for eight completed tasks. The snapshot helper
            # already existed for in-memory batch resets; this makes it durable.
            "tasks": self._serialisable_task_state(),
            # Task keys are POSITIONAL (0, 1, 2...), so a checkpoint from a
            # different team would restore by index and put task 3's output on a
            # different task 3 -- a resume that looks successful and is wrong.
            # The YAML workflow path already guards this with a definition
            # fingerprint; this is the same idea for a team.
            "tasks_fingerprint": self._task_set_fingerprint(),
            "tasks_fingerprint_version": 2,
        }

    def _task_set_fingerprint(self, *, include_synthetic_managers: bool = False) -> str:
        """Identify this team's task SET, so a checkpoint cannot cross teams.

        Covers the fields that change what a task actually *does* -- its name,
        full description, the agent that runs it, and its expected output. A
        truncated description or a name-only fingerprint would let a materially
        changed task keep the same fingerprint, so a restore would mark the
        changed task completed and skip the new work. The synthetic manager
        is created at runtime and does not identify the team definition.
        """
        import hashlib
        parts = []
        tasks = getattr(self, "tasks", {})
        for task_id in sorted(tasks, key=lambda k: str(k)):
            task = tasks[task_id]
            if not include_synthetic_managers and getattr(task, "_synthetic_manager_task", False) is True:
                continue
            agent = getattr(task, "agent", None)
            agent_name = getattr(agent, "name", None) or getattr(agent, "display_name", None) or ""
            parts.append("|".join([
                str(task_id),
                str(getattr(task, "name", "") or ""),
                str(getattr(task, "description", "") or ""),
                str(agent_name),
                str(getattr(task, "expected_output", "") or ""),
            ]))
        blob = "\n".join(parts)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]

    @staticmethod
    def _json_safe(value: Any, fallback: Any = None) -> Any:
        """Return ``value`` if it survives a JSON round-trip, else ``fallback``.

        A nested ``datetime``/``set``/``bytes``/custom object inside a dict or
        list result reaches the JSON encoder and fails the durable write, losing
        the WHOLE checkpoint rather than one field. Probing each field here keeps
        the rest of the checkpoint intact when one field is not portable.
        """
        try:
            json.dumps(value)
            return value
        except (TypeError, ValueError):
            return fallback

    def _serialisable_task_state(self) -> Dict[str, Any]:
        """``_snapshot_task_state`` reduced to what survives JSON.

        A task result may be a TaskOutput object; only its text is portable, and
        a half-serialised object that fails to write would lose the whole
        checkpoint rather than one field. Nested non-JSON values inside a dict
        or list result, or inside task variables, are dropped the same way.
        Runtime manager placeholders are recreated by the next run.
        """
        snapshot = {}
        tasks = getattr(self, "tasks", {})
        for task_id, state in self._snapshot_task_state().items():
            if getattr(tasks.get(task_id), "_synthetic_manager_task", False) is True:
                continue
            result = state.get("result")
            if result is not None and not isinstance(result, (str, int, float, bool, dict, list)):
                result = getattr(result, "raw", None) or str(result)
            # A dict/list result may still carry a nested non-JSON value; fall
            # back to its string form rather than forfeiting the checkpoint.
            if isinstance(result, (dict, list)):
                result = self._json_safe(result, fallback=str(result))
            variables = state.get("variables")
            if not isinstance(variables, dict):
                variables = {}
            variables = self._json_safe(variables, fallback={})
            snapshot[str(task_id)] = {
                "status": state.get("status"),
                "result": result,
                "retry_count": state.get("retry_count"),
                "variables": variables,
            }
        return snapshot

    def _restore_serialised_task_state(self, snapshot: Dict[str, Any]) -> int:
        """Re-apply a persisted task snapshot. Returns how many tasks matched.

        Tasks absent from this team are skipped rather than invented: a
        checkpoint from a DIFFERENT team definition must not silently
        half-restore, which would look like a resume and behave like a fresh run.
        """
        restored = 0
        tasks = getattr(self, "tasks", {})
        for task_id, state in (snapshot or {}).items():
            task = tasks.get(task_id)
            if task is None:
                for key, candidate in tasks.items():
                    if str(key) == str(task_id):
                        task = candidate
                        break
            if task is None or getattr(task, "_synthetic_manager_task", False) is True:
                continue
            if state.get("status") in ("failed", "in progress"):
                # Not finished: the resumed run starts this task again, with all its retries.
                state = {**state, "status": "not started", "result": None, "retry_count": 0}
            task.status = state.get("status") or getattr(task, "status", "not started")
            if task.status == "failed" and self.process == "workflow":
                task.status = "not started"  # a failed branch would block the task after the branches
            task.validation_feedback = None
            if state.get("result") is not None:
                # The checkpoint reduced a TaskOutput to text; a remaining task
                # that consumes this predecessor through workflow dependencies or
                # task.context reads result.raw (see process.py). Restoring a bare
                # string would raise AttributeError there, so rebuild a minimal
                # TaskOutput carrying the text instead.
                task.result = self._result_from_serialised(task, state["result"])
            elif "result" in state:
                task.result = None
            if state.get("retry_count") is not None:
                task.retry_count = state["retry_count"]
            if state.get("variables"):
                task.variables = state["variables"]
            restored += 1
        if restored:
            # A restored checkpoint is meant to be resumed, not reset.
            self._previous_run_finished = False
        return restored

    @staticmethod
    def _result_from_serialised(task: Any, value: Any) -> Any:
        """Rebuild a ``TaskOutput`` from a checkpointed result string.

        Consumers of a completed task read ``task.result.raw`` (dependency
        context, routing decisions). A restored plain string has no ``.raw``, so
        wrap it in a minimal ``TaskOutput`` preserving the text. A non-string
        (already a structured/portable value) is returned unchanged so nothing is
        lost. If ``TaskOutput`` cannot be constructed, fall back to the raw value
        rather than failing the whole restore.
        """
        if not isinstance(value, str):
            return value
        try:
            from ..main import TaskOutput
        except Exception:
            try:
                from ..output.models import TaskOutput
            except Exception:
                return value
        try:
            agent = getattr(task, "agent", None)
            agent_name = getattr(agent, "name", None) or getattr(agent, "display_name", None) or ""
            return TaskOutput(
                description=str(getattr(task, "description", "") or ""),
                raw=value,
                agent=str(agent_name),
                output_format="RAW",
            )
        except Exception:
            return value

    def save_session_state(self, session_id: str, include_memory: bool = True) -> bool:
        """Persist team session state for deterministic resume (Issue #3635).

        Writes the shared team ``_state`` (plus run bookkeeping) to the durable,
        project-scoped ``SessionStore`` — the same store single ``Agent`` resume
        uses — keyed deterministically by ``session_id``. This gives multi-agent
        runs the same locked, atomic, memory-independent continuity as a single
        agent: it works even with ``memory=False``.

        ``shared_memory`` is kept as an *optional enrichment* (not a gate) so
        legacy semantic-recall lookups still find the state when memory is on.

        Returns ``True`` when the durable write succeeded, ``False`` otherwise,
        so callers can tell whether a resumable state actually reached disk.
        """
        state_data = self._team_state_payload(session_id)

        # Primary, durable path: SessionStore (locked, atomic, memory-independent).
        durable_saved = False
        try:
            from ..session.store import get_default_session_store
            durable_saved = bool(
                get_default_session_store().update_session_metadata(
                    session_id, team_session_state=state_data
                )
            )
            if not durable_saved:
                logger.warning(
                    f"Durable team session save reported no write for {session_id}"
                )
        except Exception as e:  # never fail a completed run on save
            logger.warning(f"Durable team session save failed for {session_id}: {e}")

        # Optional enrichment: mirror into shared memory for semantic recall.
        if self.shared_memory and include_memory:
            try:
                self.shared_memory.store_short_term(
                    text=f"Session state for {session_id}",
                    metadata={
                        "type": "session_state",
                        "session_id": session_id,
                        "user_id": self.user_id,
                        "state_data": state_data,
                    },
                )
            except Exception as e:
                logger.warning("Shared-memory session enrichment failed for session %s: %s", session_id, e)

        return durable_saved

    def restore_session_state(self, session_id: str) -> bool:
        """Restore team session state for deterministic resume. Returns True if restored.

        Reads first from the durable ``SessionStore`` keyed by ``session_id``
        (no fuzzy search, no memory requirement). Falls back to the legacy
        ``shared_memory`` semantic lookup only for sessions written before this
        durable path existed, preserving backward compatibility.
        """
        # Primary, durable path: SessionStore lookup by exact session_id.
        try:
            from ..session.store import get_default_session_store
            store = get_default_session_store()
            if store.session_exists(session_id):
                metadata = store.get_session(session_id).metadata or {}
                state_data = metadata.get("team_session_state")
                if isinstance(state_data, dict) and "state" in state_data:
                    with self._state_lock:
                        self._state.update(state_data["state"])
                    # Completed tasks come back with their status and output, so
                    # the process layer's "skip anything already completed" logic
                    # sees them as done instead of re-running them.
                    saved_fp = state_data.get("tasks_fingerprint")
                    if saved_fp and saved_fp != self._task_set_fingerprint() and (
                        state_data.get("tasks_fingerprint_version") is not None
                        or saved_fp != self._task_set_fingerprint(include_synthetic_managers=True)
                    ):
                        # Unversioned checkpoints matched the full task layout,
                        # including every manager placeholder. Versioned ones
                        # must match the caller-defined tasks.
                        # Shared state is still restored -- it is keyed by name
                        # and safe -- but task outputs are NOT, because matching
                        # them by position across a changed task set would skip
                        # the wrong work.
                        logger.warning(
                            "Team session %s was saved against a different task set; "
                            "shared state restored but task outputs were not, so no "
                            "task will be wrongly skipped. Re-run from the start, or "
                            "resume with the team definition that saved it.",
                            session_id,
                        )
                        return True
                    self._restore_serialised_task_state(state_data.get("tasks") or {})
                    return True
        except Exception as e:
            logger.debug(f"Durable team session restore failed for {session_id}: {e}")

        # Legacy fallback: shared-memory semantic lookup (pre-#3635 sessions).
        if not self.shared_memory:
            return False

        results = self.shared_memory.search_short_term(
            query="type:session_state",
            limit=10  # Get more results to filter by session_id
        )

        # Filter results by session_id in metadata
        for result in results:
            metadata = result.get("metadata", {})
            if (metadata.get("type") == "session_state" and 
                metadata.get("session_id") == session_id):
                state_data = metadata.get("state_data", {})
                if "state" in state_data:
                    # Merge with existing state instead of replacing
                    with self._state_lock:
                        self._state.update(state_data["state"])
                    return True
        
        return False

    def _team_agents(self, *, include_synthetic_managers: bool = True) -> List[Agent]:
        """Agents that belong to this team, including task-only agents.

        Hierarchical runs inject a Manager agent on the synthetic manager task.
        That agent is not in ``self.agents``, but its decision calls still spend
        tokens for this team and must be included in usage reports.
        """
        seen = set()
        agents: List[Agent] = []
        candidates = list(self.agents or [])
        for task in (self.tasks or {}).values():
            if not include_synthetic_managers and getattr(task, "_synthetic_manager_task", False) is True:
                continue
            agent = getattr(task, "agent", None)
            if agent is not None:
                candidates.append(agent)
        for agent in candidates:
            key = getattr(agent, "_approval_scope_id", None) or id(agent)
            if key in seen:
                continue
            seen.add(key)
            agents.append(agent)
        return agents

    def _own_agent_names(self) -> set:
        """Names eligible for the legacy fallback when a usage record has no ID."""
        return {
            getattr(agent, "name", None)
            for agent in self._team_agents(include_synthetic_managers=False)
            if getattr(agent, "name", None)
        }

    def _own_agent_ids(self) -> set:
        """Stable per-instance identities of this instance's own agents.

        Used as the collision-free key for token-report scoping so two agents
        that share a display name (e.g. the default ``"Agent"``) are never
        merged. Falls back to names elsewhere when ids are unavailable.
        """
        return {
            getattr(agent, "_approval_scope_id", None)
            for agent in self._team_agents()
            if getattr(agent, "_approval_scope_id", None)
        }

    def _scoped_recent_interactions(
        self, own_names: set, own_ids: Optional[set] = None
    ) -> List[Dict[str, Any]]:
        """Return this instance's own recorded interactions, most-recent last.

        The process-wide collector keeps a bounded window of every agent's
        interactions; filter it to this instance's agents so per-model totals,
        interaction counts, and the detailed report never leak another
        concurrent instance's records. Filtering prefers the collision-free
        ``agent_id`` when present, falling back to the display name.
        """
        own_ids = own_ids or set()
        try:
            interactions = get_token_collector().get_recent_interactions(
                limit=get_token_collector()._max_recent
            )
        except Exception:
            interactions = get_token_collector().get_recent_interactions(limit=100)

        def _matches(i: Dict[str, Any]) -> bool:
            agent_id = i.get("agent_id")
            if agent_id is not None and own_ids:
                return agent_id in own_ids
            return i.get("agent") in own_names

        return [i for i in interactions if _matches(i)]

    def _scoped_token_summary(self) -> Dict[str, Any]:
        """Return the global token summary filtered to this instance's agents.

        The process-wide TokenCollector aggregates every agent in the process,
        so two concurrent PraisonAIAgents instances would otherwise read each
        other's totals. Scope every reported field — ``by_agent``, ``by_model``,
        ``total_interactions`` and the totals — to this instance's own agents so
        per-instance/per-tenant cost accounting reports only its own spend.
        Scoping prefers the collector's collision-free ``by_agent_id``
        breakdown; ``by_model`` and ``total_interactions`` are re-derived from
        this instance's own interaction records (the aggregate cannot be split
        by model per agent). Falls back to the unfiltered summary when this
        instance has no agents to scope by.
        """
        summary = get_token_collector().get_session_summary()
        own_names = self._own_agent_names()
        own_ids = self._own_agent_ids()
        by_agent = summary.get("by_agent", {})
        by_agent_id = summary.get("by_agent_id", {})
        # No agents to scope by (or nothing tracked yet): fall back to the
        # unfiltered summary rather than silently reporting zeros.
        if (not own_names and not own_ids) or (not by_agent and not by_agent_id):
            return summary

        # Prefer the collision-free per-identity breakdown; fall back to
        # name-based scoping when ids are unavailable (backward compatible).
        scoped_by_agent: Dict[str, Dict[str, int]] = {}
        if own_ids and by_agent_id:
            for key, entry in by_agent_id.items():
                name = entry.get("name") or key
                # Match by stable id (collision-free) OR by display name for
                # id-less buckets — e.g. the native OpenAI-client path records
                # ``agent`` without an ``agent_id``, so the collector keys that
                # bucket by name (``key == name``). Dropping those would zero out
                # real OpenAI usage even though the interaction and per-model
                # rows still show it (Greptile P1). We treat a bucket as id-less
                # when its key equals its own display name.
                is_id_match = key in own_ids
                is_idless_name_match = key == name and name in own_names
                if not (is_id_match or is_idless_name_match):
                    continue
                metrics = entry.get("metrics", {})
                if name in scoped_by_agent:
                    scoped_by_agent[name] = {
                        k: scoped_by_agent[name].get(k, 0) + v
                        for k, v in metrics.items()
                        if isinstance(v, (int, float))
                    }
                else:
                    scoped_by_agent[name] = dict(metrics)
        else:
            scoped_by_agent = {
                name: metrics for name, metrics in by_agent.items() if name in own_names
            }
        totals = {
            "input_tokens": 0, "output_tokens": 0, "cached_tokens": 0,
            "reasoning_tokens": 0, "audio_input_tokens": 0, "audio_output_tokens": 0,
            "total_tokens": 0,
        }
        for metrics in scoped_by_agent.values():
            for key, value in metrics.items():
                if isinstance(value, (int, float)):
                    totals[key] = totals.get(key, 0) + value

        # Re-derive per-model totals and the interaction count from this
        # instance's own records so they are not copied wholesale from the
        # process-global summary (which mixes in other instances' models and
        # counts). The collector's ``by_agent`` aggregate cannot be split by
        # model, so the per-interaction window is the correct source.
        own_interactions = self._scoped_recent_interactions(own_names, own_ids)
        by_model: Dict[str, Dict[str, int]] = {}
        for interaction in own_interactions:
            model = interaction.get("model")
            metrics = interaction.get("metrics") or {}
            if not model:
                continue
            bucket = by_model.setdefault(model, {})
            for key, value in metrics.items():
                if isinstance(value, (int, float)):
                    bucket[key] = bucket.get(key, 0) + value

        return {
            "total_interactions": len(own_interactions),
            "total_tokens": totals.get("total_tokens", 0),
            "total_metrics": totals,
            "by_model": by_model,
            "by_agent": scoped_by_agent,
        }

    def get_token_usage_summary(self) -> Dict[str, Any]:
        """Get a summary of token usage across this team's agents and tasks."""
        if not get_token_collector:
            return {"error": "Token tracking not available"}
        
        return self._scoped_token_summary()
    
    def get_detailed_token_report(self) -> Dict[str, Any]:
        """Get a detailed token usage report."""
        if not get_token_collector:
            return {"error": "Token tracking not available"}
        
        summary = self._scoped_token_summary()
        own_names = self._own_agent_names()
        own_ids = self._own_agent_ids()
        if own_names or own_ids:
            # Only surface this instance's own interactions so the detailed
            # report never exposes another concurrent instance's records.
            recent = self._scoped_recent_interactions(own_names, own_ids)[-20:]
        else:
            recent = get_token_collector().get_recent_interactions(limit=20)
        
        # Calculate cost estimates (example rates)
        cost_per_1k_input = 0.0005  # $0.0005 per 1K input tokens
        cost_per_1k_output = 0.0015  # $0.0015 per 1K output tokens
        
        total_metrics = summary.get("total_metrics", {})
        input_cost = (total_metrics.get("input_tokens", 0) / 1000) * cost_per_1k_input
        output_cost = (total_metrics.get("output_tokens", 0) / 1000) * cost_per_1k_output
        total_cost = input_cost + output_cost
        
        return {
            "summary": summary,
            "recent_interactions": recent,
            "cost_estimate": {
                "input_cost": f"${input_cost:.4f}",
                "output_cost": f"${output_cost:.4f}",
                "total_cost": f"${total_cost:.4f}",
                "note": "Cost estimates based on example rates"
            }
        }
    
    def _show_token_usage_if_asked(self) -> None:
        """Print the token summary after a run when an agent has ``metrics=True``."""
        if any(getattr(agent, 'metrics', False) for agent in self.agents):
            try:
                self.display_token_usage()
            except Exception as e:
                logger.debug(f"Could not auto-display token usage: {e}")

    def display_token_usage(self):
        """Display token usage in a formatted table."""
        if not get_token_collector:
            print("Token tracking not available")
            return
        
        summary = self._scoped_token_summary()
        
        print("\n" + "="*50)
        print("TOKEN USAGE SUMMARY")
        print("="*50)
        
        total_metrics = summary.get("total_metrics", {})
        print(f"\nTotal Interactions: {summary.get('total_interactions', 0)}")
        print(f"Total Tokens: {total_metrics.get('total_tokens', 0):,}")
        print(f"  - Input Tokens: {total_metrics.get('input_tokens', 0):,}")
        print(f"  - Output Tokens: {total_metrics.get('output_tokens', 0):,}")
        print(f"  - Cached Tokens: {total_metrics.get('cached_tokens', 0):,}")
        print(f"  - Reasoning Tokens: {total_metrics.get('reasoning_tokens', 0):,}")
        
        # By model
        by_model = summary.get("by_model", {})
        if by_model:
            print("\nUsage by Model:")
            for model, metrics in by_model.items():
                print(f"  {model}: {metrics.get('total_tokens', 0):,} tokens")
        
        # By agent
        by_agent = summary.get("by_agent", {})
        if by_agent:
            print("\nUsage by Agent:")
            for agent, metrics in by_agent.items():
                print(f"  {agent}: {metrics.get('total_tokens', 0):,} tokens")
        
        print("="*50 + "\n")
        
    def launch(self, path: str = '/agents', port: int = 8000, host: str = '127.0.0.1', debug: bool = False, protocol: str = "http"):
        """
        Launch all agents as a single API endpoint (HTTP) or an MCP server. 
        In HTTP mode, the endpoint accepts a query and processes it through all agents in sequence.
        In MCP mode, serving is delegated to the ``praisonai-mcp`` agent adapter
        (``serve_agents``), publishing ``ask_{agent_name}`` per agent plus
        ``list_agents`` — the same path used by ``Agent.launch(protocol="mcp")``.
        
        Args:
            path: API endpoint path (default: '/agents') for HTTP. Ignored in MCP mode.
            port: Server port (default: 8000)
            host: Server host (default: '127.0.0.1'; changed from '0.0.0.0' to
                avoid binding all interfaces by default — pass '0.0.0.0'
                explicitly to expose externally). Binding a non-loopback host
                without ``PRAISONAI_LAUNCH_AUTH_TOKEN`` set auto-generates and
                prints a one-time bearer token.
            debug: Enable debug mode for uvicorn (default: False)
            protocol: "http" to launch as FastAPI, "mcp" to serve over MCP via
                ``praisonai-mcp`` (install with ``pip install praisonai-mcp``).
            
        Returns:
            None
        """
        if protocol == "http":
            # Use centralized server registry
            from ..agent.chat_mixin import _chat_or_raise_if_cut

            if not self.agents:
                logger.warning("No agents to launch for HTTP mode. Add agents to the Agents instance first.")
                return
                
            # Try to import FastAPI dependencies - lazy loading
            try:
                import uvicorn
                from fastapi import FastAPI, HTTPException, Request
                from fastapi.responses import JSONResponse
                from pydantic import BaseModel
                import threading
                import time
                import asyncio # Ensure asyncio is imported for HTTP mode too
                
                # Define the request model here since we need pydantic
                class AgentQuery(BaseModel):
                    query: str
                    
            except ImportError as e:
                # Check which specific module is missing
                missing_module = str(e).split("No module named '")[-1].rstrip("'")
                display_error(f"Missing dependency: {missing_module}. Required for launch() method with HTTP mode.")
                logger.error(f"Missing dependency: {missing_module}. Required for launch() method with HTTP mode.")
                print(f"\nTo add API capabilities, install the required dependencies:")
                print(f"pip install {missing_module}")
                print("\nOr install all API dependencies with:")
                print("pip install 'praisonaiagents[api]'")
                return None

            # Fail-closed bind guard shared with Agent.launch: never serve
            # keyless on a non-loopback host. Applied only after the no-agents
            # and dependency guards above, so a launch that bails out cannot
            # mutate the process-wide launch token (which every route reads per
            # request) and retroactively 401 an already-running endpoint.
            host = _resolve_launch_host(host)
            
            # Thread-safe initialization of FastAPI app
            app, is_new = _server_registry.get_or_create_app(
                port, f"PraisonAI Agents API (Port {port})"
            )
            
            if is_new:
                # Add a root endpoint with a welcome message
                @app.get("/")
                async def root():
                    return {
                        "message": f"Welcome to PraisonAI Agents API on port {port}. See /docs for usage.",
                        "endpoints": _server_registry.list_routes(port)
                    }
                
                # Add healthcheck endpoint
                @app.get("/health")
                async def healthcheck():
                    return {
                        "status": "ok", 
                        "endpoints": _server_registry.list_routes(port)
                    }
            
            # Normalize path to ensure it starts with /
            if not path.startswith('/'):
                path = f'/{path}'
                
            # Generate a unique ID for this agent group's endpoint and reserve route atomically
            endpoint_id = str(uuid.uuid4())
            path, original_path = _server_registry.reserve_route(port, path, endpoint_id)
            if original_path is not None:
                logger.warning(f"Path '{original_path}' is already registered on port {port}. Please use a different path.")
                print(f"⚠️ Warning: Path '{original_path}' is already registered on port {port}.")
                logger.warning(f"Using '{path}' instead of '{original_path}'")
                print(f"🔄 Using '{path}' instead")
            
            # Define the endpoint handler
            @app.post(path)
            async def handle_query(request: Request, query_data: Optional[AgentQuery] = None):
                if not _authorise_launch_request(request):
                    raise HTTPException(status_code=401, detail="Unauthorized")
                # Handle both direct JSON with query field and form data
                if query_data is None:
                    try:
                        request_data = await request.json()
                        if "query" not in request_data:
                            raise HTTPException(status_code=400, detail="Missing 'query' field in request")
                        query = request_data["query"]
                    except Exception:
                        # Fallback to form data or query params
                        form_data = await request.form()
                        if "query" in form_data:
                            query = form_data["query"]
                        else:
                            raise HTTPException(status_code=400, detail="Missing 'query' field in request")
                else:
                    query = query_data.query
                
                try:
                    # Process the query sequentially through all agents
                    current_input = query
                    results = []
                    
                    for agent_instance in self.agents: # Corrected variable name to agent_instance
                        try:
                            # Use async version if available, otherwise use sync version
                            if asyncio.iscoroutinefunction(agent_instance.chat):
                                response = await agent_instance.achat(current_input, task_name=None, task_description=None, task_id=None)
                            else:
                                # Run sync function in a thread to avoid blocking
                                # Use copy_context_to_callable to propagate contextvars (needed for trace emission)
                                from ..trace.context_events import copy_context_to_callable
                                loop = asyncio.get_running_loop()
                                # Correctly pass current_input to the lambda for closure
                                response = await loop.run_in_executor(None, copy_context_to_callable(lambda ci=current_input: _chat_or_raise_if_cut(agent_instance, ci)))
                            
                            # Store this agent's result
                            results.append({
                                "agent": agent_instance.display_name,
                                "response": response
                            })
                            
                            # Use this response as input to the next agent
                            current_input = response
                        except Exception as e:
                            logger.error(f"Error with agent {agent_instance.display_name}: {str(e)}", exc_info=True)
                            results.append({
                                "agent": agent_instance.display_name,
                                "error": str(e)
                            })
                            # Decide error handling: continue with original input, last good input, or stop? 
                            # For now, let's continue with the last successful 'current_input' or original 'query' if first agent fails
                            # This part might need refinement based on desired behavior.
                            # If an agent fails, its 'response' might be None or an error string.
                            # current_input will carry that forward. Or, we could choose to halt or use last good input.
                    
                    # Return all results and the final output
                    return {
                        "query": query,
                        "results": results,
                        "final_response": current_input
                    }
                except Exception as e:
                    logger.error(f"Error processing query: {str(e)}", exc_info=True)
                    return JSONResponse(
                        status_code=500,
                        content={"error": f"Error processing query: {str(e)}"}
                    )
            
            print(f"🚀 Multi-Agent HTTP API available at http://{host}:{port}{path}")
            agent_names = ", ".join([agent.display_name for agent in self.agents])
            print(f"📊 Available agents for this endpoint ({len(self.agents)}): {agent_names}")
            
            # Create per-agent endpoints for individual agent access
            # This allows n8n and other tools to call specific agents
            agents_dict = {agent.display_name.lower().replace(' ', '_'): agent for agent in self.agents}
            
            # Add GET endpoint to list available agents
            @app.get(f"{path}/list")
            async def list_agents(request: Request):
                if not _authorise_launch_request(request):
                    raise HTTPException(status_code=401, detail="Unauthorized")
                return {
                    "agents": [
                        {"name": agent.display_name, "id": agent.display_name.lower().replace(' ', '_')}
                        for agent in self.agents
                    ]
                }
            
            # Add per-agent POST endpoints
            for agent_id, agent_instance in agents_dict.items():
                agent_path = f"{path}/{agent_id}"
                
                # Create a closure to capture the agent instance
                def create_agent_handler(agent):
                    async def handle_single_agent(request: Request):
                        if not _authorise_launch_request(request):
                            raise HTTPException(status_code=401, detail="Unauthorized")
                        try:
                            request_data = await request.json()
                            query = request_data.get("query", "")
                            if not query:
                                raise HTTPException(status_code=400, detail="Missing 'query' field")
                        except Exception:
                            raise HTTPException(status_code=400, detail="Invalid JSON body")
                        
                        try:
                            if asyncio.iscoroutinefunction(agent.chat):
                                response = await agent.achat(query)
                            else:
                                # Use copy_context_to_callable to propagate contextvars (needed for trace emission)
                                from ..trace.context_events import copy_context_to_callable
                                loop = asyncio.get_running_loop()
                                response = await loop.run_in_executor(None, copy_context_to_callable(lambda q=query: _chat_or_raise_if_cut(agent, q)))
                            
                            return {
                                "agent": agent.display_name,
                                "query": query,
                                "response": response
                            }
                        except Exception as e:
                            logger.error(f"Error with agent {agent.display_name}: {str(e)}", exc_info=True)
                            return JSONResponse(
                                status_code=500,
                                content={"error": f"Agent error: {str(e)}"}
                            )
                    return handle_single_agent
                
                # Register the endpoint
                app.post(agent_path)(create_agent_handler(agent_instance))
                _server_registry.register_route(port, agent_path, f"{endpoint_id}_{agent_id}")
            
            print(f"🔗 Per-agent endpoints: {', '.join([f'{path}/{aid}' for aid in agents_dict.keys()])}")
            
            # Start the server if it's not already running for this port
            if _server_registry.start_server_if_needed(port, host, log_level="debug" if debug else "info"):
                print(f"✅ FastAPI server started at http://{host}:{port}")
                print(f"📚 API documentation available at http://{host}:{port}/docs")
                
            endpoints = _server_registry.list_routes(port)
            print(f"🔌 Registered HTTP endpoints on port {port}: {', '.join(endpoints)}")
            
            # Keep the daemon server threads alive once the script finishes
            # (no source-text inspection of the caller).
            _server_registry.keep_alive_at_exit()
            return None

        elif protocol == "mcp":
            if not self.agents:
                logger.warning("No agents to launch for MCP mode. Add agents to the Agents instance first.")
                return

            # Delegate to the praisonai-mcp agent adapter so multi-agent MCP
            # serving shares one blessed entry point with the single-agent
            # Agent.launch(protocol="mcp") path (both go through serve_agents).
            # praisonai-mcp is an optional dependency imported lazily so core
            # keeps no hard dependency on it.
            try:
                from praisonai_mcp import serve_agents

                # Keep the call inside the ImportError guard: serve_agents()
                # lazily imports its transport backend, so a praisonai-mcp
                # installed without its optional transport extras surfaces the
                # missing dependency here rather than at the import line above.
                # Handling it in one place yields a single actionable install
                # message instead of an uncaught traceback.
                return serve_agents(self.agents, host=host, port=port)
            except ImportError:
                display_error("MCP serving requires the 'praisonai-mcp' package.")
                logger.error("MCP serving requires the 'praisonai-mcp' package.")
                print("\nTo add MCP capabilities, install: pip install praisonai-mcp")
                return None
        else:
            display_error(f"Invalid protocol: {protocol}. Choose 'http' or 'mcp'.")
            return None

    # =========================================================================
    # Planning Mode Properties and Methods
    # =========================================================================
    
    @property
    def current_plan(self):
        """Get the current plan."""
        return self._current_plan
    
    @property
    def todo_list(self):
        """Get the current todo list."""
        return self._todo_list
    
    def _create_agent_from_config(self, agent_config: dict) -> 'Agent':
        """
        Create an Agent from a configuration dictionary.
        
        Args:
            agent_config: Dict with keys like 'name', 'role', 'goal', 'backstory', 'llm', 'tools'
            
        Returns:
            Agent instance
        """
        from ..agent.agent import Agent
        
        agent = Agent(
            name=agent_config.get('name', 'TaskAgent'),
            role=agent_config.get('role'),
            goal=agent_config.get('goal'),
            backstory=agent_config.get('backstory'),
            llm=agent_config.get('llm'),
            tools=agent_config.get('tools'),
            output='verbose' if self.verbose >= 1 else 'silent',
        )
        if self.llm:
            agent._apply_default_llm(self.llm)
        # The user and the autonomy that the members of the team were given.
        agent._team_named_user = self._user_named
        agent.user_id = self.user_id
        if self._autonomy is not None and self._autonomy is not False and not agent.autonomy_enabled:
            agent._init_autonomy(self._autonomy)
        if self.tools_run_on is not None:
            # Its tools run where the team's run, not on the host.
            agent._made_from_task_config = True
            shared = dict(self._open_tools_sandboxes.get()).get(id(self))
            if shared is None:
                raise RuntimeError("The team's tools_run_on sandbox is not open; start the team to run this task.")
            shared.attach([agent])
        return agent
    
    def _get_planning_agent(self):
        """Lazy load PlanningAgent."""
        if self._planning_agent is None and self.planning:
            from ..planning import PlanningAgent
            self._planning_agent = PlanningAgent(
                llm=self.planning_llm,
                read_only=True,
                verbose=self.verbose,
                tools=self.planning_tools,
                reasoning=self.planning_reasoning
            )
        return self._planning_agent
    
    async def _create_plan(
        self,
        request: str = None,
        context: str = None,
        verbose: Optional[bool] = None,
    ):
        """
        Create an implementation plan.
        
        Args:
            request: The request/goal to plan for
            context: Optional additional context
            verbose: Optional per-call verbosity override
            
        Returns:
            Plan instance
        """
        planner = self._get_planning_agent()
        if planner is None:
            return None
            
        # Use first task description as request if not provided
        if request is None and self.tasks:
            first_task = list(self.tasks.values())[0]
            request = first_task.description
            
        from ..planning.planner import _accepts_verbose

        plan_kwargs = {
            "request": request,
            "agents": self.agents,
            "tasks": list(self.tasks.values()),
            "context": context,
        }
        if _accepts_verbose(planner.create_plan):
            plan_kwargs["verbose"] = verbose
        plan = await planner.create_plan(**plan_kwargs)
        
        self._current_plan = plan
        
        # Create todo list from plan
        from ..planning import TodoList
        self._todo_list = TodoList.from_plan(plan)
        
        return plan
    
    def _create_plan_sync(
        self,
        request: str = None,
        context: str = None,
        verbose: Optional[bool] = None,
    ):
        """
        Synchronous version of _create_plan.
        
        Args:
            request: The request/goal to plan for
            context: Optional additional context
            verbose: Optional per-call verbosity override
            
        Returns:
            Plan instance
        """
        planner = self._get_planning_agent()
        if planner is None:
            return None
            
        # Use first task description as request if not provided
        if request is None and self.tasks:
            first_task = list(self.tasks.values())[0]
            request = first_task.description
            
        from ..planning.planner import _accepts_verbose

        plan_kwargs = {
            "request": request,
            "agents": self.agents,
            "tasks": list(self.tasks.values()),
            "context": context,
        }
        if _accepts_verbose(planner.create_plan_sync):
            plan_kwargs["verbose"] = verbose
        plan = planner.create_plan_sync(**plan_kwargs)
        
        self._current_plan = plan
        
        # Create todo list from plan
        from ..planning import TodoList
        self._todo_list = TodoList.from_plan(plan)
        
        return plan
    
    async def _request_approval(self, plan):
        """
        Request approval for a plan.
        
        Args:
            plan: Plan to approve
            
        Returns:
            True if approved, False if rejected
        """
        if self.auto_approve_plan:
            plan.approve()
            return True
            
        from ..planning import ApprovalCallback
        callback = ApprovalCallback(auto_approve=self.auto_approve_plan)
        return await callback.async_call(plan)
    
    def _request_approval_sync(self, plan):
        """
        Synchronous version of _request_approval.
        
        Args:
            plan: Plan to approve
            
        Returns:
            True if approved, False if rejected
        """
        if self.auto_approve_plan:
            plan.approve()
            return True
            
        from ..planning import ApprovalCallback
        callback = ApprovalCallback(auto_approve=self.auto_approve_plan)
        return callback(plan)
    
    def get_plan_markdown(self) -> str:
        """
        Get the current plan as markdown.
        
        Returns:
            Markdown string or empty string if no plan
        """
        if self._current_plan:
            return self._current_plan.to_markdown()
        return ""
    
    def get_todo_markdown(self) -> str:
        """
        Get the current todo list as markdown.
        
        Returns:
            Markdown string or empty string if no todo list
        """
        if self._todo_list:
            return self._todo_list.to_markdown()
        return ""
    
    def update_plan_step_status(self, step_id: str, status: str) -> bool:
        """
        Update the status of a plan step.
        
        Args:
            step_id: ID of the step to update
            status: New status
            
        Returns:
            True if updated, False if not found
        """
        if self._current_plan:
            result = self._current_plan.update_step_status(step_id, status)
            # Sync todo list
            if self._todo_list:
                self._todo_list.sync_with_plan(self._current_plan)
            return result
        return False
    
    def _run_with_planning(self, *, show_progress: Optional[bool] = None):
        """
        Run tasks with planning mode enabled.
        
        This method:
        1. Creates a plan using PlanningAgent
        2. Generates a todo list from the plan
        3. Creates proper Task objects from plan steps
        4. Executes each task using the full Task execution system
           (with memory, callbacks, guardrails, structured output, etc.)
        5. Tracks progress as items are completed
        """
        if show_progress is None:
            show_progress = bool(self.verbose)

        console = None
        if show_progress:
            from rich.console import Console
            from rich.markdown import Markdown
            from rich.panel import Panel
            console = Console()

        def show(message):
            if console is not None:
                console.print(message)
        
        # Step 1: Create the plan
        show("\n[bold blue]📋 PLANNING PHASE[/bold blue]")
        show("[dim]Creating implementation plan...[/dim]\n")
        
        # Reset any plan tasks from a previous run so result collection never
        # reads stale executed tasks after a fallback/rejected plan.
        self._plan_tasks = None

        # Build request from tasks
        task_descriptions = [task.description for task in self.tasks.values()]
        request = " AND ".join(task_descriptions)

        plan = self._create_plan_sync(request=request, verbose=show_progress)
        
        if not plan:
            show("[yellow]⚠️ Planning failed, falling back to normal execution[/yellow]")
            self.run_all_tasks()
            self._plan_tasks = self.tasks
            return
        
        # Display the plan
        if console is not None:
            console.print(Panel(
                Markdown(plan.to_markdown()),
                title="[bold green]Generated Plan[/bold green]",
                border_style="green"
            ))
        
        # Step 2: Request approval if not auto-approve
        if not self.auto_approve_plan:
            approved = self._request_approval_sync(plan)
            if not approved:
                show("[red]❌ Plan rejected. Aborting execution.[/red]")
                self._plan_tasks = self.tasks
                return
        else:
            plan.approve()
            show("[green]✅ Plan auto-approved[/green]")
        
        # Step 3: Create todo list for tracking
        from ..planning import TodoList
        self._todo_list = TodoList.from_plan(plan)
        
        if console is not None:
            console.print("\n[bold blue]📝 TODO LIST[/bold blue]")
            console.print(Panel(
                Markdown(self._todo_list.to_markdown()),
                title="[bold cyan]Tasks to Complete[/bold cyan]",
                border_style="cyan"
            ))
        
        # Emit planning event for trace observers
        try:
            from ..trace.protocol import get_default_emitter, ActionEvent
            import time
            
            emitter = get_default_emitter()
            if emitter and emitter.enabled:
                emitter.emit(ActionEvent(
                    event_type="plan_created",
                    timestamp=time.time(),
                    agent_name="PlanningAgent",
                    metadata={"plan": self._todo_list.to_markdown()}
                ))
        except Exception:
            logger.debug("Could not emit plan_created trace event", exc_info=True)
        
        # Step 4: Create proper Task objects from plan steps
        show("\n[bold blue]🚀 EXECUTION PHASE[/bold blue]\n")

        # Store original tasks and build plan-step tasks via the shared helper
        # so start() and astart() always construct identical plan tasks.
        self._team_stopped = False
        self._graceful_after_stop = set()
        original_tasks = self.tasks.copy()
        from ..errors import BudgetExceededError

        self._build_plan_tasks(plan, original_tasks)
        
        # Step 5: Execute tasks using the proper Task execution system
        for i, (task_id, task) in enumerate(self.tasks.items()):
            # Update todo list progress
            if i < len(self._todo_list.items):
                item = self._todo_list.items[i]
                
                if console is not None:
                    # Display progress bar
                    progress = self._todo_list.progress
                    bar_length = 30
                    filled = int(bar_length * progress)
                    bar = "█" * filled + "░" * (bar_length - filled)
                    console.print(f"[dim]Progress: [{bar}] {progress * 100:.0f}%[/dim]")
                    
                    console.print(f"\n[bold]📌 Step {i + 1}/{len(self.tasks)}:[/bold] {task.description[:60]}...")
                    console.print(f"[dim]   Agent: {task.agent.display_name if task.agent else 'Unknown'}[/dim]")
                
                # Mark as in progress
                self._todo_list.start(item.id)
            
            # Execute using the full Task execution system
            # This includes: memory, callbacks, guardrails, structured output, retry logic
            try:
                self.run_task(task_id)
                
                if task.status == "completed":
                    if i < len(self._todo_list.items):
                        self._todo_list.complete(self._todo_list.items[i].id)
                    show("[green]   ✅ Completed[/green]")
                else:
                    show(f"[yellow]   ⚠️ Task status: {task.status}[/yellow]")
            except _TaskStopped:
                self._team_stopped = True
                break
            except (InterruptedError, BudgetExceededError, asyncio.CancelledError):
                self._restore_plan_tasks(original_tasks)
                raise
            except Exception as e:
                from ..secrets import redact_outbound
                show(f"[red]   ❌ Error: {redact_outbound(str(e))}[/red]")
                logger.error(f"Error executing plan task {task_id}: {e}")
        
        # Final progress
        if console is not None:
            completed_count = len([t for t in self.tasks.values() if t.status == "completed"])
            console.print(f"\n[bold green]🎉 EXECUTION COMPLETE[/bold green]")
            console.print(f"[dim]Progress: [{'█' * 30}] 100%[/dim]")
            console.print(f"[green]Completed {completed_count}/{len(self.tasks)} tasks![/green]\n")
        
        # Keep plan-step tasks/results under _plan_tasks for introspection,
        # then restore the user's original task set as the canonical self.tasks.
        self._restore_plan_tasks(original_tasks)

    def _restore_plan_tasks(self, original_tasks):
        self._plan_tasks = self.tasks
        self.tasks = original_tasks
        with self._task_id_lock:
            self.task_id_counter = (
                max(original_tasks.keys()) + 1 if original_tasks else 0
            )

    def _build_plan_tasks(self, plan, original_tasks):
        """Create Task objects from plan steps (shared by sync/async planning).

        Replaces ``self.tasks`` with plan-step tasks and returns the list of
        created tasks. ``original_tasks`` is used to inherit per-task config
        (memory, callbacks, guardrails, structured output).
        """
        from ..task import Task

        agent_map = {agent.display_name: agent for agent in self.agents}
        self.tasks = {}
        with self._task_id_lock:
            self.task_id_counter = 0

        plan_tasks = []
        step_to_task = {}
        for i, step in enumerate(plan.steps):
            agent = agent_map.get(step.agent, self.agents[0] if self.agents else None)
            if not agent:
                agent = self.agents[0] if self.agents else None
            if not agent:
                logger.error(f"No agents available for step: {step.description}")
                continue

            context = []
            for dep_id in step.dependencies:
                if dep_id.startswith("step_"):
                    try:
                        dep_index = int(dep_id.split("_")[1])
                        if dep_index < len(plan_tasks):
                            context.append(plan_tasks[dep_index])
                    except (ValueError, IndexError):
                        pass
                elif dep_id in step_to_task:
                    context.append(step_to_task[dep_id])

            original_task = None
            for orig_task in original_tasks.values():
                if orig_task.agent and orig_task.agent.display_name == agent.display_name:
                    original_task = orig_task
                    break

            task = Task(
                description=step.description,
                expected_output=f"Complete: {step.description}",
                agent=agent,
                name=f"Plan Step {i + 1}",
                tools=agent.tools if agent.tools else [],
                context=context if context else None,
                memory=original_task.memory if original_task else None,
                on_task_complete=original_task.callback if original_task else None,
                guardrails=original_task.guardrail if original_task else None,
                max_retries=(None if original_task is None or
                             getattr(original_task, "_inherit_team_retries", False)
                             else original_task.max_retries),
                retry_delay=original_task.retry_delay if original_task else 0.0,
                max_retry_delay=original_task.max_retry_delay if original_task else 300,
                output_json=original_task.output_json if original_task else None,
                output_pydantic=original_task.output_pydantic if original_task else None,
                config=original_task.config if original_task else {}
            )
            self.add_task(task)
            plan_tasks.append(task)
            step_to_task[step.id] = task
        return plan_tasks

    async def _arun_with_planning(self):
        """Async counterpart of ``_run_with_planning`` for the ``astart()`` path.

        Mirrors the sync planning flow (create plan → approval gate → todo list
        → execute plan-step tasks) minus the Rich console output, which is
        display-only and not required for async/headless entry points.
        """
        # Reset any plan tasks from a previous run so result collection never
        # reads stale executed tasks after a fallback/rejected plan.
        self._plan_tasks = None
        task_descriptions = [task.description for task in self.tasks.values()]
        request = " AND ".join(task_descriptions)

        plan = await self._create_plan(request=request)
        if not plan:
            logger.warning("Planning failed, falling back to normal execution")
            await self.arun_all_tasks()
            self._plan_tasks = self.tasks
            return

        if not self.auto_approve_plan:
            approved = await self._request_approval(plan)
            if not approved:
                logger.info("Plan rejected. Aborting execution.")
                self._plan_tasks = self.tasks
                return
        else:
            plan.approve()

        from ..planning import TodoList
        self._todo_list = TodoList.from_plan(plan)

        try:
            from ..trace.protocol import get_default_emitter, ActionEvent
            import time as _time
            emitter = get_default_emitter()
            if emitter and emitter.enabled:
                emitter.emit(ActionEvent(
                    event_type="plan_created",
                    timestamp=_time.time(),
                    agent_name="PlanningAgent",
                    metadata={"plan": self._todo_list.to_markdown()}
                ))
        except Exception:
            logger.debug("Could not emit plan_created trace event", exc_info=True)

        self._team_stopped = False
        self._graceful_after_stop = set()
        original_tasks = self.tasks.copy()
        from ..errors import BudgetExceededError

        self._build_plan_tasks(plan, original_tasks)

        for i, (task_id, task) in enumerate(list(self.tasks.items())):
            if i < len(self._todo_list.items):
                self._todo_list.start(self._todo_list.items[i].id)
            try:
                await self.arun_task(task_id)
                if task.status == "completed" and i < len(self._todo_list.items):
                    self._todo_list.complete(self._todo_list.items[i].id)
            except _TaskStopped:
                self._team_stopped = True
                break
            except (InterruptedError, BudgetExceededError, asyncio.CancelledError):
                self._restore_plan_tasks(original_tasks)
                raise
            except Exception as e:
                logger.error(f"Error executing plan task {task_id}: {e}")

        self._restore_plan_tasks(original_tasks)

    # Resource Lifecycle Management
    def close(self) -> None:
        """Close all agent resources and cleanup connections.
        
        This method ensures proper cleanup of:
        - Agent resources (connections, file handles)
        - Shared memory connections (SQLite, ChromaDB, MongoDB)
        - Context manager resources
        """
        from .._logging import get_logger
        logger = get_logger(__name__)
        
        # Close all agents
        for agent in self.agents:
            try:
                if hasattr(agent, 'close') and callable(agent.close):
                    agent.close()
                    logger.debug(f"Closed resources for agent: {agent.name}")
            except Exception as e:
                logger.warning(f"Agent {getattr(agent, 'name', 'unknown')} cleanup failed: {e}")
        
        # Close shared memory resources
        if hasattr(self, 'shared_memory') and self.shared_memory:
            try:
                if hasattr(self.shared_memory, 'close') and callable(self.shared_memory.close):
                    self.shared_memory.close()
                    logger.debug("Closed shared memory resources")
            except Exception as e:
                logger.warning(f"Shared memory cleanup failed: {e}")
        
        # Close context manager if initialized
        if hasattr(self, '_context_manager') and self._context_manager:
            try:
                if hasattr(self._context_manager, 'close') and callable(self._context_manager.close):
                    self._context_manager.close()
                    logger.debug("Closed context manager resources")
            except Exception as e:
                logger.warning(f"Context manager cleanup failed: {e}")

    # Spawn-Announce Protocol Implementation
    @staticmethod
    def _spawn_prompt(task: Any) -> str:
        """What a spawned agent is asked: the task's description, or the task as text."""
        return task.description if hasattr(task, 'description') else str(task)

    def _publish_spawned(self, spawned: SpawnedSubAgent) -> None:
        """Publish the spawn event. The caller holds ``_spawn_lock``."""
        self._event_bus.publish(
            EventType.SUBAGENT_SPAWNED.value,
            {
                "agent_id": spawned.agent_id,
                "task_id": spawned.task_id,
                "parent_id": self._team_id,
                "agent_name": getattr(spawned.agent, 'name', 'unknown'),
                "spawn_time": spawned.spawn_time,
                "metadata": spawned.metadata
            }
        )

    def spawn_sub_agent(
        self,
        agent: Agent,
        task: Any,
        completion_callback: Optional[Callable[[SubAgentCompletionEvent], Any]] = None,
        metadata: Optional[Dict[str, Any]] = None
    ) -> SpawnedSubAgent:
        """Spawn a sub-agent for non-blocking execution (sync version).
        
        Implements the SpawnAnnounceProtocol for efficient parallel sub-agent workflows.
        Integrates with existing handoff infrastructure to avoid code duplication.
        Uses threading.Thread for background execution.
        
        Note: For async contexts, use aspawn_sub_agent() which uses asyncio primitives.
        This method is safe to call from sync contexts only.
        """
        with self._spawn_lock:
            # Create unique IDs. agent_id keys self._spawned_agents, so retry on
            # the (rare) truncated-UUID collision rather than silently clobbering
            # an existing spawn record - the same guard the endpoint-path
            # generator uses.
            agent_id = f"{self._team_id}_{str(uuid.uuid4())[:8]}"
            while agent_id in self._spawned_agents:
                agent_id = f"{self._team_id}_{str(uuid.uuid4())[:8]}"
            task_id = f"task_{str(uuid.uuid4())[:8]}"
            
            # Ensure event bus is initialized
            if self._event_bus is None:
                self._event_bus = EventBus()
                # Subscribe to completion events for this team
                self._event_bus.subscribe(
                    self._handle_sub_agent_completion, 
                    [EventType.SUBAGENT_COMPLETED.value, EventType.SUBAGENT_ERROR.value]
                )
            
            # Create spawned agent record
            spawned = SpawnedSubAgent(
                agent_id=agent_id,
                task_id=task_id,
                agent=agent,
                task=task,
                spawn_time=time.time(),
                parent_id=self._team_id,
                metadata=metadata or {}
            )
            
            # Store spawn record and callback
            self._spawned_agents[agent_id] = spawned
            if completion_callback:
                self._completion_callbacks[agent_id] = completion_callback
            
            self._publish_spawned(spawned)

            # Start the sub-agent asynchronously
            import threading
            def _execute_sub_agent():
                from ..agent.chat_mixin import _chat_or_raise
                try:
                    # Execute the task with the sub-agent; a failed model call raises
                    prompt = self._spawn_prompt(task)
                    result = _chat_or_raise(agent, prompt, _method="start")

                    # Announce successful completion
                    self.announce_completion(agent_id, task_id, result, success=True)
                except Exception as e:
                    # Announce failure
                    self.announce_completion(agent_id, task_id, None, success=False, error=str(e))
            
            spawn_thread = threading.Thread(target=_execute_sub_agent, daemon=True)
            spawn_thread.start()
            
            logger.debug(f"Spawned sub-agent {agent_id} for task {task_id}")
            return spawned
    
    def announce_completion(
        self,
        agent_id: str,
        task_id: str,
        result: Any,
        success: bool = True,
        error: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None
    ) -> None:
        """Announce sub-agent completion via event bus (sync version).
        
        Note: For async contexts, use aannounce_completion() to avoid blocking the event loop.
        """
        with self._spawn_lock:
            # Create completion event
            completion_event = SubAgentCompletionEvent(
                agent_id=agent_id,
                task_id=task_id,
                result=result,
                success=success,
                error=error,
                parent_id=self._team_id,
                metadata=metadata or {}
            )
            
            # Store the completion event
            self._completion_events.append(completion_event)
            
            # Publish completion event via event bus
            if self._event_bus:
                event_type = EventType.SUBAGENT_COMPLETED.value if success else EventType.SUBAGENT_ERROR.value
                self._event_bus.publish(
                    event_type,
                    {
                        "agent_id": agent_id,
                        "task_id": task_id,
                        "parent_id": self._team_id,
                        "result": result,
                        "success": success,
                        "error": error,
                        "completion_time": completion_event.completion_time,
                        "metadata": completion_event.metadata
                    }
                )
            
            logger.debug(f"Announced completion for sub-agent {agent_id}: {'success' if success else 'error'}")
    
    def get_spawned_agents(self) -> List[SpawnedSubAgent]:
        """Get list of currently spawned sub-agents."""
        with self._spawn_lock:
            return list(self._spawned_agents.values())
    
    def wait_for_completions(
        self,
        timeout: Optional[float] = None,
        agent_ids: Optional[List[str]] = None
    ) -> List[SubAgentCompletionEvent]:
        """Wait for sub-agent completions (optional blocking method).

        By default this waits for the sub-agents still running and returns every
        retained completion, also those from before the call and after a timeout.
        A non-empty ``agent_ids`` limits both the wait and the result to those sub-agents.
        """
        import time as time_module
        start_time = time_module.time()

        # Read target agents inside lock to avoid race condition
        with self._spawn_lock:
            target_agents = agent_ids or list(self._spawned_agents.keys())
            if not target_agents:
                # Return retained history only for the default target selection.
                return list(self._completion_events) if agent_ids is None else []

        completed_agents = set()
        
        while True:
            # Check for completed agents
            with self._spawn_lock:
                for event in self._completion_events:
                    if event.agent_id in target_agents:
                        completed_agents.add(event.agent_id)
                # Finished agents leave _spawned_agents; their event may have
                # aged out of the bounded history, so don't wait on it forever
                completed_agents.update(a for a in target_agents if a not in self._spawned_agents)
                
                # Return if all target agents are completed
                if completed_agents >= set(target_agents):
                    return [e for e in self._completion_events if agent_ids is None or e.agent_id in target_agents]
            
            # Check timeout
            if timeout and (time_module.time() - start_time) > timeout:
                break
                
            # Brief sleep to avoid busy waiting
            time_module.sleep(0.1)
        
        # Return whatever completions we have
        with self._spawn_lock:
            return [e for e in self._completion_events if agent_ids is None or e.agent_id in target_agents]
    
    def _handle_sub_agent_completion(self, event: Event) -> None:
        """Internal handler for sub-agent completion events."""
        if event.data.get("parent_id") != self._team_id:
            return  # Not for this team
        
        agent_id = event.data.get("agent_id")
        if not agent_id:
            return
        
        # Call registered completion callback if any
        with self._spawn_lock:
            callback = self._completion_callbacks.get(agent_id)
            if callback:
                try:
                    completion_event = SubAgentCompletionEvent(
                        agent_id=agent_id,
                        task_id=event.data.get("task_id", ""),
                        result=event.data.get("result"),
                        success=event.data.get("success", False),
                        error=event.data.get("error"),
                        completion_time=event.data.get("completion_time", time.time()),
                        parent_id=event.data.get("parent_id"),
                        metadata=event.data.get("metadata", {})
                    )
                    callback(completion_event)
                except Exception as e:
                    logger.warning(f"Completion callback failed for agent {agent_id}: {e}")
            
            # Clean up completed agent
            if agent_id in self._spawned_agents:
                del self._spawned_agents[agent_id]
            if agent_id in self._completion_callbacks:
                del self._completion_callbacks[agent_id]

    # Async variants for asyncio-based orchestration (per AGENTS.md guidelines)
    
    async def aspawn_sub_agent(
        self,
        agent: Agent,
        task: Any,
        completion_callback: Optional[Callable[[SubAgentCompletionEvent], Any]] = None,
        metadata: Optional[Dict[str, Any]] = None
    ) -> SpawnedSubAgent:
        """Async version of spawn_sub_agent using asyncio primitives."""
        import asyncio
        
        # Guard shared spawn state with the single threading.RLock used by the
        # sync path (spawn_sub_agent/announce_completion). An asyncio.Lock would
        # not exclude the background spawn thread that mutates the same dicts, so
        # both paths must share one real thread lock. This critical section is
        # purely synchronous (no await), so holding the thread lock is safe.
        with self._spawn_lock:
            # Create unique IDs. agent_id keys self._spawned_agents, so retry on
            # the (rare) truncated-UUID collision rather than silently clobbering
            # an existing spawn record - the same guard the endpoint-path
            # generator uses.
            agent_id = f"{self._team_id}_{str(uuid.uuid4())[:8]}"
            while agent_id in self._spawned_agents:
                agent_id = f"{self._team_id}_{str(uuid.uuid4())[:8]}"
            task_id = f"task_{str(uuid.uuid4())[:8]}"
            
            # Ensure event bus is initialized
            if self._event_bus is None:
                self._event_bus = EventBus()
                # Subscribe to completion events for this team
                self._event_bus.subscribe(
                    self._handle_sub_agent_completion, 
                    [EventType.SUBAGENT_COMPLETED.value, EventType.SUBAGENT_ERROR.value]
                )
            
            # Create spawned agent record
            spawned = SpawnedSubAgent(
                agent_id=agent_id,
                task_id=task_id,
                agent=agent,
                task=task,
                spawn_time=time.time(),
                parent_id=self._team_id,
                metadata=metadata or {}
            )
            
            # Store spawn record and callback
            self._spawned_agents[agent_id] = spawned
            if completion_callback:
                self._completion_callbacks[agent_id] = completion_callback
            
            self._publish_spawned(spawned)

        # Execute sub-agent asynchronously using asyncio.create_task
        async def _aexecute_sub_agent():
            from ..agent.chat_mixin import _achat_or_raise
            from ..agent.tool_execution import leave_turn
            leave_turn()  # it outlives the turn that spawned it
            try:
                # Use agent's async start method; a failed model call raises
                prompt = self._spawn_prompt(task)
                result = await _achat_or_raise(agent, prompt, _method="astart")
                await self.aannounce_completion(agent_id, task_id, result, success=True)
            except Exception as e:
                logger.warning(f"Sub-agent {agent_id} failed: {e}")
                await self.aannounce_completion(agent_id, task_id, None, success=False, error=str(e))
        
        # Create task for background execution. Keep a strong reference until the
        # task finishes; the loop only holds a weak reference, so without this the
        # sub-agent run could be garbage-collected mid-execution.
        if not hasattr(self, '_bg_spawn_tasks'):
            self._bg_spawn_tasks = set()
        _bg_task = asyncio.create_task(_aexecute_sub_agent())
        self._bg_spawn_tasks.add(_bg_task)
        _bg_task.add_done_callback(self._bg_spawn_tasks.discard)
        
        logger.debug(f"Async spawned sub-agent {agent_id} for task {task_id}")
        return spawned

    async def aannounce_completion(
        self,
        agent_id: str,
        task_id: str,
        result: Any,
        success: bool = True,
        error: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None
    ) -> None:
        """Async version of announce_completion."""
        # Mutate shared completion state under the single threading.RLock shared
        # with the sync path — an asyncio.Lock would not exclude the background
        # spawn thread. The awaited publish happens outside the lock so we never
        # hold a thread lock across an await.
        with self._spawn_lock:
            # Create completion event
            completion_event = SubAgentCompletionEvent(
                agent_id=agent_id,
                task_id=task_id,
                result=result,
                success=success,
                error=error,
                parent_id=self._team_id,
                metadata=metadata or {}
            )
            
            # Store the completion event
            self._completion_events.append(completion_event)
            event_bus = self._event_bus
        
        # Publish completion event via event bus (use async if available)
        if event_bus:
            event_type = EventType.SUBAGENT_COMPLETED.value if success else EventType.SUBAGENT_ERROR.value
            payload = {
                "agent_id": agent_id,
                "task_id": task_id,
                "parent_id": self._team_id,
                "result": result,
                "success": success,
                "error": error,
                "completion_time": completion_event.completion_time,
                "metadata": completion_event.metadata
            }
            if hasattr(event_bus, 'publish_async'):
                await event_bus.publish_async(event_type, payload)
            else:
                # Fallback to sync publish
                event_bus.publish(event_type, payload)
        
        logger.debug(f"Async announced completion for sub-agent {agent_id}: {'success' if success else 'error'}")

    async def await_for_completions(
        self,
        timeout: Optional[float] = None,
        agent_ids: Optional[List[str]] = None
    ) -> List[SubAgentCompletionEvent]:
        """Async, event-driven version of wait_for_completions."""
        import asyncio
        
        # Capture the running loop here, in the coroutine's own frame (we ARE the
        # loop thread). check_completions() may run on a background spawn thread
        # (spawn_sub_agent publishes synchronously on a plain threading.Thread),
        # where asyncio.get_running_loop() would raise RuntimeError and the
        # completion signal would be silently dropped — hanging the awaiter.
        loop = asyncio.get_running_loop()
        
        # Read target agents under the single threading.RLock shared with the
        # sync path so a background spawn thread cannot mutate _spawned_agents
        # mid-read. These critical sections are synchronous (no await).
        with self._spawn_lock:
            target_agents = agent_ids or list(self._spawned_agents.keys())
        
        if not target_agents:
            # Return existing completions for the requested agents
            with self._spawn_lock:
                return [e for e in self._completion_events if not agent_ids or e.agent_id in agent_ids]
        
        # Use asyncio.Event for efficient waiting
        completion_event = asyncio.Event()
        completed_agents = set()
        
        def check_completions():
            """Check if all target agents are completed - THREAD-SAFE version."""
            with self._spawn_lock:
                events_snapshot = list(self._completion_events)
                # Finished agents whose event aged out of the bounded history
                completed_agents.update(a for a in target_agents if a not in self._spawned_agents)
            for event in events_snapshot:
                if event.agent_id in target_agents:
                    completed_agents.add(event.agent_id)
            
            if completed_agents >= set(target_agents):
                # Use call_soon_threadsafe() with the loop captured in the
                # coroutine's frame above, so this works whether check_completions
                # runs on the loop thread (initial check) or on a background spawn
                # thread (synchronous EventBus publish).
                loop.call_soon_threadsafe(completion_event.set)
        
        # Subscribe BEFORE the initial state check. If we checked first and then
        # subscribed, a sub-agent finishing on its background thread in that gap
        # would append its completion event AND publish it with no subscriber
        # attached — and the event bus does not replay past events, so the signal
        # would be lost and the awaiter would hang until timeout (or forever when
        # timeout is None). completion_handler re-snapshots the full completion
        # list under the lock, and Event.set() is idempotent, so subscribing
        # first is safe and simply re-checks state on every published completion.
        def completion_handler(event):
            if event.data.get("parent_id") == self._team_id:
                check_completions()

        subscriber_id = self._event_bus.subscribe(
            completion_handler,
            [EventType.SUBAGENT_COMPLETED.value, EventType.SUBAGENT_ERROR.value]
        ) if self._event_bus else None

        try:
            # Check initial state (covers completions that landed before we
            # subscribed); the subscription covers everything after.
            check_completions()

            if not completion_event.is_set():
                try:
                    # Wait for completion or timeout
                    await asyncio.wait_for(completion_event.wait(), timeout=timeout)
                except asyncio.TimeoutError:
                    pass
        finally:
            # Unsubscribe
            if subscriber_id and self._event_bus:
                self._event_bus.unsubscribe(subscriber_id)
        
        # Return completed events
        with self._spawn_lock:
            return [e for e in self._completion_events if agent_ids is None or e.agent_id in target_agents]

    def __enter__(self):
        """Context manager entry point for resource management."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit point - ensures resource cleanup."""
        self.close()

    async def __aenter__(self):
        """Async context manager entry point for resource management."""
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        """Async context manager exit point - ensures async resource cleanup."""
        from .._logging import get_logger
        logger = get_logger(__name__)
        
        # Close all agents async if they support it
        for agent in self.agents:
            try:
                if hasattr(agent, 'aclose') and callable(agent.aclose):
                    await agent.aclose()
                    logger.debug(f"Async closed resources for agent: {agent.name}")
                elif hasattr(agent, 'close') and callable(agent.close):
                    agent.close()
                    logger.debug(f"Closed resources for agent: {agent.name}")
            except Exception as e:
                logger.warning(f"Agent {getattr(agent, 'name', 'unknown')} async cleanup failed: {e}")
        
        # Close shared memory resources (async if supported)
        if hasattr(self, 'shared_memory') and self.shared_memory:
            try:
                if hasattr(self.shared_memory, 'aclose') and callable(self.shared_memory.aclose):
                    await self.shared_memory.aclose()
                    logger.debug("Async closed shared memory resources")
                elif hasattr(self.shared_memory, 'close') and callable(self.shared_memory.close):
                    self.shared_memory.close()
                    logger.debug("Closed shared memory resources")
            except Exception as e:
                logger.warning(f"Shared memory async cleanup failed: {e}")

# Backward compatibility aliases (silent - no deprecation warnings)
# AgentTeam is the primary name (v1.0+)
# AgentManager, Agents, PraisonAIAgents are silent aliases
AgentManager = AgentTeam
Agents = AgentTeam
PraisonAIAgents = AgentTeam
