from praisonaiagents._logging import get_logger
import asyncio
import threading
import time
import json
from typing import Dict, Optional, List, Any, AsyncGenerator
from pydantic import BaseModel, ConfigDict
from ..agent.agent import Agent
from ..errors import BudgetExceededError
from ..output.models import TaskOutput
from ..task.task import Task
from ..main import clean_triple_backticks, display_error
from ..run_outcome import AgentRunOutcome, RunStatus, validate_decision_string
from .manager_schema import ManagerInstructions
import csv
import os

logger = get_logger(__name__)


def task_choices(task) -> List[str]:
    """The names that the result of ``task`` can choose. A list starts only its first name."""
    routes = task.condition.values() if task.task_type == "decision" and isinstance(task.condition, dict) else ()
    names = [route[0] if isinstance(route, list) and route else route for route in routes]
    return [name for name in [*names, task.then_task, task.else_task] if isinstance(name, str)]


def find_branches(tasks) -> Dict[str, List[Task]]:
    """The branches: names that an earlier task can choose, each with the tasks that can choose it."""
    names, branches = [task.name for task in tasks], {}
    for i, task in enumerate(tasks):
        for name in dict.fromkeys(task_choices(task)):
            if name != task.name and (name in branches or name in names[i + 1:]):
                branches.setdefault(name, []).append(task)
    return branches


class LoopItems(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)
    items: List[Any]

class Process:
    DEFAULT_RETRY_LIMIT = 3  # Predefined retry limit in a common place
    # Legacy validation decisions - deprecated in favor of typed outcomes
    VALIDATION_FAILURE_DECISIONS = ["invalid", "retry", "failed", "error", "unsuccessful", "fail", "errors", "reject", "rejected", "incomplete"]  # Decision strings that trigger validation feedback

    def __init__(
        self,
        tasks: Dict[str, Task],
        agents: List[Agent],
        manager_llm: Optional[str | Dict[str, Any]] = None,
        verbose: bool = False,
        max_iter: int = 10,
        max_retries: int = 3,
        workflow_timeout: Optional[int] = None,  # seconds, None = no timeout
        output: Optional[str] = None,
    ):
        logger.debug(f"=== Initializing Process ===")
        logger.debug(f"Number of tasks: {len(tasks)}")
        logger.debug(f"Number of agents: {len(agents)}")
        manager_model = manager_llm.get("model") if isinstance(manager_llm, dict) else manager_llm
        logger.debug("Manager LLM: %s", manager_model)
        logger.debug(f"Max iterations: {max_iter}")

        self.tasks = tasks
        self.agents = agents
        self.manager_llm = manager_llm
        self.max_iter = max_iter
        self.max_retries = max_retries
        self.workflow_timeout = workflow_timeout
        self.task_retry_counter: Dict[str, int] = {} # Initialize retry counter
        self.workflow_finished = False # ADDED: Workflow finished flag
        self.workflow_cancelled = False # ADDED: Workflow cancellation flag for timeout
        self._state_lock_init = threading.Lock()  # Thread lock for synchronous shared-state updates
        self._state_lock = None # Lazy-initialized async lock for shared state protection
        self._open_loops: set = set()  # ids of loop tasks whose rows are running
        # Ids of every synthetic ``manager_task`` this Process has injected. Each
        # hierarchical() / ahierarchical() run adds a fresh manager via add_task
        # and never removes prior ones, so a re-run of the same team leaves stale
        # managers in self.tasks. Excluding all of them (not just the current one)
        # from total_tasks / delegable ids keeps completion reachable across runs.
        self._synthetic_manager_task_ids: set = set()
        # Set when hierarchical()/ahierarchical() builds the Manager agent so
        # decision LLM calls can be attributed to that agent in token reports.
        self._manager_agent = None
        
        # Resolve verbose from output= param (takes precedence) or legacy verbose= param
        if output is not None:
            # output= takes precedence over verbose=
            from ..config.presets import OUTPUT_PRESETS
            preset = OUTPUT_PRESETS.get(output, {})
            self._verbose = preset.get("verbose", False)
        else:
            # Backward compat: use legacy verbose= param
            self._verbose = verbose
        
        # Keep self.verbose as alias for backward compat
        self.verbose = self._verbose
        
        logger.debug(f"Verbose mode: {self._verbose}")

    async def _get_state_lock(self):
        """Get or create the async state lock (must be called from async context)."""
        if self._state_lock is None:
            with self._state_lock_init:  # Use existing threading.Lock for synchronization
                if self._state_lock is None:  # Double-check after acquiring
                    self._state_lock = asyncio.Lock()
        return self._state_lock

    def _trace_delegate(self, task_id, tasks_summary):
        """Record the manager's choice as a ``delegate`` hand-off (tracing on only)."""
        from ..trace.context_events import get_context_emitter
        emitter = get_context_emitter()
        if not emitter._enabled:
            return
        from ..workflows.diagram import task_node_id
        task = self.tasks[task_id]
        agent = getattr(getattr(task, "agent", None), "name", None)
        emitter.agent_handoff(
            "Manager",
            agent,
            reason=f"Manager delegated task {getattr(task, 'name', None) or task_id}",
            context_passed={
                "task_id": task_id,
                "task_status": [
                    {"task_id": t.get("task_id"), "name": t.get("name"),
                     "status": t.get("status"), "agent": t.get("agent")}
                    for t in tasks_summary
                ],
            },
            kind="delegate",
            node_id=task_node_id(self.tasks, task),
        )

    def _task_by_name(self, name):
        """Return the task whose name matches, or None. First-match, mirrors prior inline lookup."""
        return next((t for t in self.tasks.values() if t.name == name), None)

    def _follow_next_tasks(self, current_task, pending):
        """The first of ``next_tasks``; ``pending`` gets the names that are still owed a turn.

        ``next_tasks`` of a decision or loop task lists candidates. Of any other
        task it lists tasks that all run, one branch after the other. A later name
        that only leads back to this task is not a branch: it would never end.
        """
        if self._chooses(current_task) and current_task.when is None:
            return None  # only its condition starts a task
        name, *siblings = current_task.next_tasks
        if siblings and not self._picks_one(current_task):
            routes = self._routes(choices=False)
            for sibling in map(self._task_by_name, siblings):
                if sibling and sibling.name not in pending and sibling is not current_task and (
                        not self._leads_to(routes, sibling.name, current_task.name)):
                    sibling.status = "not started"
                    pending.append(sibling.name)
        return self._task_by_name(name)

    def _wait_for_branches(self, task, pending):
        """``task``, or first a pending branch that also leads to it: a join runs last."""
        others = [name for name in pending if name != task.name]
        if others:
            routes = self._forward_routes()
            if any(self._leads_to(routes, name, task.name) for name in others):
                if len(others) == len(pending):
                    task.status = "not started"
                    pending.append(task.name)
                return self._next_pending(pending)
        pending[:] = others
        return task

    def _next_pending(self, pending):
        """The next branch still owed a turn, or None. One that another branch leads to waits."""
        while pending:
            routes = self._forward_routes() if len(pending) > 1 else {}
            name = next(name for name in pending if not any(
                self._leads_to(routes, other, name) for other in pending if other != name))
            pending.remove(name)
            task = self._task_by_name(name)
            if task.status == "not started":
                return task
        return None

    def _unfinished_loop(self, current_task):
        """What the loop of ``current_task`` still has to run: a row, or the route of its condition."""
        for loop in self.tasks.values() if current_task else ():
            if loop.task_type == "loop" and loop.status != "completed" and getattr(loop, "_subtasks_created", False) and (
                    current_task is loop or current_task.name.startswith(loop.name + "_")):
                rows = [t for t in self.tasks.values() if t.name.startswith(loop.name + "_")]
                row = next((t for t in rows if t.status == "not started"), None)
                if row or (loop.condition and rows and all(t.status == "completed" for t in rows)):
                    return row or loop
        return None

    @staticmethod
    def _picks_one(task):
        return task.task_type in ("decision", "loop") or bool(task.condition)

    @staticmethod
    def _chooses(task):
        """Whether the result of ``task`` picks the next task."""
        return task is not None and (
            task.when is not None or (task.task_type == "decision" and bool(task.condition)))

    def _go_on(self, previous, next_task, pending):
        """The task to run after ``previous``, or None. ``next_task`` is its route, if it has one."""
        if not next_task and self._chooses(previous) and previous.when is None and previous.status == "failed":
            # A failed decision starts no branch, and repeats nothing: go on with the next plain task.
            tasks = list(self.tasks.values())
            branches = find_branches(tasks)
            next_task = next((t for t in tasks[tasks.index(previous) + 1:]
                              if t.name not in branches and t.status == "not started"), None)
        if not next_task:
            waiting = self._unfinished_loop(previous) or self._next_pending(pending)
            if not waiting and self._chooses(previous):
                logger.info("The workflow ends here: %r chose no task. Not started: %s", previous.name,
                            [t.name for t in self.tasks.values() if t.status == "not started"])
            return waiting
        task = self._wait_for_branches(next_task, pending)
        if previous.name in task.previous_tasks:
            # The last of ``previous_tasks`` counts as the input of a task.
            task.previous_tasks.remove(previous.name)
            task.previous_tasks.append(previous.name)
        elif task is next_task and getattr(previous, "_loop_rows", None):
            task.previous_tasks.append(previous.name)  # reached by a condition
        return task

    def _routes(self, choices=True):
        """The names each task can go on to. Without ``choices``, only where it always goes to all of them."""
        routes = {}
        for task in self.tasks.values():
            if task.name in routes:
                continue  # a name means the first task that has it
            following = routes[task.name] = []
            if choices or not (self._picks_one(task) or self._has_when_routing(task)):
                following += task.next_tasks or []
            if choices:
                for route in task.condition.values() if isinstance(task.condition, dict) else ():
                    following += route if isinstance(route, list) else [route]
                following += [task.then_task, task.else_task]
        return {name: [n for n in following if n in routes] for name, following in routes.items()}

    def _forward_routes(self):
        """:meth:`_routes` without those that lead back, such as a retry, so that it has no cycle."""
        rank = {}
        starts = [t.name for t in sorted(self.tasks.values(), key=lambda t: not t.is_start)]
        # The first pass ranks tasks by the routes that are always taken. Where a workflow
        # enters a retry loop at two places, this tells the retry from the way forward.
        for choices in (False, True):
            routes, forward, done = self._routes(choices), {}, {}
            for start in starts:
                path = [start]
                while path:
                    name = path[-1]
                    if name not in forward:
                        forward[name] = []
                        routes[name] = iter(sorted(
                            routes[name], key=lambda n: -rank[n]) if choices else routes[name][::-1])
                    for following in routes[name]:
                        if following not in done and following in forward:
                            continue  # still on the path: it leads back
                        forward[name].append(following)
                        if following not in done:
                            path.append(following)
                            break
                    else:
                        done.setdefault(name, len(done))
                        path.pop()
            rank = done
        return forward

    @staticmethod
    def _leads_to(routes, name, target):
        """Whether ``routes`` go from the task ``name`` to ``target``."""
        seen, names = set(), [name]
        while names:
            name = names.pop()
            if name not in seen:
                seen.add(name)
                if target in routes[name]:
                    return True
                names += routes[name]
        return False

    def _hierarchical_excluded_task_ids(self):
        # A new Process may receive the same team's tasks after a prior run.
        # Persist the marker on the placeholder rather than infer it by name.
        return self._synthetic_manager_task_ids | {
            task_id for task_id, task in self.tasks.items()
            if getattr(task, "_synthetic_manager_task", False) is True
        }

    @staticmethod
    def _close_manager_task(manager_task, status, summary):
        """Give a synthetic manager_task its final status and a result.

        The placeholder is never executed, so no model text exists for it. It
        still appears in the team's ``task_results``; a plain summary there keeps
        ``result.raw`` readable for every completed entry.
        """
        manager_task.status = status
        manager_task.result = TaskOutput(
            description=manager_task.description,
            raw=summary,
            agent=getattr(manager_task.agent, "name", None) or "Manager",
        )

    def _close_previous_manager_tasks(self, current_task_id):
        """Settle placeholders left by earlier runs of the same team.

        A new run resets every task, but nothing will ever run an old
        placeholder, so it must not be reported as pending or as a failure.
        """
        for task_id in self._hierarchical_excluded_task_ids() - {current_task_id}:
            if task_id in self.tasks:
                self._close_manager_task(
                    self.tasks[task_id], "completed", "Manager of an earlier run of this team."
                )

    def _manager_summary(self):
        excluded = self._hierarchical_excluded_task_ids()
        statuses = [task.status for task_id, task in self.tasks.items() if task_id not in excluded]
        return f"Manager finished: {statuses.count('completed')} of {len(statuses)} tasks completed."

    def _create_llm_instance(self):
        """Create and return a configured LLM instance for manager tasks."""
        from ..llm import LLM
        if isinstance(self.manager_llm, dict):
            llm = LLM(**{"temperature": 0.7, **self.manager_llm})
        else:
            llm = LLM(model=self.manager_llm, temperature=0.7)
        manager = getattr(self, "_manager_agent", None)
        if manager is not None:
            llm.set_current_agent(
                getattr(manager, "display_name", None) or getattr(manager, "name", None),
                agent_id=getattr(manager, "_approval_scope_id", None),
            )
        return llm

    def _process_validation_outcome(
        self, 
        decision_str: str, 
        current_task, 
        elapsed_s: float = 0.0
    ) -> AgentRunOutcome:
        """
        Process validation decision using typed outcomes.
        
        Converts legacy validation decision strings to typed AgentRunOutcome
        for structured error handling and exhaustive matching.
        
        Args:
            decision_str: Raw validation decision string from LLM
            current_task: Task that performed the validation
            elapsed_s: Execution time for the validation
            
        Returns:
            AgentRunOutcome with typed status and structured metadata
        """
        # Convert decision string to typed status
        status = validate_decision_string(decision_str)
        
        # Extract task and agent context
        agent_name = current_task.agent.name if current_task and current_task.agent else "unknown"
        task_name = current_task.name if current_task else "unknown"
        
        # Find the task that was validated
        validated_task = None
        rejected_output = None
        
        if current_task:
            # Find the task that produced the output being validated
            if current_task.previous_tasks:
                # For validation tasks, typically validate the most recent previous task
                prev_task_name = current_task.previous_tasks[-1]
                validated_task = self._task_by_name(prev_task_name)
            elif current_task.context:
                # If no previous_tasks, check context for the validated task
                for ctx_task in reversed(current_task.context):
                    if getattr(ctx_task, "result", None) and ctx_task.name != current_task.name:
                        validated_task = ctx_task
                        break
            
            if validated_task and validated_task.result:
                rejected_output = validated_task.result.raw
        
        # Create structured context
        context = {
            "validation_response": decision_str,
            "validation_details": current_task.result.raw if current_task and current_task.result else None,
            "rejected_output": rejected_output,
            "validator_task": task_name,
            "validated_task": validated_task.name if validated_task else None,
        }
        
        # Create appropriate outcome based on status
        if status == "success":
            return AgentRunOutcome.success(
                output=current_task.result.raw if current_task and current_task.result else "",
                elapsed_s=elapsed_s,
                agent_name=agent_name,
                run_id=getattr(current_task, 'run_id', None),
                context=context,
            )
        elif status == "timeout":
            return AgentRunOutcome.timeout(
                error=f"Validation timed out: {decision_str}",
                elapsed_s=elapsed_s,
                agent_name=agent_name,
                run_id=getattr(current_task, 'run_id', None),
                context=context,
            )
        elif status == "cancelled":
            return AgentRunOutcome.cancelled(
                error=f"Validation was cancelled: {decision_str}",
                elapsed_s=elapsed_s,
                agent_name=agent_name,
                run_id=getattr(current_task, 'run_id', None),
                context=context,
            )
        elif status == "invalid_output":
            return AgentRunOutcome.invalid_output(
                error=f"Validation failed: {decision_str}",
                elapsed_s=elapsed_s,
                agent_name=agent_name,
                run_id=getattr(current_task, 'run_id', None),
                context=context,
            )
        else:  # status == "failure"
            return AgentRunOutcome.failure(
                error=f"Validation failed: {decision_str}",
                error_category="validation",
                elapsed_s=elapsed_s,
                agent_name=agent_name,
                run_id=getattr(current_task, 'run_id', None),
                context=context,
            )

    def _parse_manager_instructions(self, response, ManagerInstructions):
        """Parse LLM response and return ManagerInstructions instance.
        
        Args:
            response: String response from LLM
            ManagerInstructions: Pydantic model class for validation
            
        Returns:
            ManagerInstructions instance
            
        Raises:
            Exception: If parsing fails
        """
        try:
            # Models without a native JSON mode often wrap the object in a
            # ```json fence; strip it as clean_json_output does for tasks.
            text = clean_triple_backticks(response) if isinstance(response, str) else response
            parsed_json = json.loads(text)
            return ManagerInstructions(**parsed_json)
        except (json.JSONDecodeError, ValueError, TypeError) as e:
            raise Exception(f"Failed to parse response: {response}") from e

    def _create_loop_subtasks(self, loop_task: Task, decision_mode: bool = False):
        """Create subtasks for a loop task from input file.
        
        Args:
            loop_task: The loop task to create subtasks for
            decision_mode: If True, create decision-type subtasks with conditions (for start tasks)

        Returns:
            The new tasks, one for each row. Empty when there are none or the file cannot be read.
        """
        new_tasks = []
        if not loop_task.input_file:
            logger.warning(f"_create_loop_subtasks called for {loop_task.name} but no input_file specified")
            return new_tasks
            
        try:
            file_ext = os.path.splitext(loop_task.input_file)[1].lower()

            if file_ext == ".csv":
                with open(loop_task.input_file, "r", encoding="utf-8-sig") as f:
                    reader = csv.reader(f, quotechar='"', escapechar='\\')
                    previous_task = None
                    task_count = 0

                    for i, row in enumerate(reader):
                        if not row:  # Skip empty rows
                            continue

                        # Handle Q&A pairs with potential commas
                        task_desc = row[0].strip() if row else ""
                        if len(row) > 1:
                            question = row[0].strip()
                            answer = ",".join(field.strip() for field in row[1:])
                            task_desc = f"Question: {question}\nAnswer: {answer}"

                        if not task_desc:  # Skip rows with empty content
                            continue

                        task_count += 1
                        logger.debug(f"Creating subtask from CSV row {i+1}: {task_desc}")

                        # Configure task based on decision_mode
                        if decision_mode:
                            # For start tasks: create decision-type tasks with conditions and inherited next_tasks
                            inherited_next_tasks = loop_task.next_tasks if loop_task.next_tasks else []
                            row_name = f"{loop_task.name}_{task_count}" if loop_task.name else task_desc
                            row_task = Task(
                                description=f"{loop_task.description}\n{task_desc}" if loop_task.description else task_desc,
                                agent=loop_task.agent,
                                name=row_name,
                                expected_output=getattr(loop_task, 'expected_output', None),
                                on_task_complete=loop_task.callback,  # Inherit callback from parent loop task
                                is_start=(task_count == 1),
                                task_type="decision",  # Change to decision type for start tasks
                                next_tasks=inherited_next_tasks,  # Inherit parent's next tasks
                                condition={
                                    "done": inherited_next_tasks if inherited_next_tasks else [],
                                    "retry": [row_name],
                                    "exit": []  # Empty list for exit condition
                                }
                            )
                        else:
                            # For regular loop tasks: create basic task-type subtasks
                            row_task = Task(
                                description=f"{loop_task.description}\n{task_desc}" if loop_task.description else task_desc,
                                agent=loop_task.agent,
                                name=f"{loop_task.name}_{task_count}" if loop_task.name else task_desc,
                                expected_output=getattr(loop_task, 'expected_output', None),
                                on_task_complete=loop_task.callback,  # Inherit callback from parent loop task
                                is_start=(task_count == 1),
                                task_type="task"
                            )
                        
                        self.tasks[row_task.id] = row_task
                        new_tasks.append(row_task)

                        if previous_task:
                            previous_task.next_tasks = [row_task.name]
                            if decision_mode:
                                previous_task.condition["done"] = [row_task.name]  # Use "done" consistently for decision tasks
                        previous_task = row_task

                    logger.info(f"Created {task_count} subtasks from CSV file for {loop_task.name}")
            else:
                # Handle text files
                with open(loop_task.input_file, "r", encoding="utf-8-sig") as f:
                    lines = f.read().splitlines()
                    previous_task = None
                    for i, line in enumerate(lines):
                        if not line.strip():  # Skip empty lines
                            continue
                        
                        # Configure task based on decision_mode
                        if decision_mode:
                            # For start tasks: create tasks with conditions 
                            row_task = Task(
                                description=f"{loop_task.description}\n{line.strip()}" if loop_task.description else line.strip(),
                                agent=loop_task.agent,
                                name=f"{loop_task.name}_{i+1}" if loop_task.name else line.strip(),
                                expected_output=getattr(loop_task, 'expected_output', None),
                                on_task_complete=loop_task.callback,  # Inherit callback from parent loop task
                                is_start=(i == 0),
                                task_type="task",
                                condition={
                                    "complete": ["next"],
                                    "retry": ["current"]
                                }
                            )
                        else:
                            # For regular loop tasks: create basic tasks
                            row_task = Task(
                                description=f"{loop_task.description}\n{line.strip()}" if loop_task.description else line.strip(),
                                agent=loop_task.agent,
                                name=f"{loop_task.name}_{i+1}" if loop_task.name else line.strip(),
                                expected_output=getattr(loop_task, 'expected_output', None),
                                on_task_complete=loop_task.callback,  # Inherit callback from parent loop task
                                is_start=(i == 0),
                                task_type="task"
                            )
                        
                        self.tasks[row_task.id] = row_task
                        new_tasks.append(row_task)

                        if previous_task:
                            previous_task.next_tasks = [row_task.name]
                            if decision_mode:
                                previous_task.condition["complete"] = [row_task.name]
                        previous_task = row_task

                    logger.info(f"Created {len(new_tasks)} subtasks from text file for {loop_task.name}")

            if new_tasks and loop_task.next_tasks:
                # Connect last subtask to loop task's next tasks
                last_task = new_tasks[-1]
                if decision_mode:
                    # For decision mode, ensure the last task points to parent's next tasks
                    if not last_task.next_tasks:
                        last_task.next_tasks = loop_task.next_tasks
                else:
                    last_task.next_tasks = loop_task.next_tasks

            # The rows run in place of the loop, so they stand before the tasks
            # that follow it: a team returns the result of the last task.
            keys = list(self.tasks)
            position = next((i for i, key in enumerate(keys) if self.tasks[key] is loop_task), len(keys))
            row_ids = {row.id for row in new_tasks}
            for key in keys[position + 1:]:
                if key not in row_ids:
                    self.tasks[key] = self.tasks.pop(key)

        except Exception as e:
            logger.error(f"Failed to create subtasks for loop task {loop_task.name}: {e}")
            import traceback
            traceback.print_exc()
            # Mark task as failed to ensure error is visible
            loop_task.status = "failed"
            loop_task._last_error = e  # the team reports it in task_errors
            if hasattr(loop_task, 'result') and loop_task.result is None:
                from ..output.models import TaskOutput
                loop_task.result = TaskOutput(
                    description=loop_task.description or "",
                    raw=f"Failed to read input file: {e}",
                    agent=getattr(loop_task.agent, "name", None) or "",
                )
            for row in new_tasks:  # rows read before the error must not run alone
                self.tasks.pop(row.id, None)
            return []
        return new_tasks

    def _reached_mid_loop(self, task: Task) -> bool:
        """True for a loop that is not the start task; that one is expanded before the first cycle."""
        return task.task_type == "loop" and (
            getattr(task, "_loop_rows", None) is not None or not getattr(task, "_subtasks_created", False)
        )

    def _enter_loop(self, loop_task: Task) -> Optional[Task]:
        """First row of a loop reached in mid-workflow, or None when its rows are done.

        The last row leads back to the loop, so the loop gets its status and
        result before the tasks after it run.
        """
        if loop_task.id in self._open_loops:
            self._open_loops.discard(loop_task.id)
            done = [row for row in loop_task._loop_rows if row.status == "completed"]
            loop_task.status = "completed" if done else "failed"
            loop_task.result = done[-1].result if done else None
            return None

        if getattr(loop_task, "_loop_rows", None) is None:
            loop_task.input_file = loop_task.input_file or "tasks.csv"
            loop_task.name = loop_task.name or f"loop_{loop_task.id}"  # its last row names it
            rows = self._create_loop_subtasks(loop_task)
            if not rows:
                if loop_task.status != "failed":
                    logger.warning("Loop task %s: %s has no rows", loop_task.name, loop_task.input_file)
                    loop_task.status = "completed"
                return None
            rows[-1].next_tasks = [loop_task.name]
            loop_task._loop_rows = rows
            loop_task._subtasks_created = True

        for row in loop_task._loop_rows:
            row.status = "not started"
        loop_task.status = "in progress"
        self._open_loops.add(loop_task.id)
        return loop_task._loop_rows[0]

    def _task_after_loop(self, loop_task: Task) -> Optional[Task]:
        """Task that follows a finished loop: when-routing, condition["done"], then next_tasks."""
        if self._has_when_routing(loop_task):
            routed = self._resolve_when_routing(loop_task)
            if routed or not loop_task.next_tasks:
                return routed
        target = (loop_task.condition or {}).get("done", loop_task.next_tasks)
        name = next(iter(target), None) if isinstance(target, (list, tuple)) else target
        next_task = self._task_by_name(name) if name else None
        if next_task:
            next_task.status = "not started"
        return next_task

    def _build_routing_context(self, current_task: Task) -> Dict[str, Any]:
        """Build a variable context for evaluating a task's `when` condition.

        Combines the task's structured result (json_dict / pydantic fields) with
        the raw output so expressions like ``{{score}} > 80`` can resolve, and
        exposes the raw text as ``previous_output``.
        """
        context: Dict[str, Any] = {}
        result = getattr(current_task, "result", None)
        if result is not None:
            try:
                context.update(result.to_dict())
            except Exception:
                logger.debug("Task %r result.to_dict() failed; routing on raw output only",
                             getattr(current_task, "name", None), exc_info=True)
            context["previous_output"] = getattr(result, "raw", "")
        return context

    def _has_when_routing(self, task: Task) -> bool:
        """True if the task uses the unified when/then_task/else_task routing."""
        return task.when is not None or task.then_task is not None or task.else_task is not None

    def _resolve_when_routing(self, current_task: Task) -> Optional[Task]:
        """Resolve the next Task via the unified `when`/`then_task`/`else_task`
        routing on the current task. Returns None if no such routing applies."""
        if current_task.when is None and current_task.then_task is None and current_task.else_task is None:
            return None
        if self._chooses(current_task) and current_task.status == "failed":
            # A failed ``when`` counts as false, and a failed decision chose nothing.
            next_name = current_task.else_task if current_task.when is not None else None
        else:
            next_name = current_task.get_next_task(self._build_routing_context(current_task))
        if not next_name:
            return None
        next_task = next((t for t in self.tasks.values() if t.name == next_name), None)
        if next_task:
            next_task.status = "not started"
            logger.debug(f"Routing to {next_task.name} based on when-condition: {current_task.when}")
        else:
            logger.warning(f"when-routing target '{next_name}' not found among tasks")
        return next_task

    def _build_task_context(self, current_task: Task) -> str:
        """Build context for a task based on its retain_full_context setting"""
        # Check if we have validation feedback to include
        if current_task.validation_feedback:
            feedback = current_task.validation_feedback
            context = f"\nPrevious attempt failed validation with reason: {feedback['validation_response']}"
            if feedback.get('validated_task'):
                context += f"\nValidated task: {feedback['validated_task']}"
            if feedback.get('validation_details'):
                context += f"\nValidation feedback: {feedback['validation_details']}"
            if feedback.get('rejected_output'):
                context += f"\nRejected output: {feedback['rejected_output']}"
            context += "\nPlease try again with a different approach based on this feedback.\n"
            # Clear the feedback after including it to prevent it from persisting
            current_task.validation_feedback = None
            
            # If we have validation feedback but no previous tasks context, return just the feedback
            if not (current_task.previous_tasks or current_task.context):
                return context
            # Otherwise, append the regular context
            context += "\nInput data from previous tasks:"
        elif not (current_task.previous_tasks or current_task.context):
            return ""
        else:
            context = "\nInput data from previous tasks:"
        
        if current_task.retain_full_context:
            # Original behavior: include all previous tasks
            for prev_name in current_task.previous_tasks:
                prev_task = self._task_by_name(prev_name)
                if prev_task and prev_task.result:
                    context += f"\n{prev_name}: {prev_task.result.raw}"
                    
            # Add data from context tasks
            if current_task.context:
                for ctx_task in current_task.context:
                    if isinstance(ctx_task, str):
                        context += f"\n{ctx_task}"
                    elif isinstance(ctx_task, list):
                        context += f"\n{', '.join(str(item) for item in ctx_task)}"
                    elif hasattr(ctx_task, 'result') and ctx_task.result and ctx_task.name != current_task.name:
                        line = f"\n{ctx_task.name}: {ctx_task.result.raw}"
                        if line not in context:  # it may also be a previous task
                            context += line
        else:
            # New behavior: only include the most recent previous task
            if current_task.previous_tasks:
                # Get the most recent previous task (last in the list)
                prev_name = current_task.previous_tasks[-1]
                prev_task = self._task_by_name(prev_name)
                if prev_task and prev_task.result:
                    context += f"\n{prev_name}: {prev_task.result.raw}"
                    
            # For context tasks, still include the most recent one
            if current_task.context:
                # Get the most recent context task with a result
                for ctx_task in reversed(current_task.context):
                    if isinstance(ctx_task, str):
                        context += f"\n{ctx_task}"
                        break
                    elif isinstance(ctx_task, list):
                        context += f"\n{', '.join(str(item) for item in ctx_task)}"
                        break
                    elif hasattr(ctx_task, 'result') and ctx_task.result and ctx_task.name != current_task.name:
                        line = f"\n{ctx_task.name}: {ctx_task.result.raw}"
                        if line not in context:  # it may also be a previous task
                            context += line
                        break  # Only include the most recent one
                        
        return context
    
    async def _set_workflow_finished(self, value: bool):
        """Thread-safe setter for workflow_finished flag."""
        lock = await self._get_state_lock()
        async with lock:
            self.workflow_finished = value

    def _find_next_not_started_task(self) -> Optional[Task]:
        """Fallback mechanism to find the next 'not started' task."""
        fallback_attempts = 0
        temp_current_task = None
        
        # Clear previous task context before finding next task
        # NOTE: Fixed to only clear _execution_context instead of mutating descriptions
        for task in self.tasks.values():
            if hasattr(task, '_execution_context'):
                task._execution_context = None
        
        branches = find_branches(list(self.tasks.values()))
        while fallback_attempts < self.max_retries and not temp_current_task:
            fallback_attempts += 1
            logger.debug(f"Fallback attempt {fallback_attempts}: Trying to find next 'not started' task.")
            for task_candidate in self.tasks.values():
                if task_candidate.status == "not started" and task_candidate.name not in branches:
                    # Check if there's a condition path to this task
                    current_conditions = task_candidate.condition or {}
                    leads_to_task = any(
                        task_value for task_value in current_conditions.values() 
                        if isinstance(task_value, (list, str)) and task_value
                    )
                    
                    if not leads_to_task and not task_candidate.next_tasks:
                        continue  # Skip if no valid path exists
                    
                    # Fix TOCTOU bug: Move the entire check-and-increment inside the lock
                    with self._state_lock_init:
                        current_count = self.task_retry_counter.get(task_candidate.id, 0)
                        if current_count < self.max_retries:
                            self.task_retry_counter[task_candidate.id] = current_count + 1
                            temp_current_task = task_candidate
                            logger.debug(f"Fallback attempt {fallback_attempts}: Found 'not started' task: {temp_current_task.name}, retry count: {self.task_retry_counter[temp_current_task.id]}")
                            return temp_current_task # Return the found task immediately
                        else:
                            logger.debug(f"Max retries ({self.max_retries}) reached for task {task_candidate.name} in fallback mode, marking as failed.")
                            task_candidate.status = "failed"
            if not temp_current_task:
                logger.debug(f"Fallback attempt {fallback_attempts}: No 'not started' task found within retry limit.")
        return None # Return None if no task found after all attempts

    async def _get_manager_instructions_with_fallback_async(self, manager_task, manager_prompt, ManagerInstructions):
        """Async version of getting manager instructions with fallback"""
        try:
            # First try structured output (OpenAI compatible)
            logger.info("Attempting structured output...")
            return await self._get_structured_response_async(manager_task, manager_prompt, ManagerInstructions)
        except (BudgetExceededError, InterruptedError):
            raise
        except Exception as e:
            logger.info(f"Structured output failed: {e}, falling back to JSON mode...")
            # Fallback to regular JSON mode
            try:
                # Generate JSON structure description from Pydantic model
                try:
                    schema = ManagerInstructions.model_json_schema()
                    props_desc = ", ".join([f'"{k}": <{v.get("type", "any")}>' for k, v in schema.get('properties', {}).items()])
                    required_props = schema.get('required', [])
                    required_props_str = ', '.join(f'"{p}"' for p in required_props)
                    required_desc = f" (required: {required_props_str})" if required_props else ""
                    json_structure_desc = "{" + props_desc + "}"
                    enhanced_prompt = manager_prompt + f"\n\nIMPORTANT: Respond with valid JSON only, using this exact structure: {json_structure_desc}{required_desc}"
                except Exception as schema_error:
                    logger.warning(f"Could not generate schema for ManagerInstructions: {schema_error}. Using hardcoded prompt.")
                    # Fallback to hardcoded prompt if schema generation fails
                    enhanced_prompt = manager_prompt + "\n\nIMPORTANT: Respond with valid JSON only, using this exact structure: {\"task_id\": <int>, \"agent_name\": \"<string>\", \"action\": \"<execute or stop>\"}"
                
                return await self._get_json_response_async(manager_task, enhanced_prompt, ManagerInstructions)
            except (BudgetExceededError, InterruptedError):
                raise
            except Exception as fallback_error:
                error_msg = f"Both structured output and JSON fallback failed: {fallback_error}"
                logger.error(error_msg, exc_info=True)
                raise Exception(error_msg) from fallback_error

    def _get_manager_instructions_with_fallback(self, manager_task, manager_prompt, ManagerInstructions):
        """Sync version of getting manager instructions with fallback"""
        # Create LLM instance with the manager_llm
        llm = self._create_llm_instance()
        
        try:
            # Use LLM with output_pydantic for structured output
            logger.info("Attempting structured output...")
            response = llm.get_response(
                prompt=manager_prompt,
                system_prompt=manager_task.description,
                output_pydantic=ManagerInstructions,
                verbose=False,
            )
            
            # Parse the response and validate with Pydantic
            return self._parse_manager_instructions(response, ManagerInstructions)
                
        except (BudgetExceededError, InterruptedError):
            raise
        except Exception as e:
            logger.info(f"Structured output failed: {e}, falling back to JSON mode...")
            # Fallback to regular JSON mode with explicit JSON instructions
            try:
                # Generate JSON structure description from Pydantic model
                try:
                    schema = ManagerInstructions.model_json_schema()
                    props_desc = ", ".join([f'"{k}": <{v.get("type", "any")}>' for k, v in schema.get('properties', {}).items()])
                    required_props = schema.get('required', [])
                    required_props_str = ', '.join(f'"{p}"' for p in required_props)
                    required_desc = f" (required: {required_props_str})" if required_props else ""
                    json_structure_desc = "{" + props_desc + "}"
                    enhanced_prompt = manager_prompt + f"\n\nIMPORTANT: Respond with valid JSON only, using this exact structure: {json_structure_desc}{required_desc}"
                except Exception as schema_error:
                    logger.warning(f"Could not generate schema for ManagerInstructions: {schema_error}. Using hardcoded prompt.")
                    # Fallback to hardcoded prompt if schema generation fails
                    enhanced_prompt = manager_prompt + "\n\nIMPORTANT: Respond with valid JSON only, using this exact structure: {\"task_id\": <int>, \"agent_name\": \"<string>\", \"action\": \"<execute or stop>\"}"
                
                response = llm.get_response(
                    prompt=enhanced_prompt,
                    system_prompt=manager_task.description,
                    output_json=True,
                    verbose=False,
                )
                
                # Parse JSON and validate with Pydantic
                return self._parse_manager_instructions(response, ManagerInstructions)
            except (BudgetExceededError, InterruptedError):
                raise
            except Exception as fallback_error:
                error_msg = f"Both structured output and JSON fallback failed: {fallback_error}"
                logger.error(error_msg, exc_info=True)
                raise Exception(error_msg) from fallback_error

    async def _get_structured_response_async(self, manager_task, manager_prompt, ManagerInstructions):
        """Async version of structured response"""
        # Create LLM instance with the manager_llm
        llm = self._create_llm_instance()
        
        # Use async get_response with output_pydantic
        response = await llm.get_response_async(
            prompt=manager_prompt,
            system_prompt=manager_task.description,
            output_pydantic=ManagerInstructions,
            verbose=False,
        )
        
        # Parse the response and validate with Pydantic
        return self._parse_manager_instructions(response, ManagerInstructions)

    async def _get_json_response_async(self, manager_task, enhanced_prompt, ManagerInstructions):
        """Async version of JSON fallback response"""
        # Create LLM instance with the manager_llm
        llm = self._create_llm_instance()
        
        response = await llm.get_response_async(
            prompt=enhanced_prompt,
            system_prompt=manager_task.description,
            output_json=True,
            verbose=False,
        )
        
        # Parse JSON and validate with Pydantic
        return self._parse_manager_instructions(response, ManagerInstructions)

    async def _check_all_tasks_completed(self) -> bool:
        """Check if all tasks are completed and handle workflow completion.
        
        Returns:
            bool: True if all tasks are completed and workflow should exit, False otherwise.
        """
        if all(task.status == "completed" for task in self.tasks.values()):
            logger.info("All tasks are completed.")
            await self._set_workflow_finished(True)
            return True
        return False
    
    def _check_all_tasks_completed_sync(self) -> bool:
        """Synchronous version of _check_all_tasks_completed.
        
        Returns:
            bool: True if all tasks are completed and workflow should exit, False otherwise.
        """
        if all(task.status == "completed" for task in self.tasks.values()):
            logger.info("All tasks are completed.")
            # Use thread-safe setter for sync context
            self._set_workflow_finished_sync(True)
            return True
        return False
    
    def _set_workflow_finished_sync(self, value: bool):
        """Thread-safe setter for workflow_finished flag in sync context."""
        with self._state_lock_init:
            self.workflow_finished = value

    def _workflow_iter_limit(self) -> int:
        """Iteration ceiling for workflow()/aworkflow().

        ``max_iter`` guards decision/loop cycles; it must not also cap the number
        of distinct tasks in a plain linear workflow, so the task count is added
        on top of it.
        """
        return self.max_iter + len(self.tasks)

    def _warn_workflow_iter_limit(self) -> None:
        """Make a bounded workflow exit visible instead of silently dropping tasks."""
        # "not started" also covers tasks reset for rerun, so report them as pending.
        pending = [t.name for t in self.tasks.values() if t.status == "not started"]
        logger.warning(
            "Max iteration limit %s reached with %d task(s) pending: %s. "
            "Raise AgentTeam(max_iter=...) if this workflow legitimately has more steps.",
            self._workflow_iter_limit(), len(pending), pending[:5],
        )

    def _unconditional_routes(self) -> Dict[str, List[str]]:
        """Unconditional transitions per task (excluding decision/when choices)."""
        tasks_by_name: Dict[str, Task] = {}
        for task in self.tasks.values():
            if task.name and task.name not in tasks_by_name:
                tasks_by_name[task.name] = task

        routes_no_choices = self._routes(choices=False)
        unconditional: Dict[str, List[str]] = {}
        for name, task in tasks_by_name.items():
            if self._chooses(task):
                unconditional[name] = []
                continue
            targets: List[str] = []
            if self._has_when_routing(task) and task.then_task in tasks_by_name:
                targets.append(task.then_task)
            elif task.task_type == "loop":
                after = (task.condition or {}).get("done", task.next_tasks)
                first = next(iter(after), None) if isinstance(after, (list, tuple)) else after
                if first in tasks_by_name:
                    targets.append(first)
            elif task.next_tasks:
                first, *siblings = task.next_tasks
                if first in tasks_by_name:
                    targets.append(first)
                if siblings and not self._picks_one(task):
                    targets.extend(
                        s for s in siblings
                        if s in tasks_by_name and s != name
                        and not self._leads_to(routes_no_choices, s, name)
                    )
            unconditional[name] = list(dict.fromkeys(targets))
        return unconditional

    def _warn_unconditional_cycles(self) -> None:
        """Warn if tasks form an unconditional cycle with no decision or ``when`` task."""
        routes = self._unconditional_routes()
        pos: Dict[str, int] = {}  # >= 0: stack index (visiting), -1: done
        stack: List[str] = []
        reported: set = set()

        for start in routes:
            if start in pos:
                continue
            pos[start] = len(stack)
            stack.append(start)
            frames = [(start, iter(routes[start]))]
            while frames:
                node, neighbors = frames[-1]
                nxt = next(neighbors, None)
                if nxt is None:
                    frames.pop()
                    stack.pop()
                    pos[node] = -1
                elif pos.get(nxt, -1) >= 0:
                    cycle_nodes = stack[pos[nxt]:]
                    key = frozenset(cycle_nodes)
                    if key not in reported:
                        reported.add(key)
                        logger.warning(
                            "Workflow cycle %s has no decision or when-condition to exit; "
                            "it will run until the iteration limit (%d). "
                            "Add a decision task with a condition (or a 'when' condition) to break the loop.",
                            " -> ".join([*cycle_nodes, nxt]),
                            self._workflow_iter_limit(),
                        )
                elif nxt not in pos:
                    pos[nxt] = len(stack)
                    stack.append(nxt)
                    frames.append((nxt, iter(routes[nxt])))

    @staticmethod
    def _log_workflow_exit(decision_str: str, pending: List[str]) -> None:
        """Log a decision exit (which stops the entire workflow, including pending branches)."""
        if pending:
            logger.info(
                "Workflow exit condition met on decision: %s "
                "(ending whole workflow; skipping pending branches: %s)",
                decision_str, pending,
            )
        else:
            logger.info(f"Workflow exit condition met on decision: {decision_str}")

    async def aworkflow(self) -> AsyncGenerator[str, None]:
        """Async version of :meth:`workflow`.

        Routing notes:
        - A decision task whose matched ``condition`` resolves to ``"exit"``
          (or an empty target such as ``[]`` / ``""``) ends the entire team
          workflow immediately, including any other pending fan-out branches.
        - An unconditional cycle (a cycle of tasks with no ``decision`` or
          ``when`` task) logs a warning before running and will otherwise
          execute until ``max_iter + len(tasks)`` is reached.
        """
        logger.debug("=== Starting Async Workflow ===")
        current_iter = 0  # Track how many times we've looped
        workflow_start = time.monotonic()  # For timeout enforcement
        # Build workflow relationships first
        logger.debug("Building workflow relationships...")
        for task in self.tasks.values():
            if task.next_tasks:
                for next_task_name in task.next_tasks:
                    next_task = self._task_by_name(next_task_name)
                    # Skip AgentTeam's inferred navigation-only link between
                    # independent async tasks so they stay parallel.
                    if next_task and getattr(next_task, "_navigation_only_prev", None) != task.name:
                        next_task.previous_tasks.append(task.name)
                        logger.debug(f"Added {task.name} as previous task for {next_task_name}")

        # Find start task
        logger.debug("Finding start task...")
        start_task = None
        for task_id, task in self.tasks.items():
            if task.is_start:
                start_task = task
                logger.debug(f"Found marked start task: {task.name} (id: {task_id})")
                break

        if not start_task:
            start_task = list(self.tasks.values())[0]
            logger.debug(f"No start task marked, using first task: {start_task.name}")

        # If loop type and no input_file, default to tasks.csv
        if start_task and start_task.task_type == "loop" and not start_task.input_file:
            start_task.input_file = "tasks.csv"

        # --- If loop + input_file, read file & create tasks using consolidated helper
        # Mirrors the sync workflow() pre-expansion so async workflows with a
        # CSV-driven loop start task run once per row instead of a single time.
        if start_task and start_task.task_type == "loop" and getattr(start_task, "input_file", None):
            try:
                parent_loop_task = start_task
                parent_input_file = parent_loop_task.input_file
                self._create_loop_subtasks(parent_loop_task, decision_mode=True)
                subtasks = [
                    t for t in self.tasks.values()
                    if t.name.startswith(parent_loop_task.name + "_")
                ]
                if subtasks:
                    parent_loop_task.status = "completed"
                    parent_loop_task._subtasks_created = True
                    start_task = next((t for t in subtasks if t.is_start), subtasks[0])
                    logger.info(f"Created {len(subtasks)} tasks from: {parent_input_file}")
            except Exception as e:
                logger.error(f"Failed to read file tasks: {e}")

        self._warn_unconditional_cycles()
        current_task = start_task
        visited_tasks = set()
        pending = []  # branches of a fan-out that have not run yet

        while current_task:
            current_iter += 1
            if current_iter > self._workflow_iter_limit():
                self._warn_workflow_iter_limit()
                break

            # Enforce workflow timeout if set
            if self.workflow_timeout is not None:
                elapsed = time.monotonic() - workflow_start
                if elapsed > self.workflow_timeout:
                    logger.warning(f"Workflow timeout ({self.workflow_timeout}s) exceeded after {elapsed:.1f}s, cancelling workflow.")
                    self.workflow_cancelled = True
                    break

            # ADDED: Check workflow finished flag at the start of each cycle
            if self.workflow_finished:
                logger.info("Workflow finished early as all tasks are completed.")
                break
                
            # ADDED: Check workflow cancellation flag
            if self.workflow_cancelled:
                logger.warning("Workflow has been cancelled, stopping task execution.")
                break

            # Add task summary at start of each cycle
            logger.debug(f"""
=== Workflow Cycle {current_iter} Summary ===
Total tasks: {len(self.tasks)}
Outstanding tasks: {sum(1 for t in self.tasks.values() if t.status != "completed")}
Completed tasks: {sum(1 for t in self.tasks.values() if t.status == "completed")}
Tasks by status:
- Not started: {sum(1 for t in self.tasks.values() if t.status == "not started")}
- In progress: {sum(1 for t in self.tasks.values() if t.status == "in_progress")}
- Completed: {sum(1 for t in self.tasks.values() if t.status == "completed")}
Tasks by type:
- Loop tasks: {sum(1 for t in self.tasks.values() if t.task_type == "loop")}
- Decision tasks: {sum(1 for t in self.tasks.values() if t.task_type == "decision")}
- Regular tasks: {sum(1 for t in self.tasks.values() if t.task_type not in ["loop", "decision"])}
            """)

            # ADDED: Check if all tasks are completed and set workflow_finished flag
            if await self._check_all_tasks_completed():
                break  # Exit immediately to prevent task reset

            if current_task is not start_task and self._reached_mid_loop(current_task):
                loop_task, current_task = current_task, self._enter_loop(current_task)
                if current_task is None:
                    if getattr(loop_task, "_loop_rows", None) is None and loop_task.status == "failed":
                        yield loop_task.id  # no row ran, so the team applies on_error here
                    current_task = self._go_on(loop_task, self._task_after_loop(loop_task), pending)
                    await self._set_workflow_finished(current_task is None)
                    continue

            task_id = current_task.id
            logger.debug(f"""
=== Task Execution Details ===
Current task: {current_task.name}
Type: {current_task.task_type}
Status: {current_task.status}
Previous tasks: {current_task.previous_tasks}
Next tasks: {current_task.next_tasks}
Context tasks: {[getattr(t, 'name', str(t)) for t in current_task.context] if current_task.context else []}
Description length: {len(current_task.description)}
            """)

            # Pending async predecessors may finish only after this task is
            # yielded. Resolve their outputs when the task actually executes.
            current_task._execution_context_builder = self._build_task_context

            # Skip execution for loop tasks, only process their subtasks
            if current_task.task_type == "loop":
                logger.debug(f"""
=== Loop Task Details ===
Name: {current_task.name}
ID: {current_task.id}
Status: {current_task.status}
Next tasks: {current_task.next_tasks}
Condition: {current_task.condition}
Subtasks created: {getattr(current_task, '_subtasks_created', False)}
Input file: {getattr(current_task, 'input_file', None)}
                """)

                # Check if subtasks are created and completed
                if getattr(current_task, "_subtasks_created", False):
                    subtasks = [
                        t for t in self.tasks.values()
                        if t.name.startswith(current_task.name + "_")
                    ]
                    logger.debug(f"""
=== Subtask Status Check ===
Total subtasks: {len(subtasks)}
Completed: {sum(1 for st in subtasks if st.status == "completed")}
Pending: {sum(1 for st in subtasks if st.status != "completed")}
                    """)

                    # Log detailed subtask info
                    for st in subtasks:
                        logger.debug(f"""
Subtask: {st.name}
- Status: {st.status}
- Next tasks: {st.next_tasks}
- Condition: {st.condition}
                        """)

                    if subtasks and all(st.status == "completed" for st in subtasks):
                        logger.debug(f"=== All {len(subtasks)} subtasks completed for {current_task.name} ===")

                        # Mark loop task completed and move to next task
                        current_task.status = "completed"
                        logger.debug(f"Loop {current_task.name} marked as completed")

                        # Set result for loop task when all subtasks complete
                        if not current_task.result:
                            # Get result from last completed subtask
                            last_subtask = next((t for t in reversed(subtasks) if t.status == "completed"), None)
                            if last_subtask and last_subtask.result:
                                current_task.result = last_subtask.result
                        
                        # Route to next task based on condition
                        if current_task.condition:
                            # Get decision from result if available
                            decision_str = None
                            if current_task.result:
                                if current_task.result.pydantic and hasattr(current_task.result.pydantic, "decision"):
                                    decision_str = current_task.result.pydantic.decision.lower().strip()
                                elif current_task.result.raw:
                                    decision_str = current_task.result.raw.lower().strip()
                            
                            # For loop tasks, use "done" to follow condition path
                            if current_task.task_type == "loop" and all(t.status == "completed" for t in subtasks):
                                decision_str = "done"
                            
                            target_tasks = current_task.condition.get(decision_str, []) if decision_str else []
                            task_value = target_tasks[0] if isinstance(target_tasks, list) else target_tasks
                            next_task = self._task_by_name(task_value)
                            if next_task:
                                next_task.status = "not started"  # Reset status to allow execution
                                logger.debug(f"Routing to {next_task.name} based on decision: {decision_str}")
                                await self._set_workflow_finished(False)
                                if pending:
                                    current_task = self._wait_for_branches(next_task, pending)
                                    continue
                                current_task = next_task
                                # Ensure the task is yielded for execution
                                if current_task.id not in visited_tasks:
                                    yield current_task.id
                                    visited_tasks.add(current_task.id)
                            else:
                                # End workflow if no valid next task found
                                logger.info(f"No valid next task found for decision: {decision_str}")
                                await self._set_workflow_finished(True)
                                current_task = None
                                break
                else:
                    logger.debug(f"No subtasks created yet for {current_task.name}")
                    # Create subtasks if needed
                    if current_task.input_file:
                        self._create_loop_subtasks(current_task)
                        current_task._subtasks_created = True
                        logger.debug(f"Created subtasks from {current_task.input_file}")
                    else:
                        # No input file, mark as done
                        current_task.status = "completed"
                        logger.debug(f"No input file, marking {current_task.name} as completed")
                        if current_task.next_tasks:
                            next_task_name = current_task.next_tasks[0]
                            next_task = self._task_by_name(next_task_name)
                            current_task = next_task
                        else:
                            current_task = None
            else:
                # Execute non-loop task
                logger.debug(f"=== Executing non-loop task: {current_task.name} (id: {task_id}) ===")
                logger.debug(f"Task status: {current_task.status}")
                logger.debug(f"Task next_tasks: {current_task.next_tasks}")
                yield task_id
                visited_tasks.add(task_id)

                # Only end workflow if no next_tasks AND no conditions AND no when-routing
                if not current_task.next_tasks and not current_task.condition and not self._has_when_routing(current_task) and not any(
                    t.task_type == "loop" and current_task.name.startswith(t.name + "_")
                    for t in self.tasks.values()
                ):
                    branch = self._next_pending(pending)
                    if branch:
                        current_task = branch
                        continue
                    logger.info(f"Task {current_task.name} has no next tasks, ending workflow")
                    await self._set_workflow_finished(True)
                    current_task = None
                    break

            # Reset completed task to "not started" so it can run again (atomic operation)
            # Get async state lock (created within async context)
            lock = await self._get_state_lock()
            async with lock:
                if self.tasks[task_id].status == "completed":
                    # Never reset loop tasks, decision tasks, or their subtasks if rerun is False
                    subtask_name = self.tasks[task_id].name
                    task_to_check = self.tasks[task_id]
                    logger.debug(f"=== Checking reset for completed task: {subtask_name} ===")
                    logger.debug(f"Task type: {task_to_check.task_type}")
                    logger.debug(f"Task status before reset check: {task_to_check.status}")
                    logger.debug(f"Task rerun: {getattr(task_to_check, 'rerun', True)}") # default to True if not set
                    logger.debug(f"Task async_execution: {task_to_check.async_execution}")

                    if (getattr(task_to_check, 'rerun', True) and # Corrected condition - reset only if rerun is True (or default True)
                        task_to_check.task_type != "loop" and # Removed "decision" from exclusion
                        not any(t.task_type == "loop" and subtask_name.startswith(t.name + "_")
                               for t in self.tasks.values()) and
                        not task_to_check.async_execution):  # Don't reset async parallel tasks
                        logger.debug(f"=== Resetting non-loop, non-decision, non-parallel task {subtask_name} to 'not started' ===")
                        self.tasks[task_id].status = "not started"
                        logger.debug(f"Task status after reset: {self.tasks[task_id].status}")
                    else:
                        logger.debug(f"=== Skipping reset for loop/decision/subtask/parallel or rerun=False: {subtask_name} ===")
                        logger.debug(f"Keeping status as: {self.tasks[task_id].status}")


            # Determine next task based on result
            next_task = None
            if current_task and current_task.result and current_task.status != "failed":
                if current_task.task_type in ["decision", "loop"]:
                    # Get decision from pydantic or raw response
                    decision_str = current_task.result.raw.lower().strip()
                    if current_task.result.pydantic and hasattr(current_task.result.pydantic, "decision"):
                        decision_str = current_task.result.pydantic.decision.lower().strip()

                    # Check if task has conditions and next_tasks
                    if current_task.condition:
                        # Get target task based on decision
                        target_tasks = current_task.condition.get(decision_str, [])
                        # Handle all forms of exit conditions.
                        # An exit condition terminates the entire team workflow
                        # (including any remaining pending fan-out branches),
                        # not only the branch containing this decision task.
                        if not target_tasks or target_tasks == "exit" or (isinstance(target_tasks, list) and (not target_tasks or target_tasks[0] == "exit")):
                            self._log_workflow_exit(decision_str, pending)
                            await self._set_workflow_finished(True)
                            current_task = None
                            break
                        else:
                            # Find the target task by name
                            task_value = target_tasks[0] if isinstance(target_tasks, list) else target_tasks
                            next_task = self._task_by_name(task_value)
                            if next_task:
                                next_task.status = "not started"  # Reset status to allow execution
                                
                                # NEW: Process validation outcome using typed system
                                validation_outcome = self._process_validation_outcome(decision_str, current_task)
                                
                                # Store typed outcome on task for new callers
                                next_task.validation_outcome = validation_outcome
                                
                                # Backward compatibility: legacy string-based validation feedback  
                                if decision_str in Process.VALIDATION_FAILURE_DECISIONS:
                                    if current_task and current_task.result:
                                        feedback = validation_outcome.to_dict()
                                        # Flatten context fields to top level for legacy compatibility
                                        if 'context' in feedback and feedback['context']:
                                            feedback.update(feedback['context'])
                                        # Add legacy fields for backward compatibility
                                        feedback.update({
                                            'validation_response': decision_str,
                                            'validation_details': current_task.result.raw,
                                        })
                                        next_task.validation_feedback = feedback
                                        logger.debug(f"Added validation feedback to {next_task.name}: {feedback['validation_response']} (validated task: {feedback.get('validated_task', 'None')})")
                                
                                logger.debug(f"Routing to {next_task.name} based on decision: {decision_str} (outcome: {validation_outcome.status})")
                                # Don't mark workflow as finished when following condition path
                                await self._set_workflow_finished(False)

            # Unified condition routing (when/then_task/else_task) takes priority
            # over next_tasks when configured on the current task.
            when_routing_exhausted = self._chooses(current_task)  # a choice of no task ends the route
            if not next_task and current_task:
                if self._has_when_routing(current_task):
                    when_task = self._resolve_when_routing(current_task)
                    if when_task:
                        next_task = when_task
                        await self._set_workflow_finished(False)
                    elif not current_task.next_tasks:
                        # when-routing is authoritative: it resolved to no target
                        # (e.g. the taken branch has no then/else_task) and there
                        # is no next_tasks fallback, so this path ends cleanly
                        # instead of picking an unrelated not-started task.
                        when_routing_exhausted = True

            # If no condition-based routing, use next_tasks
            if not next_task and current_task and current_task.next_tasks:
                next_task = self._follow_next_tasks(current_task, pending)
                if next_task:
                    # Reset the next task to allow re-execution
                    next_task.status = "not started"
                    # Don't mark workflow as finished if we're in a task loop
                    if (next_task.previous_tasks and current_task.name in next_task.previous_tasks and 
                        next_task.next_tasks and 
                        next_task.next_tasks[0] in self.tasks and 
                        next_task.name in self.tasks[next_task.next_tasks[0]].previous_tasks):
                        await self._set_workflow_finished(False)
                    logger.debug(f"Following next_tasks to {next_task.name}")

            current_task = self._go_on(current_task, next_task, pending)
            if not current_task and not when_routing_exhausted:
                current_task = self._find_next_not_started_task() # General fallback if no next task in workflow


            if not current_task:
                # Add final workflow summary
                logger.debug(f"""
=== Final Workflow Summary ===
Total tasks processed: {len(self.tasks)}
Final status:
- Completed tasks: {sum(1 for t in self.tasks.values() if t.status == "completed")}
- Outstanding tasks: {sum(1 for t in self.tasks.values() if t.status != "completed")}
Tasks by status:
- Not started: {sum(1 for t in self.tasks.values() if t.status == "not started")}
- In progress: {sum(1 for t in self.tasks.values() if t.status == "in_progress")}
- Completed: {sum(1 for t in self.tasks.values() if t.status == "completed")}
- Failed: {sum(1 for t in self.tasks.values() if t.status == "failed")}
Tasks by type:
- Loop tasks: {sum(1 for t in self.tasks.values() if t.task_type == "loop")}
- Decision tasks: {sum(1 for t in self.tasks.values() if t.task_type == "decision")}
- Regular tasks: {sum(1 for t in self.tasks.values() if t.task_type not in ["loop", "decision"])}
Total iterations: {current_iter}
Workflow Finished: {self.workflow_finished} # ADDED: Workflow Finished Status
                """)

                logger.info("Workflow execution completed")
                break

            # Add completion logging
            logger.debug(f"""
=== Task Completion ===
Task: {current_task.name}
Final status: {current_task.status}
Next task: {next_task.name if next_task else None}
Iteration: {current_iter}/{self.max_iter}
Workflow Finished: {self.workflow_finished} # ADDED: Workflow Finished Status
            """)

    async def asequential(self) -> AsyncGenerator[str, None]:
        """Async version of sequential method"""
        for task_id in self.tasks:
            task = self.tasks[task_id]
            if task.status == "failed":
                continue  # Skip failed tasks
            # Check if any context dependency failed without opting into continue
            if hasattr(task, 'context') and task.context:
                deps_failed = any(
                    self.tasks[dep.id].status == "failed"
                    and not (
                        getattr(self.tasks[dep.id], 'skip_on_failure', False)
                        or getattr(self.tasks[dep.id], 'on_error', 'stop') == 'continue'
                    )
                    for dep in task.context if hasattr(dep, 'id') and dep.id in self.tasks
                )
                # Honor per-task graceful-degradation flags: a task that opted
                # into skip_on_failure/on_error="continue" still runs even when
                # an upstream dependency failed.
                if deps_failed and not (
                    getattr(task, 'skip_on_failure', False)
                    or getattr(task, 'on_error', 'stop') == 'continue'
                ):
                    task.status = "failed"
                    continue
            if task.status != "completed":
                yield task_id

    async def ahierarchical(self) -> AsyncGenerator[str, None]:
        """Async version of hierarchical method"""
        logger.debug(f"Starting hierarchical task execution with {len(self.tasks)} tasks")
        manager_agent = Agent(
            name="Manager",
            role="Project manager",
            goal="Manage the entire flow of tasks and delegate them to the right agent",
            backstory="Expert project manager to coordinate tasks among agents",
            llm=self.manager_llm,
            output={"verbose": self.verbose, "markdown": True},
            reflection=False
        )
        self._manager_agent = manager_agent

        manager_task = Task(
            name="manager_task",
            description="Decide the order of tasks and which agent executes them",
            expected_output="All tasks completed successfully",
            agent=manager_agent
        )
        manager_task._synthetic_manager_task = True
        manager_task_id = yield manager_task
        logger.info(f"Created manager task with ID {manager_task_id}")
        self._synthetic_manager_task_ids.add(manager_task_id)
        self._close_previous_manager_tasks(manager_task_id)

        # Exclude every synthetic manager this Process has injected — not just the
        # current one. Re-running the same team leaves prior managers in self.tasks
        # (they are never removed and an aborted run may not have marked its manager
        # completed), so counting them as real work would keep completed_count below
        # total_tasks forever and the loop could only exit via manager "stop" /
        # max iterations. Keyed by id (not name) so a user task named "manager_task"
        # stays delegable.
        excluded_task_ids = self._hierarchical_excluded_task_ids()

        total_tasks = len([tid for tid in self.tasks if tid not in excluded_task_ids])
        # Seed completion accounting with tasks already completed before this run
        # (e.g. re-running the same team). Tracking counted ids by object identity
        # keeps the counter idempotent: a task is counted exactly once, whether it
        # was pre-completed or completes during this run. Without this seed,
        # pre-completed tasks would hit the re-selection branch and never be
        # counted, making completed_count < total_tasks permanently and the loop
        # only exitable via manager "stop" / max iterations.
        counted_task_ids = {
            tid for tid, tk in self.tasks.items()
            if tid not in excluded_task_ids and tk.status == "completed"
        }
        completed_count = len(counted_task_ids)
        logger.info(f"Need to complete {total_tasks} tasks (excluding manager task)")
        
        # Track invalid selection attempts and error context
        invalid_selection_attempts = 0
        MAX_INVALID_SELECTIONS = 3
        error_context = ""

        # Bound the manager-directed delegation loop. Without this a task that
        # ends in status "failed" (a valid id that is never "completed") is
        # re-selectable forever, so the loop can run indefinitely. Mirror the
        # max_iter ceiling workflow() already enforces, plus a per-task cap so a
        # repeatedly-failing task becomes terminal instead of being retried
        # without bound.
        current_iter = 0
        delegated_task_ids = set()

        while completed_count < total_tasks:
            current_iter += 1
            if current_iter > self.max_iter:
                logger.info(f"Max iteration limit {self.max_iter} reached, ending hierarchical process.")
                break
            tasks_summary = []
            for tid, tk in self.tasks.items():
                if tid in excluded_task_ids:
                    continue
                task_info = {
                    "task_id": tid,
                    "name": tk.name,
                    "description": tk.description,
                    "status": tk.status if tk.status else "not started",
                    "agent": tk.agent.name if tk.agent else "No agent"
                }
                tasks_summary.append(task_info)
                logger.info(f"Task {tid} status: {task_info}")

            manager_prompt = f"""
Here is the current status of all tasks except yours (manager_task):
{tasks_summary}

Provide a JSON with the structure:
{{
   "task_id": <int>,
   "agent_name": "<string>",
   "action": "<execute or stop>"
}}
""" + error_context

            # Retry logic for manager instruction failures
            MAX_MANAGER_RETRIES = 3
            parsed_instructions = None
            
            for manager_attempt in range(MAX_MANAGER_RETRIES):
                try:
                    logger.info(f"Requesting manager instructions (attempt {manager_attempt + 1}/{MAX_MANAGER_RETRIES})...")
                    if manager_task.async_execution:
                        parsed_instructions = await self._get_manager_instructions_with_fallback_async(
                            manager_task, manager_prompt, ManagerInstructions
                        )
                    else:
                        # Offload sync call to thread to avoid blocking event loop
                        parsed_instructions = await asyncio.to_thread(
                            self._get_manager_instructions_with_fallback,
                            manager_task, manager_prompt, ManagerInstructions
                        )
                    logger.info(f"Manager instructions: {parsed_instructions}")
                    break  # Success, exit retry loop
                except (BudgetExceededError, InterruptedError):
                    manager_task.status = "failed"
                    raise
                except Exception as e:
                    if manager_attempt < MAX_MANAGER_RETRIES - 1:
                        # Not the last attempt, wait with exponential backoff
                        delay = 2 ** manager_attempt
                        logger.warning(
                            f"Manager parse error (attempt {manager_attempt + 1}/{MAX_MANAGER_RETRIES}), "
                            f"retrying in {delay}s: {e}"
                        )
                        # Always use async sleep in async context
                        await asyncio.sleep(delay)
                    else:
                        # Final attempt failed
                        display_error(f"Manager failed after {MAX_MANAGER_RETRIES} attempts: {e}")
                        logger.error(f"Manager parse error: {str(e)}", exc_info=True)
            
            # If all retries failed, break out of the main loop
            if parsed_instructions is None:
                break

            selected_task_id = parsed_instructions.task_id
            selected_agent_name = parsed_instructions.agent_name
            action = parsed_instructions.action

            logger.info(f"Manager selected task_id={selected_task_id}, agent={selected_agent_name}, action={action}")

            if action.lower() == "stop":
                logger.info("Manager decided to stop task execution")
                break

            selected_task = self.tasks.get(selected_task_id)
            if selected_task is None or selected_task_id in excluded_task_ids:
                # Reject unknown ids and any synthetic manager_task by its actual id
                # (the manager must never delegate to itself, nor to a stale manager
                # left by a prior run of the same team). Matching by id avoids
                # colliding with a legitimate user task named "manager_task".
                # Re-prompt with the delegable IDs only.
                invalid_selection_attempts += 1
                if invalid_selection_attempts > MAX_INVALID_SELECTIONS:
                    logger.error(
                        f"Manager produced {invalid_selection_attempts} invalid task selections; aborting."
                    )
                    break

                valid_task_ids = [
                    tid for tid in self.tasks if tid not in excluded_task_ids
                ]
                logger.warning(
                    f"Manager selected invalid task_id={selected_task_id} "
                    f"(attempt {invalid_selection_attempts}/{MAX_INVALID_SELECTIONS}); valid IDs: {valid_task_ids}"
                )
                # Set error context for next iteration (instead of appending to prompt that gets rebuilt)
                error_context = (
                    f"\n\n[ERROR] Your previous selection of task_id={selected_task_id} was invalid. "
                    f"Valid task IDs are: {valid_task_ids}. Never select manager_task. "
                    f"Please select again from the valid options."
                )
                continue  # Re-prompt the manager instead of breaking
            
            # Reset on valid selection
            invalid_selection_attempts = 0
            error_context = ""

            original_agent = selected_task.agent.name if selected_task.agent else "None"
            for a in self.agents:
                if a.name == selected_agent_name:
                    selected_task.agent = a
                    logger.info(f"Changed agent for task {selected_task_id} from {original_agent} to {selected_agent_name}")
                    break

            # An already-delegated worker exhausted its own task budget. Keep
            # that budget terminal within this run, independent of manager policy.
            if self.tasks[selected_task_id].status == "failed" and selected_task_id in delegated_task_ids:
                excluded_task_ids.add(selected_task_id)
                if selected_task_id not in counted_task_ids:
                    counted_task_ids.add(selected_task_id)
                    completed_count += 1
                continue

            if self.tasks[selected_task_id].status != "completed":
                logger.info(f"Starting execution of task {selected_task_id}")
                self._trace_delegate(selected_task_id, tasks_summary)
                delegated_task_ids.add(selected_task_id)
                yield selected_task_id
                logger.info(f"Finished execution of task {selected_task_id}, status: {self.tasks[selected_task_id].status}")
                # Count a task toward completion only the first time it actually
                # transitions to "completed" (tracked by id). Counting on every
                # status check would double-count a task the manager re-selects
                # after it is already completed, letting completed_count reach
                # total_tasks early and silently skipping genuinely unexecuted
                # tasks.
                if (
                    self.tasks[selected_task_id].status == "completed"
                    and selected_task_id not in counted_task_ids
                ):
                    counted_task_ids.add(selected_task_id)
                    completed_count += 1
                    logger.info(f"Task {selected_task_id} completed. Total completed: {completed_count}/{total_tasks}")
            else:
                logger.warning(f"Manager re-selected already-completed task {selected_task_id}; ignoring re-selection.")

        # Distinguish genuine completion from a bounded early exit (max_iter,
        # repeated invalid selections, manager "stop", or manager failure). Only
        # report success when every delegable task is accounted for; otherwise
        # mark the manager terminal without falsely logging full completion.
        if completed_count >= total_tasks:
            self._close_manager_task(self.tasks[manager_task.id], "completed", self._manager_summary())
            if self.verbose >= 1:
                logger.info("All tasks completed under manager supervision.")
        else:
            self._close_manager_task(self.tasks[manager_task.id], "failed", self._manager_summary())
            logger.warning(
                f"Hierarchical process ended with {completed_count}/{total_tasks} tasks completed; "
                f"some tasks were not executed."
            )
        logger.info("Hierarchical task execution finished")

    def workflow(self):
        """Synchronous version of workflow method.
        
        DEPRECATED: This method is deprecated. Use the Workflow class instead:
        
        ```python
        from praisonaiagents import Workflow, StepResult
        from praisonaiagents.workflows import route, parallel, loop, repeat
        
        workflow = Workflow(steps=[step1, step2])
        result = workflow.start("input")
        ```
        
        The Workflow class provides a simpler API with more features:
        - route() for decision-based branching
        - parallel() for concurrent execution
        - loop() for iteration over lists/CSV
        - repeat() for evaluator-optimizer patterns
        - Callbacks (on_step_start, on_step_complete, etc.)
        - Guardrails with validation feedback
        - Status tracking

        Routing notes:
        - A decision task whose matched ``condition`` resolves to ``"exit"``
          (or an empty target such as ``[]`` / ``""``) ends the entire team
          workflow immediately, including any other pending fan-out branches.
        - An unconditional cycle (a cycle of tasks with no ``decision`` or
          ``when`` task) logs a warning before running and will otherwise
          execute until ``max_iter + len(tasks)`` is reached.
        """
        from ..utils import warn_deprecated_param
        warn_deprecated_param(
            "process='workflow'",
            since="1.0.0",
            removal="2.0.0", 
            alternative="use the Workflow class instead: from praisonaiagents import Workflow; workflow = Workflow(steps=[...]); workflow.start()",
            stacklevel=3
        )
        current_iter = 0  # Track how many times we've looped
        workflow_start = time.monotonic()  # For timeout enforcement
        # Build workflow relationships first
        for task in self.tasks.values():
            if task.next_tasks:
                for next_task_name in task.next_tasks:
                    next_task = self._task_by_name(next_task_name)
                    # Skip AgentTeam's inferred navigation-only link between
                    # independent async tasks so they stay parallel.
                    if next_task and getattr(next_task, "_navigation_only_prev", None) != task.name:
                        next_task.previous_tasks.append(task.name)

        # Find start task
        start_task = None
        for task_id, task in self.tasks.items():
            if task.is_start:
                start_task = task
                break

        if not start_task:
            start_task = list(self.tasks.values())[0]
            logger.info("No start task marked, using first task")

        # If loop type and no input_file, default to tasks.csv
        if start_task and start_task.task_type == "loop" and not start_task.input_file:
            start_task.input_file = "tasks.csv"

        # --- If loop + input_file, read file & create tasks using consolidated helper
        if start_task and start_task.task_type == "loop" and getattr(start_task, "input_file", None):
            try:
                parent_loop_task = start_task
                parent_input_file = parent_loop_task.input_file
                self._create_loop_subtasks(parent_loop_task, decision_mode=True)
                # Get the first created subtask as the new start task
                subtasks = [
                    t for t in self.tasks.values()
                    if t.name.startswith(parent_loop_task.name + "_")
                ]
                if subtasks:
                    # Mark parent loop task as completed and find start subtask
                    parent_loop_task.status = "completed"
                    parent_loop_task._subtasks_created = True
                    start_task = next((t for t in subtasks if t.is_start), subtasks[0])
                    logger.info(f"Created {len(subtasks)} tasks from: {parent_input_file}")
            except Exception as e:
                logger.error(f"Failed to read file tasks: {e}")

        # end of start task handling
        self._warn_unconditional_cycles()
        current_task = start_task
        visited_tasks = set()
        pending = []  # branches of a fan-out that have not run yet

        while current_task:
            current_iter += 1
            if current_iter > self._workflow_iter_limit():
                self._warn_workflow_iter_limit()
                break

            # Enforce workflow timeout if set
            if self.workflow_timeout is not None:
                elapsed = time.monotonic() - workflow_start
                if elapsed > self.workflow_timeout:
                    logger.warning(f"Workflow timeout ({self.workflow_timeout}s) exceeded after {elapsed:.1f}s, ending workflow.")
                    self.workflow_cancelled = True
                    break

            # ADDED: Check workflow finished flag at the start of each cycle
            if self.workflow_finished:
                logger.info("Workflow finished early as all tasks are completed.")
                break
                
            # ADDED: Check workflow cancellation flag
            if self.workflow_cancelled:
                logger.warning("Workflow has been cancelled, stopping task execution.")
                break

            # Add task summary at start of each cycle
            logger.debug(f"""
=== Workflow Cycle {current_iter} Summary ===
Total tasks: {len(self.tasks)}
Outstanding tasks: {sum(1 for t in self.tasks.values() if t.status != "completed")}
Completed tasks: {sum(1 for t in self.tasks.values() if t.status == "completed")}
Tasks by status:
- Not started: {sum(1 for t in self.tasks.values() if t.status == "not started")}
- In progress: {sum(1 for t in self.tasks.values() if t.status == "in_progress")}
- Completed: {sum(1 for t in self.tasks.values() if t.status == "completed")}
Tasks by type:
- Loop tasks: {sum(1 for t in self.tasks.values() if t.task_type == "loop")}
- Decision tasks: {sum(1 for t in self.tasks.values() if t.task_type == "decision")}
- Regular tasks: {sum(1 for t in self.tasks.values() if t.task_type not in ["loop", "decision"])}
            """)

            # ADDED: Check if all tasks are completed and set workflow_finished flag
            if self._check_all_tasks_completed_sync():
                break  # Exit immediately to prevent task reset

            if current_task is not start_task and self._reached_mid_loop(current_task):
                loop_task, current_task = current_task, self._enter_loop(current_task)
                if current_task is None:
                    if getattr(loop_task, "_loop_rows", None) is None and loop_task.status == "failed":
                        yield loop_task.id  # no row ran, so the team applies on_error here
                    current_task = self._go_on(loop_task, self._task_after_loop(loop_task), pending)
                    self._set_workflow_finished_sync(current_task is None)
                    continue

            task_id = current_task.id
            logger.debug(f"""
=== Task Execution Details ===
Current task: {current_task.name}
Type: {current_task.task_type}
Status: {current_task.status}
Previous tasks: {current_task.previous_tasks}
Next tasks: {current_task.next_tasks}
Context tasks: {[getattr(t, 'name', str(t)) for t in current_task.context] if current_task.context else []}
Description length: {len(current_task.description)}
            """)

            # Build context and store separately instead of mutating description
            current_task._execution_context_builder = None
            context = self._build_task_context(current_task)
            # Store context in dedicated field instead of concatenating to description
            current_task._execution_context = context if context else ""

            # Skip execution for loop tasks, only process their subtasks
            if current_task.task_type == "loop":
                logger.debug(f"""
=== Loop Task Details ===
Name: {current_task.name}
ID: {current_task.id}
Status: {current_task.status}
Next tasks: {current_task.next_tasks}
Condition: {current_task.condition}
Subtasks created: {getattr(current_task, '_subtasks_created', False)}
Input file: {getattr(current_task, 'input_file', None)}
                """)

                # Check if subtasks are created and completed
                if getattr(current_task, "_subtasks_created", False):
                    subtasks = [
                        t for t in self.tasks.values()
                        if t.name.startswith(current_task.name + "_")
                    ]

                    logger.debug(f"""
=== Subtask Status Check ===
Total subtasks: {len(subtasks)}
Completed: {sum(1 for st in subtasks if st.status == "completed")}
Pending: {sum(1 for st in subtasks if st.status != "completed")}
                    """)

                    for st in subtasks:
                        logger.debug(f"""
Subtask: {st.name}
- Status: {st.status}
- Next tasks: {st.next_tasks}
- Condition: {st.condition}
                        """)

                    if subtasks and all(st.status == "completed" for st in subtasks):
                        logger.debug(f"=== All {len(subtasks)} subtasks completed for {current_task.name} ===")

                        # Mark loop task completed and move to next task
                        current_task.status = "completed"
                        logger.debug(f"Loop {current_task.name} marked as completed")

                        # Set result for loop task when all subtasks complete
                        if not current_task.result:
                            # Get result from last completed subtask
                            last_subtask = next((t for t in reversed(subtasks) if t.status == "completed"), None)
                            if last_subtask and last_subtask.result:
                                current_task.result = last_subtask.result
                        
                        # Route to next task based on condition
                        if current_task.condition:
                            # Get decision from result if available
                            decision_str = None
                            if current_task.result:
                                if current_task.result.pydantic and hasattr(current_task.result.pydantic, "decision"):
                                    decision_str = current_task.result.pydantic.decision.lower().strip()
                                elif current_task.result.raw:
                                    decision_str = current_task.result.raw.lower().strip()
                            
                            # For loop tasks, use "done" to follow condition path
                            if current_task.task_type == "loop" and all(t.status == "completed" for t in subtasks):
                                decision_str = "done"
                            
                            target_tasks = current_task.condition.get(decision_str, []) if decision_str else []
                            task_value = target_tasks[0] if isinstance(target_tasks, list) else target_tasks
                            next_task = self._task_by_name(task_value)
                            if next_task:
                                next_task.status = "not started"  # Reset status to allow execution
                                logger.debug(f"Routing to {next_task.name} based on decision: {decision_str}")
                                self._set_workflow_finished_sync(False)
                                if pending:
                                    current_task = self._wait_for_branches(next_task, pending)
                                    continue
                                current_task = next_task
                                # Ensure the task is yielded for execution
                                if current_task.id not in visited_tasks:
                                    yield current_task.id
                                    visited_tasks.add(current_task.id)
                            else:
                                # End workflow if no valid next task found
                                logger.info(f"No valid next task found for decision: {decision_str}")
                                self._set_workflow_finished_sync(True)
                                current_task = None
                                break
                else:
                    logger.debug(f"No subtasks created yet for {current_task.name}")
                    # Create subtasks if needed
                    if current_task.input_file:
                        self._create_loop_subtasks(current_task)
                        current_task._subtasks_created = True
                        logger.debug(f"Created subtasks from {current_task.input_file}")
                    else:
                        # No input file, mark as done
                        current_task.status = "completed"
                        logger.debug(f"No input file, marking {current_task.name} as completed")
                        if current_task.next_tasks:
                            next_task_name = current_task.next_tasks[0]
                            next_task = self._task_by_name(next_task_name)
                            current_task = next_task
                        else:
                            current_task = None
            else:
                # Execute non-loop task
                logger.debug(f"=== Executing non-loop task: {current_task.name} (id: {task_id}) ===")
                logger.debug(f"Task status: {current_task.status}")
                logger.debug(f"Task next_tasks: {current_task.next_tasks}")
                yield task_id
                visited_tasks.add(task_id)

                # Only end workflow if no next_tasks AND no conditions AND no when-routing
                if not current_task.next_tasks and not current_task.condition and not self._has_when_routing(current_task) and not any(
                    t.task_type == "loop" and current_task.name.startswith(t.name + "_")
                    for t in self.tasks.values()
                ):
                    branch = self._next_pending(pending)
                    if branch:
                        current_task = branch
                        continue
                    logger.info(f"Task {current_task.name} has no next tasks, ending workflow")
                    self._set_workflow_finished_sync(True)
                    current_task = None
                    break

            # Reset completed task to "not started" so it can run again
            if self.tasks[task_id].status == "completed":
                # Never reset loop tasks, decision tasks, or their subtasks if rerun is False
                subtask_name = self.tasks[task_id].name
                task_to_check = self.tasks[task_id]
                logger.debug(f"=== Checking reset for completed task: {subtask_name} ===")
                logger.debug(f"Task type: {task_to_check.task_type}")
                logger.debug(f"Task status before reset check: {task_to_check.status}")
                logger.debug(f"Task rerun: {getattr(task_to_check, 'rerun', True)}") # default to True if not set
                logger.debug(f"Task async_execution: {task_to_check.async_execution}")

                if (getattr(task_to_check, 'rerun', True) and # Corrected condition - reset only if rerun is True (or default True)
                    task_to_check.task_type != "loop" and # Removed "decision" from exclusion
                    not any(t.task_type == "loop" and subtask_name.startswith(t.name + "_")
                           for t in self.tasks.values()) and
                    not task_to_check.async_execution):  # Don't reset async parallel tasks
                    logger.debug(f"=== Resetting non-loop, non-decision, non-parallel task {subtask_name} to 'not started' ===")
                    self.tasks[task_id].status = "not started"
                    logger.debug(f"Task status after reset: {self.tasks[task_id].status}")
                else:
                    logger.debug(f"=== Skipping reset for loop/decision/subtask/parallel or rerun=False: {subtask_name} ===")
                    logger.debug(f"Keeping status as: {self.tasks[task_id].status}")



            # Determine next task based on result
            next_task = None
            if current_task and current_task.result and current_task.status != "failed":
                if current_task.task_type in ["decision", "loop"]:
                    # Get decision from pydantic or raw response
                    decision_str = current_task.result.raw.lower().strip()
                    if current_task.result.pydantic and hasattr(current_task.result.pydantic, "decision"):
                        decision_str = current_task.result.pydantic.decision.lower().strip()

                    # Check if task has conditions and next_tasks
                    if current_task.condition:
                        # Get target task based on decision
                        target_tasks = current_task.condition.get(decision_str, [])
                        # Handle all forms of exit conditions.
                        # An exit condition terminates the entire team workflow
                        # (including any remaining pending fan-out branches),
                        # not only the branch containing this decision task.
                        if not target_tasks or target_tasks == "exit" or (isinstance(target_tasks, list) and (not target_tasks or target_tasks[0] == "exit")):
                            self._log_workflow_exit(decision_str, pending)
                            self._set_workflow_finished_sync(True)
                            current_task = None
                            break
                        else:
                            # Find the target task by name
                            task_value = target_tasks[0] if isinstance(target_tasks, list) else target_tasks
                            next_task = self._task_by_name(task_value)
                            if next_task:
                                next_task.status = "not started"  # Reset status to allow execution
                                
                                # NEW: Process validation outcome using typed system
                                validation_outcome = self._process_validation_outcome(decision_str, current_task)
                                
                                # Store typed outcome on task for new callers
                                next_task.validation_outcome = validation_outcome
                                
                                # Backward compatibility: legacy string-based validation feedback
                                if decision_str in Process.VALIDATION_FAILURE_DECISIONS:
                                    if current_task and current_task.result:
                                        feedback = validation_outcome.to_dict()
                                        # Flatten context fields to top level for legacy compatibility
                                        if 'context' in feedback and feedback['context']:
                                            feedback.update(feedback['context'])
                                        # Add legacy fields for backward compatibility
                                        feedback.update({
                                            'validation_response': decision_str,
                                            'validation_details': current_task.result.raw,
                                        })
                                        next_task.validation_feedback = feedback
                                        logger.debug(f"Added validation feedback to {next_task.name}: {feedback['validation_response']} (validated task: {feedback.get('validated_task', 'None')})")
                                
                                logger.debug(f"Routing to {next_task.name} based on decision: {decision_str} (outcome: {validation_outcome.status})")
                                # Don't mark workflow as finished when following condition path
                                self._set_workflow_finished_sync(False)

            # Unified condition routing (when/then_task/else_task) takes priority
            # over next_tasks when configured on the current task.
            when_routing_exhausted = self._chooses(current_task)  # a choice of no task ends the route
            if not next_task and current_task:
                if self._has_when_routing(current_task):
                    when_task = self._resolve_when_routing(current_task)
                    if when_task:
                        next_task = when_task
                        self._set_workflow_finished_sync(False)
                    elif not current_task.next_tasks:
                        # when-routing is authoritative: it resolved to no target
                        # (e.g. the taken branch has no then/else_task) and there
                        # is no next_tasks fallback, so this path ends cleanly
                        # instead of picking an unrelated not-started task.
                        when_routing_exhausted = True

            # If no condition-based routing, use next_tasks
            if not next_task and current_task and current_task.next_tasks:
                next_task = self._follow_next_tasks(current_task, pending)
                if next_task:
                    # Reset the next task to allow re-execution
                    next_task.status = "not started"
                    # Don't mark workflow as finished if we're in a task loop
                    if (next_task.previous_tasks and current_task.name in next_task.previous_tasks and 
                        next_task.next_tasks and 
                        next_task.next_tasks[0] in self.tasks and 
                        next_task.name in self.tasks[next_task.next_tasks[0]].previous_tasks):
                        self._set_workflow_finished_sync(False)
                    logger.debug(f"Following next_tasks to {next_task.name}")

            current_task = self._go_on(current_task, next_task, pending)
            if not current_task and not when_routing_exhausted:
                current_task = self._find_next_not_started_task() # General fallback if no next task in workflow


            if not current_task:
                # Add final workflow summary
                logger.debug(f"""
=== Final Workflow Summary ===
Total tasks processed: {len(self.tasks)}
Final status:
- Completed tasks: {sum(1 for t in self.tasks.values() if t.status == "completed")}
- Outstanding tasks: {sum(1 for t in self.tasks.values() if t.status != "completed")}
Tasks by status:
- Not started: {sum(1 for t in self.tasks.values() if t.status == "not started")}
- In progress: {sum(1 for t in self.tasks.values() if t.status == "in_progress")}
- Completed: {sum(1 for t in self.tasks.values() if t.status == "completed")}
- Failed: {sum(1 for t in self.tasks.values() if t.status == "failed")}
Tasks by type:
- Loop tasks: {sum(1 for t in self.tasks.values() if t.task_type == "loop")}
- Decision tasks: {sum(1 for t in self.tasks.values() if t.task_type == "decision")}
- Regular tasks: {sum(1 for t in self.tasks.values() if t.task_type not in ["loop", "decision"])}
Total iterations: {current_iter}
Workflow Finished: {self.workflow_finished} # ADDED: Workflow Finished Status
                """)

                logger.info("Workflow execution completed")
                break

            # Add completion logging
            logger.debug(f"""
=== Task Completion ===
Task: {current_task.name}
Final status: {current_task.status}
Next task: {next_task.name if next_task else None}
Iteration: {current_iter}/{self.max_iter}
Workflow Finished: {self.workflow_finished} # ADDED: Workflow Finished Status
            """)

    def sequential(self):
        """Synchronous version of sequential method"""
        for task_id in self.tasks:
            task = self.tasks[task_id]
            if task.status == "failed":
                continue  # Skip failed tasks
            # Check if any context dependency failed without opting into continue
            if hasattr(task, 'context') and task.context:
                deps_failed = any(
                    self.tasks[dep.id].status == "failed"
                    and not (
                        getattr(self.tasks[dep.id], 'skip_on_failure', False)
                        or getattr(self.tasks[dep.id], 'on_error', 'stop') == 'continue'
                    )
                    for dep in task.context if hasattr(dep, 'id') and dep.id in self.tasks
                )
                # Honor per-task graceful-degradation flags: a task that opted
                # into skip_on_failure/on_error="continue" still runs even when
                # an upstream dependency failed.
                if deps_failed and not (
                    getattr(task, 'skip_on_failure', False)
                    or getattr(task, 'on_error', 'stop') == 'continue'
                ):
                    task.status = "failed"
                    continue
            if task.status != "completed":
                yield task_id

    def hierarchical(self):
        """Synchronous version of hierarchical method"""
        logger.debug(f"Starting hierarchical task execution with {len(self.tasks)} tasks")
        manager_agent = Agent(
            name="Manager",
            role="Project manager",
            goal="Manage the entire flow of tasks and delegate them to the right agent",
            backstory="Expert project manager to coordinate tasks among agents",
            llm=self.manager_llm,
            output={"verbose": self.verbose, "markdown": True},
            reflection=False
        )
        self._manager_agent = manager_agent

        manager_task = Task(
            name="manager_task",
            description="Decide the order of tasks and which agent executes them",
            expected_output="All tasks completed successfully",
            agent=manager_agent
        )
        manager_task._synthetic_manager_task = True
        manager_task_id = yield manager_task
        logger.info(f"Created manager task with ID {manager_task_id}")
        self._synthetic_manager_task_ids.add(manager_task_id)
        self._close_previous_manager_tasks(manager_task_id)

        # Exclude every synthetic manager this Process has injected — not just the
        # current one. Re-running the same team leaves prior managers in self.tasks
        # (they are never removed and an aborted run may not have marked its manager
        # completed), so counting them as real work would keep completed_count below
        # total_tasks forever and the loop could only exit via manager "stop" /
        # max iterations. Keyed by id (not name) so a user task named "manager_task"
        # stays delegable.
        excluded_task_ids = self._hierarchical_excluded_task_ids()

        total_tasks = len([tid for tid in self.tasks if tid not in excluded_task_ids])
        # Seed completion accounting with tasks already completed before this run
        # (e.g. re-running the same team). Tracking counted ids by object identity
        # keeps the counter idempotent: a task is counted exactly once, whether it
        # was pre-completed or completes during this run. Without this seed,
        # pre-completed tasks would hit the re-selection branch and never be
        # counted, making completed_count < total_tasks permanently and the loop
        # only exitable via manager "stop" / max iterations.
        counted_task_ids = {
            tid for tid, tk in self.tasks.items()
            if tid not in excluded_task_ids and tk.status == "completed"
        }
        completed_count = len(counted_task_ids)
        logger.info(f"Need to complete {total_tasks} tasks (excluding manager task)")
        
        # Track invalid selection attempts and error context
        invalid_selection_attempts = 0
        MAX_INVALID_SELECTIONS = 3
        error_context = ""

        # Bound the manager-directed delegation loop. Without this a task that
        # ends in status "failed" (a valid id that is never "completed") is
        # re-selectable forever, so the loop can run indefinitely. Mirror the
        # max_iter ceiling workflow() already enforces, plus a per-task cap so a
        # repeatedly-failing task becomes terminal instead of being retried
        # without bound.
        current_iter = 0
        delegated_task_ids = set()

        while completed_count < total_tasks:
            current_iter += 1
            if current_iter > self.max_iter:
                logger.info(f"Max iteration limit {self.max_iter} reached, ending hierarchical process.")
                break
            tasks_summary = []
            for tid, tk in self.tasks.items():
                if tid in excluded_task_ids:
                    continue
                task_info = {
                    "task_id": tid,
                    "name": tk.name,
                    "description": tk.description,
                    "status": tk.status if tk.status else "not started",
                    "agent": tk.agent.name if tk.agent else "No agent"
                }
                tasks_summary.append(task_info)
                logger.info(f"Task {tid} status: {task_info}")

            manager_prompt = f"""
Here is the current status of all tasks except yours (manager_task):
{tasks_summary}

Provide a JSON with the structure:
{{
   "task_id": <int>,
   "agent_name": "<string>",
   "action": "<execute or stop>"
}}
""" + error_context

            try:
                logger.info("Requesting manager instructions...")
                parsed_instructions = self._get_manager_instructions_with_fallback(
                    manager_task, manager_prompt, ManagerInstructions
                )
                logger.info(f"Manager instructions: {parsed_instructions}")
            except (BudgetExceededError, InterruptedError):
                manager_task.status = "failed"
                raise
            except Exception as e:
                display_error(f"Manager parse error: {e}")
                logger.error(f"Manager parse error: {str(e)}", exc_info=True)
                break

            selected_task_id = parsed_instructions.task_id
            selected_agent_name = parsed_instructions.agent_name
            action = parsed_instructions.action

            logger.info(f"Manager selected task_id={selected_task_id}, agent={selected_agent_name}, action={action}")

            if action.lower() == "stop":
                logger.info("Manager decided to stop task execution")
                break

            selected_task = self.tasks.get(selected_task_id)
            if selected_task is None or selected_task_id in excluded_task_ids:
                # Reject unknown ids and any synthetic manager_task by its actual id
                # (the manager must never delegate to itself, nor to a stale manager
                # left by a prior run of the same team). Matching by id avoids
                # colliding with a legitimate user task named "manager_task".
                # Re-prompt with the delegable IDs only.
                invalid_selection_attempts += 1
                if invalid_selection_attempts > MAX_INVALID_SELECTIONS:
                    logger.error(
                        f"Manager produced {invalid_selection_attempts} invalid task selections; aborting."
                    )
                    break

                valid_task_ids = [
                    tid for tid in self.tasks if tid not in excluded_task_ids
                ]
                logger.warning(
                    f"Manager selected invalid task_id={selected_task_id} "
                    f"(attempt {invalid_selection_attempts}/{MAX_INVALID_SELECTIONS}); valid IDs: {valid_task_ids}"
                )
                # Set error context for next iteration (instead of appending to prompt that gets rebuilt)
                error_context = (
                    f"\n\n[ERROR] Your previous selection of task_id={selected_task_id} was invalid. "
                    f"Valid task IDs are: {valid_task_ids}. Never select manager_task. "
                    f"Please select again from the valid options."
                )
                continue  # Re-prompt the manager instead of breaking
            
            # Reset on valid selection
            invalid_selection_attempts = 0
            error_context = ""

            original_agent = selected_task.agent.name if selected_task.agent else "None"
            for a in self.agents:
                if a.name == selected_agent_name:
                    selected_task.agent = a
                    logger.info(f"Changed agent for task {selected_task_id} from {original_agent} to {selected_agent_name}")
                    break

            # An already-delegated worker exhausted its own task budget. Keep
            # that budget terminal within this run, independent of manager policy.
            if self.tasks[selected_task_id].status == "failed" and selected_task_id in delegated_task_ids:
                excluded_task_ids.add(selected_task_id)
                if selected_task_id not in counted_task_ids:
                    counted_task_ids.add(selected_task_id)
                    completed_count += 1
                continue

            if self.tasks[selected_task_id].status != "completed":
                logger.info(f"Starting execution of task {selected_task_id}")
                self._trace_delegate(selected_task_id, tasks_summary)
                delegated_task_ids.add(selected_task_id)
                yield selected_task_id
                logger.info(f"Finished execution of task {selected_task_id}, status: {self.tasks[selected_task_id].status}")
                # Count a task toward completion only the first time it actually
                # transitions to "completed" (tracked by id). Counting on every
                # status check would double-count a task the manager re-selects
                # after it is already completed, letting completed_count reach
                # total_tasks early and silently skipping genuinely unexecuted
                # tasks.
                if (
                    self.tasks[selected_task_id].status == "completed"
                    and selected_task_id not in counted_task_ids
                ):
                    counted_task_ids.add(selected_task_id)
                    completed_count += 1
                    logger.info(f"Task {selected_task_id} completed. Total completed: {completed_count}/{total_tasks}")
            else:
                logger.warning(f"Manager re-selected already-completed task {selected_task_id}; ignoring re-selection.")

        # Distinguish genuine completion from a bounded early exit (max_iter,
        # repeated invalid selections, manager "stop", or manager failure). Only
        # report success when every delegable task is accounted for; otherwise
        # mark the manager terminal without falsely logging full completion.
        if completed_count >= total_tasks:
            self._close_manager_task(self.tasks[manager_task.id], "completed", self._manager_summary())
            if self.verbose >= 1:
                logger.info("All tasks completed under manager supervision.")
        else:
            self._close_manager_task(self.tasks[manager_task.id], "failed", self._manager_summary())
            logger.warning(
                f"Hierarchical process ended with {completed_count}/{total_tasks} tasks completed; "
                f"some tasks were not executed."
            )
        logger.info("Hierarchical task execution finished")
