# EvaluationLoop Examples

Examples demonstrating iterative evaluation and improvement patterns.

## Quick Start

```bash
pip install praisonaiagents
export OPENAI_API_KEY=your-key
```

## Examples

| File | Description |
|------|-------------|
| `basic_evaluation_loop.py` | Simple loop: Run → Judge → Improve |
| `multi_step_task_loop.py` | Sequential tasks with context passing |
| `recipe_optimization_loop.py` | CLI-based recipe optimization |

## Pattern

```
┌─────────┐     ┌─────────┐     ┌──────────┐
│  Agent  │ ──► │  Judge  │ ──► │ Feedback │
│  runs   │     │ scores  │     │ improves │
└─────────┘     └─────────┘     └──────────┘
     ▲                               │
     └───────────────────────────────┘
           (repeat until 8.0+)
```

## Run Examples

```bash
# Basic loop
python basic_evaluation_loop.py

# Multi-step with context
python multi_step_task_loop.py

# CLI recipe loop
python recipe_optimization_loop.py "research AI trends"
```

## Read a saved suite report

When an evaluator result provides `to_dict()`, the suite report includes the
fields returned by that method. This example reads the tool call count from
a recorded trace without running a model.

```python
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from praisonaiagents.eval import EvalSuite, HarnessEvaluator

with TemporaryDirectory() as folder:
    path = Path(folder) / "suite.json"
    harness = HarnessEvaluator(trace={"tool_calls": ["lookup"]})
    suite = EvalSuite(evaluators=[harness], save_results_path=str(path))
    suite.run(print_summary=False)
    report = json.loads(path.read_text())
    print(report["evaluator_results"]["HarnessEvaluator_0"]["tool_call_count"])  # 1
```
