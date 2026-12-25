"""End a command together with everything it has started: public names for other packages (G-22)."""

from .._process import end_async_process, end_process, ends_with_program, kill_tree, run_command

__all__ = ["end_async_process", "end_process", "ends_with_program", "kill_tree", "run_command"]
