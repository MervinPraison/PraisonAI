"""worker.ts in Python: works on a board until every task is done."""
import os
import signal
import sys

from praisonai_bot.kanban import SQLiteKanbanStore

file, name, done_before_holding = sys.argv[1:]
os.environ["PRAISONAI_KANBAN_DB"] = file
board = SQLiteKanbanStore()
print("up", flush=True)
sys.stdin.readline()
done = 0
while any(task.status != "done" for task in board.list_tasks()):
    board.reclaim_stale_claims()
    for task in board.list_tasks({"claimable": True}):
        if not board.claim_task(task.id, name, ttl_seconds=0.01, worker_pid=os.getpid()):
            continue
        if done == int(done_before_holding):
            print(f"holding {task.id}", flush=True)
            signal.pause()
        with open(f"{file}.log", "a") as log:
            log.write(f"{task.id}\n")
        board.move_task(task.id, "done")
        done += 1
