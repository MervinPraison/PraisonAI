"""Retry an AgentFlow step after the destination accepted a job but the reply was lost.

Run this file offline. It prints "2 attempts, 1 job (job-1)".

Optional live test for an existing Hexagon session with returns.csv in its workspace:
    python workflow_lost_receipt.py --hexagon SESSION_ID BATCH_ID

That command submits a real job using the local control plane and hexagon-agent-sdk 0.3.0.
Use a fresh batch ID for new work. Keep it on retries and after a worker restart.
"""

import argparse

from praisonaiagents import AgentFlow, StepResult, Task, WorkflowContext


def run_batch(batch_id, submit):
    attempts = []

    def reconcile(ctx: WorkflowContext) -> StepResult:
        # The destination must enforce this key. Generating a UUID here would
        # give every retry permission to start another job.
        job_id = submit(f"returns/{ctx.input}")
        attempts.append(job_id)
        if len(attempts) == 1:
            raise TimeoutError("Simulated loss of the first reply")
        return StepResult(output=job_id)

    step = Task(name="reconcile", handler=reconcile, max_retries=1)
    result = AgentFlow(steps=[step]).start(batch_id)
    if result["status"] != "completed":
        raise RuntimeError("Check the original submission before trying again")
    if (
        len(attempts) != 2
        or not attempts[0]
        or attempts[0] != attempts[1]
        or attempts[1] != result["output"]
    ):
        raise RuntimeError("The retry did not recover the original job ID")
    return result["output"]


def offline():
    # Stand in for a service with a unique constraint on the request key.
    jobs = {}

    def submit(key):
        return jobs.setdefault(key, f"job-{len(jobs) + 1}")

    receipt = run_batch("batch-71", submit)
    if len(jobs) != 1:
        raise RuntimeError("Duplicate job")
    print(f"2 attempts, 1 job ({receipt})")


def live(session_id, batch_id):
    from hexagon import Hexagon

    client = Hexagon.local()
    prompt = (
        "Read returns.csv. Sum amount_cents for approved rows, counting each "
        "return_id once. Save approved-total.json in the artifact directory. "
        "The file and your final answer should contain just a JSON object "
        "with one integer field named approved_cents."
    )

    def submit(key):
        return client.submit(session_id, prompt, key)["id"]

    # A receipt identifies the accepted run. Check its status separately.
    run_id = run_batch(batch_id, submit)
    print("Run state", client.run(run_id)["state"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hexagon", nargs=2, metavar=("SESSION_ID", "BATCH_ID"))
    args = parser.parse_args()
    if args.hexagon:
        live(*args.hexagon)
    else:
        offline()
