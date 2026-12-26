"""Start a read-only Claude review for each new commit of a fork's pull request.

Runs on a timer from claude-fork-reviews.yml. It reads metadata only and never
fetches a fork's code. Each review is an ordinary `review-pr` run of claude.yml.
A pull request that finds no free slot today is picked up by a later run.
"""

from collections import Counter
from datetime import datetime, timedelta, timezone
import json
import os
import re
import subprocess

REPO = os.environ["GITHUB_REPOSITORY"]
HISTORY_DAYS = 14
MAX_ATTEMPTS = 2  # A commit without a posted review is tried once more,
RETRY_HOURS = 6  # but not at once, so that a short outage can't use up both.
MAX_STARTS = 5  # Per timer run, so that a backlog does not hold up other jobs.
BOT = "github-actions[bot]"
# The run-name of claude.yml. The commit is only named in runs of this timer.
TITLE = re.compile(r"Claude review-pr #(\d+)(?: at ([0-9a-f]{40}))?")


def limit(name, default):
    """Read a daily limit. 0 switches the automatic fork reviews off."""
    value = os.environ.get(name, "")
    return int(value) if re.fullmatch(r"[0-9]{1,9}", value) else default


def gh_lines(path, jq):
    out = subprocess.run(["gh", "api", "--paginate", path, "--jq", jq],
                         check=True, stdout=subprocess.PIPE, text=True).stdout
    return [json.loads(line) for line in out.splitlines()]


def has_review(number, sha):
    """Ask GitHub for a posted review. A skipped run is green too, so runs are no proof."""
    return bool(gh_lines(
        f"repos/{REPO}/pulls/{number}/reviews?per_page=100",
        f".[] | select(.user.login == \"{BOT}\" and .commit_id == \"{sha}\""
        " and (.body | contains(\"<!-- claude-owner-review:\"))) | .id"))


def main():
    max_daily = limit("CLAUDE_MAX_DAILY_FORK_REVIEWS", 30)
    max_author = limit("CLAUDE_MAX_DAILY_FORK_REVIEWS_PER_AUTHOR", 6)
    now = datetime.now(timezone.utc)
    since = (now - timedelta(days=HISTORY_DAYS)).strftime("%Y-%m-%d")
    today = now.strftime("%Y-%m-%d")

    pulls = gh_lines(
        f"repos/{REPO}/pulls?state=open&base=main&sort=created&direction=asc&per_page=100",
        ".[] | select(.draft == false and .user.type == \"User\" and .head.repo.fork == true"
        f" and .head.repo.full_name != \"{REPO}\")"
        " | {number, sha: .head.sha, author: .user.login}")
    runs = gh_lines(
        f"repos/{REPO}/actions/workflows/claude.yml/runs"
        f"?event=workflow_dispatch&created=%3E%3D{since}&per_page=100",
        # GitHub returns at most 1,000 filtered runs, and the limits need them all.
        "if .total_count >= 1000 then error(\"Incomplete run history\") else . end"
        " | .workflow_runs[] | {title: .display_title, actor: .actor.login, status, conclusion,"
        " created: .created_at}")

    retry_after = (now - timedelta(hours=RETRY_HOURS)).strftime("%Y-%m-%dT%H:%M:%SZ")
    attempts, recent, busy, used_today = Counter(), set(), set(), Counter()
    for run in runs:
        match = TITLE.fullmatch(run["title"])
        if not match:
            continue
        number, sha = int(match[1]), match[2]
        if run["status"] != "completed":
            # Also for a maintainer's own review: GitHub keeps only one waiting
            # run per pull request, and a new one would replace it.
            busy.add(number)
        if run["actor"] != BOT or not sha:
            continue
        attempts[number, sha] += 1
        if run["created"] > retry_after:
            recent.add((number, sha))
        if run["created"].startswith(today):
            used_today[number] += 1

    total, starts = sum(used_today.values()), 0
    # Closed pull requests and drafts still count towards their author's limit.
    authors = {pull["number"]: pull["author"] for pull in pulls}
    by_author = Counter()
    for number, used in used_today.items():
        if number not in authors:
            try:
                [authors[number]] = gh_lines(f"repos/{REPO}/pulls/{number}", ".user.login | tojson")
            except subprocess.CalledProcessError:
                # GitHub hides pull requests of removed accounts. They count only in total.
                authors[number] = None
        by_author[authors[number]] += used

    # Pull requests with the fewest reviews today go first, then the oldest.
    for pull in sorted(pulls, key=lambda pull: (used_today[pull["number"]], pull["number"])):
        number, sha, author = pull["number"], pull["sha"], pull["author"]
        key = number, sha
        if number in busy or key in recent or attempts[key] >= MAX_ATTEMPTS:
            continue
        if total >= max_daily:
            print(f"Daily limit of {max_daily} fork reviews reached. The rest waits.")
            break
        if starts >= MAX_STARTS:
            print(f"Started {starts} reviews. The rest waits for the next timer run.")
            break
        if by_author[author] >= max_author:
            print(f"#{number} waits: its author has had {max_author} reviews today.")
            continue
        if has_review(number, sha):
            continue
        subprocess.run(
            ["gh", "api", "--method", "POST", f"repos/{REPO}/actions/workflows/claude.yml/dispatches",
             "-f", "ref=main", "-f", "inputs[mode]=review-pr",
             "-f", f"inputs[number]={number}", "-f", f"inputs[head_sha]={sha}"], check=True)
        print(f"Started the review of #{number} at {sha}.")
        total += 1
        starts += 1
        by_author[author] += 1


if __name__ == "__main__":
    main()
