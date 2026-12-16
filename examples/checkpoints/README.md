# Inspect saved workspace checkpoints

Use the Python CLI to list saved checkpoints and compare two snapshots before
deciding whether to restore either one.

```sh
praisonai checkpoint list --limit 5 --json
praisonai checkpoint diff <older-id> last --json
```

The list is newest-first and includes full IDs, messages, and timestamps. An
empty list is emitted as `[]`. Pass an ID or short ID from the list as the
first diff argument. `last` selects the newest checkpoint. The diff reports
relative file paths and line counts. Both commands also support the default
human-readable output when you omit `--json`.

JSON output requires a version of `praisonaiagents` with strict checkpoint
reads. Older SDKs still support the human-readable commands.
Use the full ID if a prefix matches multiple checkpoints. JSON comparisons
search the entire history. Moves appear as a deletion and an addition.
After a restore, pass the printed undo ID to `praisonai checkpoint restore <id>`
to recover the previous workspace. A clean restore keeps one undo slot until
the next clean restore. Unsaved work gets its own pinned snapshot. Explicit
IDs can select pinned history, while `last` and the list follow the current tip.
Human previews escape control characters in paths. JSON preserves the original names.
The list omits unmeasured change counts. Use `diff` for line counts.
Restore stops if the target would overwrite an excluded file. A concurrent
writer must finish before you can restore. One-shot `code --revert` requires
strict checkpoint reads and stops if the comparison fails.
If history cannot be read or the comparison fails, the JSON commands exit
with status 1 and write a diagnostic to stderr, leaving stdout empty.
