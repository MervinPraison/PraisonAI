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
