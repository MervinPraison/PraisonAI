# Agent Instructions

This file is a fixed benchmark fixture: a typical project-level instruction file
of about 1 KB. The suite runs the token workload once in an empty directory and
once in this directory, to measure how much project context a framework loads
into every request on its own.

## Project guidelines
- Follow the existing code style and conventions.
- Keep changes small and test them.
- Do not add new dependencies without a reason.
- Prefer clear names over comments.
- Document public functions with a one-line docstring.
- Run the unit tests before opening a pull request.
- Keep pull requests under 100 changed lines where possible.
- Never commit secrets, keys or credentials.
