"""A documented global flag, and a typo'd verb, must not become billed LLM calls."""

import sys
import unittest
from unittest import mock

import praisonai.__main__ as dispatcher


class TestDispatcherRouting(unittest.TestCase):
    def setUp(self):
        self._argv = sys.argv
        dispatcher._global_option_names_cache = None
        dispatcher._run_option_names_cache = None

    def tearDown(self):
        sys.argv = self._argv
        dispatcher._global_option_names_cache = None
        dispatcher._run_option_names_cache = None

    def route(self, argv):
        """Return ('typer'|'legacy', argv) or ('exit', (code, stderr))."""
        sys.argv = ["praisonai", *argv]
        with mock.patch.object(dispatcher, "_run_typer") as typer, \
             mock.patch.object(dispatcher, "_run_legacy") as legacy, \
             mock.patch("builtins.print") as printed:
            try:
                dispatcher.main()
            except SystemExit as exc:
                text = " ".join(str(c.args[0]) for c in printed.call_args_list if c.args)
                return "exit", (exc.code, text)
        if typer.called:
            return "typer", typer.call_args.args[0]
        return ("legacy", legacy.call_args.args[0]) if legacy.called else ("none", None)

    def test_output_format_long_and_short_form_reach_typer(self):
        # THE BUG: the long form used to be ('legacy', [...]) — `version`
        # dropped, `json` billed to an LLM, exit 0.
        self.assertEqual(self.route(["--output-format", "json", "version"]),
                         ("typer", ["--output-format", "json", "version"]))
        self.assertEqual(self.route(["-o", "json", "version"]),
                         ("typer", ["-o", "json", "version"]))

    def test_global_flag_is_hoisted_ahead_of_run(self):
        # Click accepts a group option only before the subcommand.
        self.assertEqual(self.route(["--output-format", "json", "hello"]),
                         ("typer", ["--output-format", "json", "run", "hello"]))
        self.assertEqual(self.route(["--output-format", "json", "agents.yaml"]),
                         ("typer", ["--output-format", "json", "run", "agents.yaml"]))

    def test_shared_short_opt_stays_with_run(self):
        # ``-o`` is declared by BOTH run and the root callback; never hoisted.
        self.assertNotIn("-o", dispatcher._global_only_option_names())
        self.assertEqual(self.route(["hello", "-o", "json"]),
                         ("typer", ["run", "hello", "-o", "json"]))

    def test_legacy_prompt_flag_reaches_modern_run_in_all_forms(self):
        self.assertEqual(self.route(["-p", "hello"]), ("typer", ["run", "hello"]))
        self.assertEqual(
            self.route(["-p", "hi", "--output", "json"]),
            ("typer", ["run", "hi", "--output", "json"]),
        )
        self.assertEqual(
            self.route(["--prompt", "hi", "--output", "json"]),
            ("typer", ["run", "hi", "--output", "json"]),
        )
        self.assertEqual(
            self.route(["--prompt=hi", "--output", "json"]),
            ("typer", ["run", "hi", "--output", "json"]),
        )
        self.assertEqual(
            self.route(["-p=hi", "--output", "json"]),
            ("typer", ["run", "hi", "--output", "json"]),
        )
        self.assertEqual(
            self.route(["-p", "hi", "--json"]),
            ("typer", ["--json", "run", "hi"]),
        )
        self.assertEqual(
            self.route(["--json", "-p=hi"]),
            ("typer", ["--json", "run", "hi"]),
        )
        self.assertEqual(
            self.route(["--output-format", "json", "-p", "hello"]),
            ("typer", ["--output-format", "json", "run", "hello"]),
        )
        self.assertEqual(
            self.route(["-p", "hello", "--output-format", "json"]),
            ("typer", ["--output-format", "json", "run", "hello"]),
        )
        self.assertEqual(
            self.route(["-o", "json", "-p", "hello"]),
            ("typer", ["run", "hello", "-o", "json"]),
        )
        self.assertEqual(
            self.route(["--output-format", "jsonl", "-p", "hello"]),
            ("typer", ["--output-format", "jsonl", "run", "hello"]),
        )

    def test_prompt_flag_never_misroutes_subcommand_typo_or_yaml(self):
        import os
        import tempfile

        # Subcommand name after -p is a prompt string, never the chat subcommand.
        self.assertEqual(self.route(["-p", "chat"]), ("typer", ["run", "chat"]))
        self.assertEqual(
            self.route(["--prompt=chat", "--output", "json"]),
            ("typer", ["run", "chat", "--output", "json"]),
        )
        # Mistyped command after -p is a prompt string, never exit-2 suggestion.
        self.assertEqual(self.route(["-p", "deploi"]), ("typer", ["run", "deploi"]))
        self.assertEqual(
            self.route(["-p=deploi", "--output", "json"]),
            ("typer", ["run", "deploi", "--output", "json"]),
        )
        # Legacy verb after -p is a prompt string, never legacy command dispatch.
        self.assertEqual(self.route(["-p", "thinking"]), ("typer", ["run", "thinking"]))

        # YAML filename after -p is a prompt string, never a YAML workflow file
        # — even when the file exists on disk.
        seen_yaml_routing = []
        with tempfile.TemporaryDirectory() as tmp:
            yaml_path = os.path.join(tmp, "agents.yaml")
            with open(yaml_path, "w", encoding="utf-8") as fh:
                fh.write("framework: praisonai\n")

            from praisonai_code.cli.commands import run as run_cmd

            def fake_typer(args):
                seen_yaml_routing.append(run_cmd._is_yaml_file(yaml_path))

            sys.argv = ["praisonai", "-p", yaml_path, "--output", "json"]
            with mock.patch.object(dispatcher, "_run_typer", side_effect=fake_typer) as typer, \
                 mock.patch.object(dispatcher, "_run_legacy") as legacy:
                dispatcher.main()

            typer.assert_called_once_with(["run", yaml_path, "--output", "json"])
            legacy.assert_not_called()
            self.assertEqual(seen_yaml_routing, [False])
            self.assertTrue(run_cmd._is_yaml_file(yaml_path))

        self.assertEqual(
            self.route(["-p", "agents.yaml"]),
            ("typer", ["run", "agents.yaml"]),
        )

    def test_prompt_flag_preserves_legacy_fallback_with_original_argv(self):
        for argv in (
            ["-p", "hi", "--serve"],
            ["--prompt=hi", "--serve"],
            ["-p=hi", "--serve"],
            ["-p", "hi", "--auto"],
            ["-p", "hi", "-s"],
            ["-p", "hi", "-p"],
        ):
            with self.subTest(argv=argv):
                self.assertEqual(self.route(argv), ("legacy", argv))

    def test_prompt_flag_preserves_legacy_errors_for_missing_separated_values(self):
        for argv in (
            ["-p", "hi", "-p", "--json"],
            ["-p", "--json"],
            ["-p", "chat", "--prompt", "--json"],
            ["-p", "--json", "chat"],
        ):
            with self.subTest(argv=argv):
                self.assertEqual(self.route(argv), ("legacy", argv))

    def test_prompt_flag_routes_valid_dash_leading_values_as_text(self):
        for args, prompt in (
            (["-p", "-1.5"], "-1.5"),
            (["-p", "- words with a dash"], "- words with a dash"),
            (["--prompt=--json"], "--json"),
        ):
            with self.subTest(args=args):
                self.assertEqual(self.route(args), ("typer", ["run", "--", prompt]))

    def test_prompt_flag_splits_short_options_with_inline_values(self):
        self.assertEqual(
            self.route(["-p", "hi", "-t=tools.py", "-o=json"]),
            ("typer", ["run", "hi", "-t", "tools.py", "-o", "json"]),
        )
        # Current root options are long-only or also belong to run. Normalize
        # a short value-taking global before hoisting it as well.
        with mock.patch.object(dispatcher, "_global_only_option_names", return_value={"-m"}):
            self.assertEqual(
                dispatcher._build_explicit_prompt_run_argv(
                    "hi", ["-m=gpt-4o", "-o=json"], {"-m", "-o"}
                ),
                ["-m", "gpt-4o", "run", "hi", "-o", "json"],
            )

    def test_prompt_flag_keeps_the_legacy_editor_output(self):
        for argv in (
            ["-p", "hi", "--output", "editor"],
            ["-p", "hi", "--output=editor"],
        ):
            with self.subTest(argv=argv):
                self.assertEqual(self.route(argv), ("legacy", argv))

    def test_explicit_prompt_rejects_invalid_output_with_global_flags(self):
        from contextlib import redirect_stderr
        from io import StringIO

        from praisonai.cli.legacy.dispatch.argparse_builder import build_argument_parser

        for argv in (
            ["-p", "hi", "--output", "typo", "--json"],
            ["-p", "hi", "--output=typo", "--output-format", "json"],
            ["-p", "hi", "--output=typo", "--output", "json", "--dry-run"],
        ):
            with self.subTest(argv=argv):
                sys.argv = ["praisonai", *argv]
                stderr = StringIO()
                with redirect_stderr(stderr), mock.patch.object(dispatcher, "_run_typer") as typer, \
                     mock.patch.object(dispatcher, "_run_legacy", side_effect=lambda _: build_argument_parser(False)):
                    with self.assertRaises(SystemExit) as exit_info:
                        dispatcher.main()
                self.assertEqual(exit_info.exception.code, 2)
                self.assertIn("argument --output: invalid choice: 'typo'", stderr.getvalue())
                typer.assert_not_called()

    def test_explicit_prompt_output_modes_with_global_flags(self):
        for args in (
            ["--output", "editor", "--json"],
            ["--output=editor", "--output-format=json"],
        ):
            argv = ["-p", "hi", *args]
            with self.subTest(argv=argv):
                self.assertEqual(self.route(argv), ("legacy", argv))

        for args, forwarded in (
            (["--output", "jsonl", "--json"], ["--json", "run", "hi", "--output", "jsonl"]),
            (["--output=actions", "--output-format", "json"],
             ["--output-format", "json", "run", "hi", "--output=actions"]),
        ):
            argv = ["-p", "hi", *args]
            with self.subTest(argv=argv):
                self.assertEqual(self.route(argv), ("typer", forwarded))

    def test_editor_output_rejects_a_modern_run_option_before_dispatch(self):
        from contextlib import redirect_stderr
        from io import StringIO

        for options, incompatible in (
            (["--dry-run"], "--dry-run"),
            (["--output", "json", "--dry-run"], "--dry-run"),
            (["--explain", "--llm=model-name"], "--explain"),
            (["--explain", "--llm", "model-name"], "--explain"),
        ):
            argv = ["-p", "hi", *options, "--output", "editor"]
            with self.subTest(argv=argv):
                sys.argv = ["praisonai", *argv]
                stderr = StringIO()
                with redirect_stderr(stderr), mock.patch.object(dispatcher, "_run_typer") as typer, \
                     mock.patch.object(dispatcher, "_run_legacy") as legacy:
                    with self.assertRaises(SystemExit) as exit_info:
                        dispatcher.main()
                self.assertEqual(exit_info.exception.code, 2)
                self.assertIn(f"--output editor cannot be combined with {incompatible}", stderr.getvalue())
                typer.assert_not_called()
                legacy.assert_not_called()

    def test_explicit_prompt_uses_the_last_output_mode(self):
        for options, forwarded in (
            (["--output", "json", "--dry-run"], ["--output", "json", "--dry-run"]),
            (["-o=json", "--dry-run"], ["-o", "json", "--dry-run"]),
            (["--output", "actions"], ["--output", "actions"]),
        ):
            argv = ["-p", "hi", "--output", "editor", *options]
            with self.subTest(argv=argv):
                self.assertEqual(
                    self.route(argv),
                    ("typer", ["run", "hi", "--output", "editor", *forwarded]),
                )

    def test_global_formatting_preserves_legacy_prompt_behavior(self):
        for legacy_flags in (
            ["--resume", "chat-session"],
            ["-q"],
            ["-v", "-v"],
            ["--framework", "crewai"],
        ):
            for global_flags in (["--json"], ["--output-format", "json"]):
                argv = ["-p", "hi", *legacy_flags, *global_flags]
                with self.subTest(argv=argv):
                    self.assertEqual(self.route(argv), ("legacy", argv))

        self.assertEqual(
            self.route(["-p", "hi", "--resume", "run-id", "--durable", "--json"]),
            ("typer", ["--json", "run", "hi", "--resume", "run-id", "--durable"]),
        )

    def test_explicit_prompt_keeps_legacy_compatible_variants(self):
        for args in (
            ["--resume", "chat-session"],
            ["--resume", "chat-session", "--output", "json"],
            ["--image", "first.png,second.png"],
            ["--framework", "crewai"],
            ["-q"],
            ["-v", "-v"],
        ):
            argv = ["-p", "hi", *args]
            with self.subTest(argv=argv):
                self.assertEqual(self.route(argv), ("legacy", argv))

    def test_explicit_prompt_with_file_keeps_cli_compatibility(self):
        argv = ["-p", "hi", "--file", "notes.yaml", "--resume", "chat-session"]
        self.assertEqual(self.route(argv), ("legacy", argv))

    def test_explicit_prompt_keeps_modern_only_options(self):
        self.assertEqual(
            self.route(["-p", "hi", "--durable", "--resume", "run-id"]),
            ("typer", ["run", "hi", "--durable", "--resume", "run-id"]),
        )
        self.assertEqual(
            self.route(["-p", "hi", "--image", "first.png", "--image", "second.png"]),
            ("typer", ["run", "hi", "--image", "first.png", "--image", "second.png"]),
        )

    def test_explicit_prompt_preserves_missing_legacy_option_values(self):
        for argv in (
            ["-p", "hi", "--model", "--output=json"],
            ["--tools", "--output=json", "-p", "hi"],
            ["-p", "hi", "--model"],
        ):
            with self.subTest(argv=argv):
                self.assertEqual(self.route(argv), ("legacy", argv))

    def test_explicit_prompt_accepts_inline_and_modern_dash_prefixed_values(self):
        for args in (["--model=--output=json"], ["--session", "-custom"]):
            with self.subTest(args=args):
                self.assertEqual(self.route(["-p", "hi", *args]), ("typer", ["run", "hi", *args]))

    def test_explicit_prompt_mode_does_not_reach_child_processes(self):
        import subprocess
        from pathlib import Path
        from tempfile import TemporaryDirectory

        from praisonai_code.cli.commands import run

        with TemporaryDirectory() as temp_dir:
            yaml_file = Path(temp_dir) / "agents.yaml"
            yaml_file.write_text("framework: praisonai\n", encoding="utf-8")

            def fake_typer(_argv):
                self.assertFalse(run._is_yaml_file(str(yaml_file)))
                result = subprocess.run(
                    [
                        sys.executable, "-c",
                        "import sys; from praisonai_code.cli.commands.run import _is_yaml_file; "
                        "sys.exit(0 if _is_yaml_file(sys.argv[1]) else 1)",
                        str(yaml_file),
                    ],
                    capture_output=True, check=False, timeout=30,
                )
                self.assertEqual(result.returncode, 0, result.stderr)

            sys.argv = ["praisonai", "-p", str(yaml_file), "--command", "review"]
            with mock.patch.object(dispatcher, "_run_typer", side_effect=fake_typer) as typer:
                dispatcher.main()
            typer.assert_called_once()
            self.assertTrue(run._is_yaml_file(str(yaml_file)))

    def test_legacy_escape_hatch_survives(self):
        self.assertEqual(self.route(["agents.yaml", "--serve"]),
                         ("legacy", ["agents.yaml", "--serve"]))

    def test_typoed_verb_exits_2_without_llm_call(self):
        # THE BUG: used to reach `run` as the prompt "deploi", spend an LLM
        # call, create a session, and exit 1 after a wall of auth errors.
        for typo, expected in (("deploi", "deploy"), ("versoin", "version"),
                               ("cofig", "config"), ("memry", "memory")):
            kind, (code, text) = self.route([typo])
            self.assertEqual((kind, code), ("exit", 2), f"{typo!r}")
            self.assertIn(f"No such command '{typo}'", text)
            self.assertIn(expected, text, f"{typo!r} should suggest {expected!r}")

    def test_truncation_typo_exits_2_without_llm_call(self):
        # REGRESSION: a truncation of a command (``deplo`` for ``deploy``) is a
        # typo. It used to be spared by the ``cmd.startswith(first_cmd)`` half of
        # the prefix filter and forwarded to ``run``, spending a billed LLM call
        # per invocation. It must be caught and suggested, not billed.
        for typo, expected in (("deplo", "deploy"), ("versio", "version"),
                               ("serv", "serve"), ("tes", "test")):
            kind, (code, text) = self.route([typo])
            self.assertEqual((kind, code), ("exit", 2), f"{typo!r}")
            self.assertIn(f"No such command '{typo}'", text)
            self.assertIn(expected, text, f"{typo!r} should suggest {expected!r}")

    def test_genuine_prompts_are_untouched(self):
        self.assertEqual(self.route(["hello"]), ("typer", ["run", "hello"]))
        self.assertEqual(self.route(["deploi", "the", "app"]),
                         ("typer", ["run", "deploi the app"]))

    def test_plural_of_command_is_a_prompt_not_a_typo(self):
        # A plural/extension of a command word scores >= 0.8 on difflib but is a
        # legitimate one-word prompt, not a typo — it must reach ``run``, never
        # ``exit 2``. (``tests`` for ``test``, ``server`` for ``serve``, ...)
        for word in ("tests", "runs", "apps", "codes", "server"):
            self.assertEqual(
                self.route([word]),
                ("typer", ["run", word]),
                f"{word!r} is a valid prompt, must not be blocked as a typo",
            )
            self.assertEqual(
                dispatcher._mistyped_command_suggestions([word], word),
                [],
                f"{word!r} shares a command prefix; no suggestion",
            )

    def test_documented_words_without_a_command_give_a_hint(self):
        for line, hint in (
            ("background list --status running", "praisonai schedule"),
            ("background status task_1 --json", "praisonai schedule"),
            ("background submit --recipe x", "praisonai schedule"),
            ("background", "praisonai schedule"),
            ("policy check tool:delete_file", "praisonai permissions"),
            ("policy --help", "praisonai permissions"),
        ):
            kind, (code, text) = self.route(line.split())
            self.assertEqual((kind, code), ("exit", 2), line)
            self.assertIn(hint, text, line)

    def test_prompts_that_start_with_such_a_word_are_untouched(self):
        for line in ("background music ideas for a cafe", "background list of artists",
                     "policy check for my travel expenses", "policy ideas"):
            self.assertEqual(self.route(line.split()), ("typer", ["run", line]))
        self.assertEqual(self.route(["background list"]), ("typer", ["run", "background list"]))

    def test_help_of_a_verb_that_only_the_legacy_dispatcher_knows(self):
        self.assertEqual(self.route(["persistence", "--help"]), ("legacy", ["persistence", "help"]))
        self.assertEqual(self.route(["migrate", "--help"]), ("legacy", ["migrate", "--help"]))
        self.assertEqual(self.route(["memory", "--help"]), ("typer", ["memory", "--help"]))
        self.assertEqual(self.route(["--help"]), ("typer", ["--help"]))

    def test_yaml_exact_command_and_failed_discovery_disable_the_guard(self):
        m = dispatcher._mistyped_command_suggestions
        self.assertEqual(m(["deploi.yaml"], "deploi.yaml"), [])
        self.assertEqual(m(["deploy"], "deploy"), [])
        with mock.patch.object(dispatcher, "_get_typer_commands", return_value=set()):
            self.assertEqual(m(["deploi"], "deploi"), [])


if __name__ == "__main__":
    unittest.main()
