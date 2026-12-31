"""CLI-22: documented environment variables of ``praisonai rag`` work with precedence.

Precedence: explicit CLI option > environment variable > config file > default.

The five documented variables (docs/rag/cli.mdx):
- PRAISONAI_COLLECTION
- PRAISONAI_TOP_K
- PRAISONAI_HYBRID
- PRAISONAI_RERANK
- PRAISONAI_MODEL
"""

import json
from unittest.mock import MagicMock, patch

import pytest
from typer.testing import CliRunner

import praisonai.cli.commands.rag as rag
from praisonai_code.cli.commands import serve
from praisonaiagents.rag.models import RAGResult, RetrievalStrategy

runner = CliRunner()

RAG_ENV_VARS = (
    "PRAISONAI_COLLECTION",
    "PRAISONAI_TOP_K",
    "PRAISONAI_HYBRID",
    "PRAISONAI_RERANK",
    "PRAISONAI_MODEL",
    "PRAISONAI_SERVE_API_KEY",
)


@pytest.fixture(autouse=True)
def _clean_rag_env(monkeypatch):
    for var in RAG_ENV_VARS:
        monkeypatch.delenv(var, raising=False)


def _capture_query(args, *, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    seen = {}

    class FakeKnowledge:
        def __init__(self, config=None, verbose=False):
            seen["knowledge_config"] = config

    class FakeRAG:
        def __init__(self, knowledge=None, config=None, **kwargs):
            seen["rag_config"] = config

        def query(self, question, **scope):
            return RAGResult(answer="ok")

    with patch("praisonaiagents.knowledge.Knowledge", FakeKnowledge), \
            patch("praisonaiagents.rag.RAG", FakeRAG):
        result = runner.invoke(rag.app, ["query", *args])
    return result, seen


class TestRagQueryEnvVars:
    def test_honors_all_five_env_vars_when_cli_omitted(self, monkeypatch, tmp_path):
        monkeypatch.setenv("PRAISONAI_COLLECTION", "my_docs")
        monkeypatch.setenv("PRAISONAI_TOP_K", "10")
        monkeypatch.setenv("PRAISONAI_HYBRID", "true")
        monkeypatch.setenv("PRAISONAI_RERANK", "true")
        monkeypatch.setenv("PRAISONAI_MODEL", "gpt-6-luna-custom")

        result, seen = _capture_query(["What is new?"], monkeypatch=monkeypatch, tmp_path=tmp_path)

        assert result.exit_code == 0, result.output
        vs = seen["knowledge_config"]["vector_store"]["config"]
        assert vs["collection_name"] == "my_docs"
        assert vs["path"] == "./.praisonai/knowledge/my_docs"
        assert seen["knowledge_config"]["retrieval"] == {"strategy": "hybrid"}
        cfg = seen["rag_config"]
        assert cfg.top_k == 10
        assert cfg.retrieval_strategy == RetrievalStrategy.HYBRID
        assert cfg.rerank is True
        assert cfg.model == "gpt-6-luna-custom"

    def test_cli_options_override_env_vars(self, monkeypatch, tmp_path):
        monkeypatch.setenv("PRAISONAI_COLLECTION", "env_docs")
        monkeypatch.setenv("PRAISONAI_TOP_K", "10")
        monkeypatch.setenv("PRAISONAI_HYBRID", "true")
        monkeypatch.setenv("PRAISONAI_RERANK", "true")
        monkeypatch.setenv("PRAISONAI_MODEL", "env-model")

        result, seen = _capture_query(
            ["Question?", "--collection", "cli_docs", "--top-k", "3", "--no-hybrid", "--no-rerank"],
            monkeypatch=monkeypatch,
            tmp_path=tmp_path,
        )

        assert result.exit_code == 0, result.output
        assert seen["knowledge_config"]["vector_store"]["config"]["collection_name"] == "cli_docs"
        assert "retrieval" not in seen["knowledge_config"]
        cfg = seen["rag_config"]
        assert cfg.top_k == 3
        assert cfg.retrieval_strategy == RetrievalStrategy.BASIC
        assert cfg.rerank is False
        assert cfg.model == "env-model"

    def test_explicit_default_cli_values_still_override_env_vars(self, monkeypatch, tmp_path):
        monkeypatch.setenv("PRAISONAI_COLLECTION", "env_docs")
        monkeypatch.setenv("PRAISONAI_TOP_K", "10")
        monkeypatch.setenv("PRAISONAI_HYBRID", "false")
        monkeypatch.setenv("PRAISONAI_RERANK", "false")

        result, seen = _capture_query(
            ["Question?", "--collection", "default", "--top-k", "5", "--hybrid", "--rerank"],
            monkeypatch=monkeypatch,
            tmp_path=tmp_path,
        )

        assert result.exit_code == 0, result.output
        assert seen["knowledge_config"]["vector_store"]["config"]["collection_name"] == "default"
        cfg = seen["rag_config"]
        assert cfg.top_k == 5
        assert cfg.retrieval_strategy == RetrievalStrategy.HYBRID
        assert cfg.rerank is True

    @pytest.mark.parametrize("raw,expected", [
        ("true", True), ("TRUE", True), ("1", True), ("yes", True), ("on", True),
        ("false", False), ("FALSE", False), ("0", False), ("no", False), ("off", False),
    ])
    def test_boolean_env_parsing(self, raw, expected, monkeypatch, tmp_path):
        monkeypatch.setenv("PRAISONAI_HYBRID", f" {raw} ")
        monkeypatch.setenv("PRAISONAI_RERANK", f" {raw} ")

        result, seen = _capture_query(["Question?"], monkeypatch=monkeypatch, tmp_path=tmp_path)

        assert result.exit_code == 0, result.output
        cfg = seen["rag_config"]
        assert cfg.retrieval_strategy == (RetrievalStrategy.HYBRID if expected else RetrievalStrategy.BASIC)
        assert cfg.rerank is expected

    def test_blank_env_vars_fall_back_to_defaults(self, monkeypatch, tmp_path):
        for var in ("PRAISONAI_COLLECTION", "PRAISONAI_TOP_K", "PRAISONAI_HYBRID", "PRAISONAI_RERANK", "PRAISONAI_MODEL"):
            monkeypatch.setenv(var, "   ")

        result, seen = _capture_query(["Question?"], monkeypatch=monkeypatch, tmp_path=tmp_path)

        assert result.exit_code == 0, result.output
        assert seen["knowledge_config"]["vector_store"]["config"]["collection_name"] == "default"
        cfg = seen["rag_config"]
        assert cfg.top_k == 5
        assert cfg.retrieval_strategy == RetrievalStrategy.BASIC
        assert cfg.rerank is False
        assert cfg.model is None

    @pytest.mark.parametrize("var,bad_val", [
        ("PRAISONAI_TOP_K", "not-an-int"),
        ("PRAISONAI_TOP_K", "0"),
        ("PRAISONAI_TOP_K", "-5"),
        ("PRAISONAI_HYBRID", "maybe"),
        ("PRAISONAI_RERANK", "sometimes"),
    ])
    def test_invalid_env_value_fails_with_clear_error(self, var, bad_val, monkeypatch, tmp_path):
        monkeypatch.setenv(var, bad_val)

        result, _ = _capture_query(["Question?"], monkeypatch=monkeypatch, tmp_path=tmp_path)

        assert result.exit_code == 1
        assert var in result.output

    def test_cli_override_ignores_invalid_env_for_same_option(self, monkeypatch, tmp_path):
        monkeypatch.setenv("PRAISONAI_TOP_K", "not-an-int")

        result, seen = _capture_query(["Question?", "--top-k", "4"], monkeypatch=monkeypatch, tmp_path=tmp_path)

        assert result.exit_code == 0, result.output
        assert seen["rag_config"].top_k == 4

    def test_precedence_cli_over_env_over_config_file_over_default(self, monkeypatch, tmp_path):
        cfg_file = tmp_path / "rag.yaml"
        cfg_file.write_text(
            "knowledge:\n"
            "  collection: yaml_docs\n"
            "retrieval:\n"
            "  top_k: 8\n"
            "  hybrid: true\n"
            "  rerank: true\n"
            "rag:\n"
            "  model: yaml-model\n",
            encoding="utf-8",
        )

        # Config file beats defaults when env and CLI are absent
        res_yaml, seen_yaml = _capture_query(["Q?", "-f", str(cfg_file)], monkeypatch=monkeypatch, tmp_path=tmp_path)
        assert res_yaml.exit_code == 0, res_yaml.output
        assert seen_yaml["knowledge_config"]["vector_store"]["config"]["collection_name"] == "yaml_docs"
        assert seen_yaml["rag_config"].top_k == 8
        assert seen_yaml["rag_config"].retrieval_strategy == RetrievalStrategy.HYBRID
        assert seen_yaml["rag_config"].rerank is True
        assert seen_yaml["rag_config"].model == "yaml-model"

        # Env beats config file
        monkeypatch.setenv("PRAISONAI_COLLECTION", "env_docs")
        monkeypatch.setenv("PRAISONAI_TOP_K", "12")
        monkeypatch.setenv("PRAISONAI_HYBRID", "false")
        monkeypatch.setenv("PRAISONAI_RERANK", "false")
        monkeypatch.setenv("PRAISONAI_MODEL", "env-model")
        res_env, seen_env = _capture_query(["Q?", "-f", str(cfg_file)], monkeypatch=monkeypatch, tmp_path=tmp_path)
        assert res_env.exit_code == 0, res_env.output
        assert seen_env["knowledge_config"]["vector_store"]["config"]["collection_name"] == "env_docs"
        assert seen_env["rag_config"].top_k == 12
        assert seen_env["rag_config"].retrieval_strategy == RetrievalStrategy.BASIC
        assert seen_env["rag_config"].rerank is False
        assert seen_env["rag_config"].model == "env-model"

        # CLI beats env and config file
        res_cli, seen_cli = _capture_query(
            ["Q?", "-f", str(cfg_file), "-c", "cli_docs", "-k", "2", "--hybrid", "--rerank"],
            monkeypatch=monkeypatch,
            tmp_path=tmp_path,
        )
        assert res_cli.exit_code == 0, res_cli.output
        assert seen_cli["knowledge_config"]["vector_store"]["config"]["collection_name"] == "cli_docs"
        assert seen_cli["rag_config"].top_k == 2
        assert seen_cli["rag_config"].retrieval_strategy == RetrievalStrategy.HYBRID
        assert seen_cli["rag_config"].rerank is True
        assert seen_cli["rag_config"].model == "env-model"

    def test_env_and_cli_override_yaml_knowledge_vector_store_and_retrieval(self, monkeypatch, tmp_path):
        cfg_file = tmp_path / "rag_knowledge.yaml"
        cfg_file.write_text(
            "knowledge:\n"
            "  vector_store:\n"
            "    provider: chroma\n"
            "    config:\n"
            "      collection_name: yaml_coll\n"
            "      path: /tmp/yaml_store\n"
            "  retrieval:\n"
            "    strategy: basic\n",
            encoding="utf-8",
        )

        # Without env or CLI, YAML knowledge.vector_store & retrieval are preserved
        res_yaml, seen_yaml = _capture_query(["Q?", "-f", str(cfg_file)], monkeypatch=monkeypatch, tmp_path=tmp_path)
        assert res_yaml.exit_code == 0, res_yaml.output
        assert seen_yaml["knowledge_config"]["vector_store"]["config"]["collection_name"] == "yaml_coll"
        assert seen_yaml["knowledge_config"]["vector_store"]["config"]["path"] == "/tmp/yaml_store"
        assert seen_yaml["knowledge_config"]["retrieval"]["strategy"] == "basic"
        assert seen_yaml["rag_config"].retrieval_strategy == RetrievalStrategy.BASIC

        # PRAISONAI_COLLECTION and PRAISONAI_HYBRID override YAML knowledge.vector_store & knowledge.retrieval
        monkeypatch.setenv("PRAISONAI_COLLECTION", "env_coll")
        monkeypatch.setenv("PRAISONAI_HYBRID", "true")
        res_env, seen_env = _capture_query(["Q?", "-f", str(cfg_file)], monkeypatch=monkeypatch, tmp_path=tmp_path)
        assert res_env.exit_code == 0, res_env.output
        assert seen_env["knowledge_config"]["vector_store"]["config"]["collection_name"] == "env_coll"
        assert seen_env["knowledge_config"]["vector_store"]["config"]["path"] == "./.praisonai/knowledge/env_coll"
        assert seen_env["knowledge_config"]["retrieval"]["strategy"] == "hybrid"
        assert seen_env["rag_config"].retrieval_strategy == RetrievalStrategy.HYBRID

        # Explicit CLI --collection and --no-hybrid override both env vars and YAML
        res_cli, seen_cli = _capture_query(
            ["Q?", "-f", str(cfg_file), "--collection", "cli_coll", "--no-hybrid"],
            monkeypatch=monkeypatch,
            tmp_path=tmp_path,
        )
        assert res_cli.exit_code == 0, res_cli.output
        assert seen_cli["knowledge_config"]["vector_store"]["config"]["collection_name"] == "cli_coll"
        assert seen_cli["knowledge_config"]["vector_store"]["config"]["path"] == "./.praisonai/knowledge/cli_coll"
        assert seen_cli["knowledge_config"]["retrieval"]["strategy"] == "basic"
        assert seen_cli["rag_config"].retrieval_strategy == RetrievalStrategy.BASIC

    def test_env_false_and_cli_hybrid_override_yaml_knowledge_retrieval_hybrid(self, monkeypatch, tmp_path):
        cfg_file = tmp_path / "rag_hybrid.yaml"
        cfg_file.write_text(
            "knowledge:\n"
            "  retrieval:\n"
            "    strategy: hybrid\n",
            encoding="utf-8",
        )

        # YAML knowledge.retrieval.strategy=hybrid applies when env and CLI are unset
        res_yaml, seen_yaml = _capture_query(["Q?", "-f", str(cfg_file)], monkeypatch=monkeypatch, tmp_path=tmp_path)
        assert res_yaml.exit_code == 0, res_yaml.output
        assert seen_yaml["knowledge_config"]["retrieval"]["strategy"] == "hybrid"
        assert seen_yaml["rag_config"].retrieval_strategy == RetrievalStrategy.HYBRID

        # PRAISONAI_HYBRID=false overrides YAML knowledge.retrieval.strategy=hybrid
        monkeypatch.setenv("PRAISONAI_HYBRID", "false")
        res_env, seen_env = _capture_query(["Q?", "-f", str(cfg_file)], monkeypatch=monkeypatch, tmp_path=tmp_path)
        assert res_env.exit_code == 0, res_env.output
        assert seen_env["knowledge_config"]["retrieval"]["strategy"] == "basic"
        assert seen_env["rag_config"].retrieval_strategy == RetrievalStrategy.BASIC

        # Explicit CLI --hybrid overrides PRAISONAI_HYBRID=false and YAML
        res_cli, seen_cli = _capture_query(
            ["Q?", "-f", str(cfg_file), "--hybrid"],
            monkeypatch=monkeypatch,
            tmp_path=tmp_path,
        )
        assert res_cli.exit_code == 0, res_cli.output
        assert seen_cli["knowledge_config"]["retrieval"]["strategy"] == "hybrid"
        assert seen_cli["rag_config"].retrieval_strategy == RetrievalStrategy.HYBRID

    def test_build_knowledge_config_does_not_mutate_file_config(self):
        original = {
            "knowledge": {
                "vector_store": {
                    "provider": "qdrant",
                    "config": {"collection_name": "yaml_qdrant", "url": "http://localhost:6333"},
                },
                "retrieval": {"strategy": "basic", "alpha": 0.5},
            }
        }
        built = rag._build_knowledge_config(
            original,
            collection="override_coll",
            collection_override=True,
            hybrid=True,
            hybrid_override=True,
        )
        assert built["vector_store"]["provider"] == "qdrant"
        assert built["vector_store"]["config"]["collection_name"] == "override_coll"
        assert built["vector_store"]["config"]["url"] == "http://localhost:6333"
        assert built["retrieval"] == {"strategy": "hybrid", "alpha": 0.5}
        # Input dict must remain unmutated
        assert original["knowledge"]["vector_store"]["config"]["collection_name"] == "yaml_qdrant"
        assert original["knowledge"]["retrieval"]["strategy"] == "basic"

    @pytest.mark.parametrize("yaml_top_k", ["true", "false", "0", "-3", "1.5", '"not-an-int"'])
    def test_invalid_yaml_top_k_rejected_cleanly(self, yaml_top_k, monkeypatch, tmp_path):
        cfg_file = tmp_path / "bad_top_k.yaml"
        cfg_file.write_text(f"retrieval:\n  top_k: {yaml_top_k}\n", encoding="utf-8")

        result, _ = _capture_query(["Question?", "-f", str(cfg_file)], monkeypatch=monkeypatch, tmp_path=tmp_path)

        assert result.exit_code == 1
        assert "top_k" in result.output


class TestOtherRagCommandsEnvVars:
    def test_rag_index_env_and_cli_override_yaml_vector_store(self, monkeypatch, tmp_path):
        monkeypatch.chdir(tmp_path)
        doc = tmp_path / "doc.md"
        doc.write_text("hello\n", encoding="utf-8")
        cfg_file = tmp_path / "index.yaml"
        cfg_file.write_text(
            "knowledge:\n"
            "  vector_store:\n"
            "    provider: chroma\n"
            "    config:\n"
            "      collection_name: yaml_idx\n"
            "      path: /tmp/yaml_idx\n",
            encoding="utf-8",
        )
        seen = []

        class FakeKnowledge:
            def __init__(self, config=None, verbose=False):
                seen.append(config["vector_store"]["config"]["collection_name"])

            def add(self, source, **scope):
                return {"results": ["c1"]}

        with patch("praisonaiagents.knowledge.Knowledge", FakeKnowledge):
            res_yaml = runner.invoke(rag.app, ["index", str(doc), "-f", str(cfg_file)])
            monkeypatch.setenv("PRAISONAI_COLLECTION", "env_idx")
            res_env = runner.invoke(rag.app, ["index", str(doc), "-f", str(cfg_file)])
            res_cli = runner.invoke(rag.app, ["index", str(doc), "-f", str(cfg_file), "-c", "cli_idx"])

        assert res_yaml.exit_code == 0, res_yaml.output
        assert res_env.exit_code == 0, res_env.output
        assert res_cli.exit_code == 0, res_cli.output
        assert seen == ["yaml_idx", "env_idx", "cli_idx"]

    def test_rag_chat_and_serve_env_and_cli_override_yaml_knowledge(self, monkeypatch, tmp_path):
        pytest.importorskip("fastapi")
        monkeypatch.chdir(tmp_path)
        cfg_file = tmp_path / "chat_serve.yaml"
        cfg_file.write_text(
            "knowledge:\n"
            "  vector_store:\n"
            "    provider: chroma\n"
            "    config:\n"
            "      collection_name: yaml_cs\n"
            "      path: /tmp/yaml_cs\n"
            "  retrieval:\n"
            "    strategy: basic\n",
            encoding="utf-8",
        )
        monkeypatch.setenv("PRAISONAI_COLLECTION", "env_cs")
        monkeypatch.setenv("PRAISONAI_HYBRID", "true")

        seen_chat = []

        class FakeKnowledge:
            def __init__(self, config=None, verbose=False):
                seen_chat.append(config)

        class FakeRAG:
            def __init__(self, knowledge=None, config=None, **kwargs):
                pass

        with patch("praisonaiagents.knowledge.Knowledge", FakeKnowledge), \
                patch("praisonaiagents.rag.RAG", FakeRAG):
            res_chat_env = runner.invoke(rag.app, ["chat", "-f", str(cfg_file)], input="exit\n")
            res_chat_cli = runner.invoke(
                rag.app,
                ["chat", "-f", str(cfg_file), "-c", "cli_cs", "--no-hybrid"],
                input="exit\n",
            )

        assert res_chat_env.exit_code == 0, res_chat_env.output
        assert res_chat_cli.exit_code == 0, res_chat_cli.output
        assert seen_chat[0]["vector_store"]["config"]["collection_name"] == "env_cs"
        assert seen_chat[0]["retrieval"]["strategy"] == "hybrid"
        assert seen_chat[1]["vector_store"]["config"]["collection_name"] == "cli_cs"
        assert seen_chat[1]["retrieval"]["strategy"] == "basic"

        with patch("uvicorn.run"), \
                patch("praisonaiagents.rag.RAG"), \
                patch("praisonaiagents.knowledge.Knowledge") as mock_knowledge:
            res_srv_env = runner.invoke(rag.app, ["serve", "-f", str(cfg_file)])
            assert res_srv_env.exit_code == 0, res_srv_env.output
            env_cfg = mock_knowledge.call_args.kwargs["config"]
            assert env_cfg["vector_store"]["config"]["collection_name"] == "env_cs"
            assert env_cfg["retrieval"]["strategy"] == "hybrid"

            res_srv_cli = runner.invoke(
                rag.app,
                ["serve", "-f", str(cfg_file), "-c", "cli_cs", "--no-hybrid"],
            )
            assert res_srv_cli.exit_code == 0, res_srv_cli.output
            cli_cfg = mock_knowledge.call_args.kwargs["config"]
            assert cli_cfg["vector_store"]["config"]["collection_name"] == "cli_cs"
            assert cli_cfg["retrieval"]["strategy"] == "basic"
    def test_rag_index_honors_collection_env_and_cli_override(self, monkeypatch, tmp_path):
        monkeypatch.chdir(tmp_path)
        doc = tmp_path / "doc.md"
        doc.write_text("hello\n", encoding="utf-8")
        seen = []

        class FakeKnowledge:
            def __init__(self, config=None, verbose=False):
                seen.append(config["vector_store"]["config"]["collection_name"])

            def add(self, source, **scope):
                return {"results": ["c1"]}

        monkeypatch.setenv("PRAISONAI_COLLECTION", "env_index")
        with patch("praisonaiagents.knowledge.Knowledge", FakeKnowledge):
            res_env = runner.invoke(rag.app, ["index", str(doc)])
            res_cli = runner.invoke(rag.app, ["index", str(doc), "-c", "cli_index"])

        assert res_env.exit_code == 0, res_env.output
        assert res_cli.exit_code == 0, res_cli.output
        assert seen == ["env_index", "cli_index"]

    def test_rag_chat_honors_all_five_env_vars_and_cli_override(self, monkeypatch, tmp_path):
        monkeypatch.chdir(tmp_path)
        seen = []

        class FakeKnowledge:
            def __init__(self, config=None, verbose=False):
                seen.append(("knowledge", config))

        class FakeRAG:
            def __init__(self, knowledge=None, config=None, **kwargs):
                seen.append(("rag", config))

        monkeypatch.setenv("PRAISONAI_COLLECTION", "chat_docs")
        monkeypatch.setenv("PRAISONAI_TOP_K", "7")
        monkeypatch.setenv("PRAISONAI_HYBRID", "true")
        monkeypatch.setenv("PRAISONAI_RERANK", "true")
        monkeypatch.setenv("PRAISONAI_MODEL", "chat-model")

        with patch("praisonaiagents.knowledge.Knowledge", FakeKnowledge), \
                patch("praisonaiagents.rag.RAG", FakeRAG):
            res_env = runner.invoke(rag.app, ["chat"], input="exit\n")
            res_cli = runner.invoke(
                rag.app,
                ["chat", "-c", "cli_chat", "-k", "2", "--no-hybrid", "--no-rerank"],
                input="exit\n",
            )

        assert res_env.exit_code == 0, res_env.output
        assert res_cli.exit_code == 0, res_cli.output
        assert seen[0][1]["vector_store"]["config"]["collection_name"] == "chat_docs"
        assert seen[1][1].top_k == 7
        assert seen[1][1].retrieval_strategy == RetrievalStrategy.HYBRID
        assert seen[1][1].rerank is True
        assert seen[1][1].model == "chat-model"

        assert seen[2][1]["vector_store"]["config"]["collection_name"] == "cli_chat"
        assert seen[3][1].top_k == 2
        assert seen[3][1].retrieval_strategy == RetrievalStrategy.BASIC
        assert seen[3][1].rerank is False
        assert seen[3][1].model == "chat-model"

    def test_rag_eval_honors_all_five_env_vars_and_cli_override(self, monkeypatch, tmp_path):
        monkeypatch.chdir(tmp_path)
        tests_file = tmp_path / "tests.json"
        tests_file.write_text(json.dumps([{"query": "hi", "expected_answer_contains": "ok"}]), encoding="utf-8")
        seen = []

        class FakeKnowledge:
            def __init__(self, config=None, verbose=False):
                seen.append(("knowledge", config))

        class FakeRAG:
            def __init__(self, knowledge=None, config=None, **kwargs):
                seen.append(("rag", config))

            def query(self, question, **scope):
                return RAGResult(answer="ok")

        monkeypatch.setenv("PRAISONAI_COLLECTION", "eval_docs")
        monkeypatch.setenv("PRAISONAI_TOP_K", "9")
        monkeypatch.setenv("PRAISONAI_HYBRID", "true")
        monkeypatch.setenv("PRAISONAI_RERANK", "true")
        monkeypatch.setenv("PRAISONAI_MODEL", "eval-model")

        with patch("praisonaiagents.knowledge.Knowledge", FakeKnowledge), \
                patch("praisonaiagents.rag.RAG", FakeRAG):
            res_env = runner.invoke(rag.app, ["eval", str(tests_file)])
            res_cli = runner.invoke(rag.app, ["eval", str(tests_file), "-c", "cli_eval", "-k", "3"])

        assert res_env.exit_code == 0, res_env.output
        assert res_cli.exit_code == 0, res_cli.output
        assert seen[0][1]["vector_store"]["config"]["collection_name"] == "eval_docs"
        assert seen[1][1].top_k == 9
        assert seen[1][1].retrieval_strategy == RetrievalStrategy.HYBRID
        assert seen[1][1].rerank is True
        assert seen[1][1].model == "eval-model"

        assert seen[2][1]["vector_store"]["config"]["collection_name"] == "cli_eval"
        assert seen[3][1].top_k == 3

    @pytest.mark.parametrize("cli_app,base_args,override_args", [
        (rag.app, ["serve"], ["serve", "-c", "cli_srv", "--no-hybrid", "--no-rerank"]),
        (serve.app, ["rag"], ["rag", "-c", "cli_srv"]),
    ])
    def test_rag_servers_honor_all_five_env_vars_and_cli_override(
        self, cli_app, base_args, override_args, monkeypatch, tmp_path
    ):
        pytest.importorskip("fastapi")
        from fastapi.testclient import TestClient

        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv("PRAISONAI_COLLECTION", "srv_docs")
        monkeypatch.setenv("PRAISONAI_TOP_K", "11")
        monkeypatch.setenv("PRAISONAI_HYBRID", "true")
        monkeypatch.setenv("PRAISONAI_RERANK", "true")
        monkeypatch.setenv("PRAISONAI_MODEL", "srv-model")

        with patch("uvicorn.run") as run, \
                patch("praisonaiagents.rag.RAG") as mock_rag, \
                patch("praisonaiagents.knowledge.Knowledge") as mock_knowledge:
            mock_rag.return_value.query.return_value = RAGResult(answer="ok")
            res_env = runner.invoke(cli_app, base_args)
            assert res_env.exit_code == 0, res_env.output

            k_cfg = mock_knowledge.call_args.kwargs["config"]
            assert k_cfg["vector_store"]["config"]["collection_name"] == "srv_docs"
            r_cfg = mock_rag.call_args.kwargs["config"]
            assert r_cfg.top_k == 11
            assert r_cfg.retrieval_strategy == RetrievalStrategy.HYBRID
            assert r_cfg.rerank is True
            assert r_cfg.model == "srv-model"

            client = TestClient(run.call_args.args[0], base_url="http://127.0.0.1")
            assert client.get("/health").json()["collection"] == "srv_docs"
            assert client.get("/health").json()["hybrid"] is True
            assert client.get("/health").json()["rerank"] is True
            assert client.post("/rag/query", json={"question": "q"}).status_code == 200
            assert mock_rag.call_args.kwargs["config"].top_k == 11

            # Explicit CLI overrides env
            res_cli = runner.invoke(cli_app, override_args)
            assert res_cli.exit_code == 0, res_cli.output
            client_cli = TestClient(run.call_args.args[0], base_url="http://127.0.0.1")
            health = client_cli.get("/health").json()
            assert health["collection"] == "cli_srv"
            if "--no-hybrid" in override_args:
                assert health["hybrid"] is False
                assert health["rerank"] is False
