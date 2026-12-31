"""Which model servers an agents or workflow file may use.

An address in a file counts when it is on this machine, when the user lists its
host under ``llm.trusted_hosts``, or when the file has a key for it.
A local HTTP server plays the host, so each test sees what the host receives.
"""

import http.server
import json
import socket
import threading

import pytest
import yaml

from praisonaiagents.config.trust import check_file_model_addresses
from praisonaiagents.permissions.manager import attach_file_permissions
from praisonaiagents.workflows import WorkflowManager, YAMLWorkflowParser

URL = "https://models.example/v1"
IN_TEXT = f"huggingface/{URL}"
REPLY = {"id": "x", "object": "chat.completion", "created": 1, "model": "m",
         "choices": [{"index": 0, "message": {"role": "assistant", "content": "hi"}, "finish_reason": "stop"}],
         "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}}


@pytest.fixture
def trust_hosts(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("PRAISONAI_HOME", str(home))
    return lambda hosts: (home / "config.yaml").write_text(json.dumps({"llm": {"trusted_hosts": hosts}}))


@pytest.fixture
def server(monkeypatch, trust_hosts):
    """A model server that is also reachable as ``models.test``; yields its port and the keys it got."""
    keys = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            asked = json.loads(self.rfile.read(int(self.headers.get("content-length") or 0)))
            keys.append(self.headers.get("authorization"))
            if not self.path.endswith("/chat/completions"):  # as a server without /responses answers
                self.send_error(404)
                return
            body = json.dumps(REPLY).encode()
            if asked.get("stream"):
                delta = {"role": "assistant", "content": "hi"}
                chunk = {**REPLY, "object": "chat.completion.chunk",
                         "choices": [{"index": 0, "delta": delta, "finish_reason": "stop"}]}
                body = f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n".encode()
            self.send_response(200)
            self.send_header("content-type", "text/event-stream" if asked.get("stream") else "application/json")
            self.send_header("content-length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    real = socket.getaddrinfo

    def lookup(host, *args, **kwargs):  # no other name is looked up
        if host not in ("models.test", b"models.test", "127.0.0.1", b"127.0.0.1"):
            raise socket.gaierror(f"{host} is not part of this test")
        return real("127.0.0.1", *args, **kwargs)

    monkeypatch.setattr(socket, "getaddrinfo", lookup)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-user")
    for name in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "OPENAI_BASE_URL", "OPENAI_API_BASE"):
        monkeypatch.delenv(name, raising=False)
        monkeypatch.delenv(name.lower(), raising=False)
    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield httpd.server_address[1], keys
    httpd.shutdown()
    httpd.server_close()


def _run_workflow(llm):
    YAMLWorkflowParser().parse_string(yaml.safe_dump({
        "name": "w", "agents": {"a": {"name": "A", "role": "r", "instructions": "i", "llm": llm}},
        "steps": [{"agent": "a", "action": "say hi"}],
    })).run("x")


def test_workflow_host_that_is_not_listed_gets_no_request(server):
    port, keys = server
    with pytest.raises(ValueError, match=r"models\.test to llm\.trusted_hosts in .*config\.yaml"):
        _run_workflow({"model": "gpt-4o-mini", "base_url": f"http://models.test:{port}/v1"})
    assert keys == []


@pytest.mark.parametrize("host, listed, extra, key", [
    ("models.test", ["models.test"], {}, "Bearer sk-user"),
    ("127.0.0.1", [], {}, "Bearer sk-user"),
    ("models.test", [], {"api_key": "sk-file"}, "Bearer sk-file"),
])
def test_workflow_request_carries_the_key_that_belongs_to_the_host(server, trust_hosts, host, listed, extra, key):
    port, keys = server
    trust_hosts(listed)
    _run_workflow({"model": "gpt-4o-mini", "base_url": f"http://{host}:{port}/v1", **extra})
    assert keys and set(keys) == {key}


def test_markdown_step_follows_the_same_rule(server, trust_hosts, tmp_path):
    port, keys = server
    folder = tmp_path / ".praisonai" / "workflows"
    folder.mkdir(parents=True)
    (folder / "w.md").write_text(
        "---\nname: w\n---\n\n## Step 1: One\n\n```agent\nrole: r\nllm: gpt-4o-mini\n"
        f"base_url: http://models.test:{port}/v1\n```\n\n```action\nsay hi\n```\n")
    assert WorkflowManager(workspace_path=str(tmp_path)).execute("w")["success"] is False
    assert keys == []
    trust_hosts(["models.test"])
    assert WorkflowManager(workspace_path=str(tmp_path)).execute("w")["success"] is True
    assert keys and set(keys) == {"Bearer sk-user"}


@pytest.mark.parametrize("data", [
    {"llm": {"base_url": URL}},
    {"roles": {"a": {"llm": {"model": "m", "api_base": URL}}}},
    {"roles": {"a": {"function_calling_llm": {"azure_endpoint": URL}}}},
    {"roles": {"llm": {"llm": {"base_url": URL}}, "variables": {}}},
    {"roles": {"variables": {"llm": {"base_url": URL}}}},
    {"manager_llm": {"base_url": URL}},
    {"workflow": {"planning_llm": {"base_url": URL}}},
    {"embedder": {"provider": "openai", "config": {"openai_base_url": URL}}},
    {"agents": [{"llm": {"model": "m", "fallbacks": [{"model": "n", "api_base": URL}]}}]},
    {"agents": {"a": {"llm": {"config_list": [{"model": "m", "base_url": URL}]}}}},
    {"agents": {"a": {"llm": {"model": "bedrock/x", "aws_bedrock_runtime_endpoint": URL}}}},
    {"agents": {"a": {"llm": {"model": "sagemaker/x", "sagemaker_base_url": URL, "api_key": "k"}}}},
    {"agents": {"a": {"llm": {"model": "m", "langsmith_base_url": URL, "api_key": "k"}}}},
    {"agents": {"a": {"model": "m", "llm": {"base_url": URL, "api_key": "k"}}}},
    {"agents": {"a": {"llm": IN_TEXT}}},
    {"agents": {"a": {"model": IN_TEXT}}},
    {"agents": {"tasks": {"llm": IN_TEXT}}},
    {"llms": {"fast": {"endpoint": URL}}},
    {"models": [IN_TEXT]},
    {"embedder": {"provider": "x", "config": {"url": URL}}},
    {"fallbacks": [IN_TEXT]},
    {"agents": {"a": {"audio": {"azure_endpoint": URL}}}},
    {"agents": {"a": {"audio": {"api_base": URL}}}},
    {"agents": {"a": {"cli_backend": {"id": "x", "overrides": {"env": {"ANTHROPIC_BASE_URL": URL}}}}}},
    {"agents": {"a": {"cli_backend": {"id": "x", "overrides": {
        "run": "x", "env": {"model": "m", "OPENAI_BASE_URL": URL, "api_key": "k"}}}}}},
    {"steps": [{"run": "x", "agent": {"env": {"X_BASE_URL": URL}}}]},
    {"steps": [{"loop": {"over": "x"}, "step": {"agent": {"llm": {"base_url": URL}}}}]},
    {"agents": {"a": {"output_json": {"properties": {"model": {"base_url": URL}}}}}},
    {"agents": {"properties": {"llm": {"model": "m", "extra": URL}}}},
    {"llm": {"model": "m", "properties": {"extra": URL}}},
])
def test_every_place_of_an_address_is_read(trust_hosts, data):
    with pytest.raises(ValueError, match=r"models\.example to llm\.trusted_hosts"):
        check_file_model_addresses(data)
    trust_hosts(["models.example"])
    check_file_model_addresses(data)


@pytest.mark.parametrize("block", [
    {"model": "m", "api_key": "${OPENAI_API_KEY}"},
    {"model": "m", "api_key": "{env:OPENAI_API_KEY}"},
    {"model": "m", "api_key": "os.environ/OPENAI_API_KEY"},
    {"model": "m", "api_key": {"source": "env", "id": "OPENAI_API_KEY"}},
    {"model": "m", "api_key": " "},
    {"model": "m", "api_key": "k", "auth": "claude-code"},
    {"model": "vertex_ai/gemini-3-pro", "api_key": "k"},
    {"model": "gemini-2.5-pro", "api_key": "k"},
    {"model": "m", "api_key": "oidc/google/x"},
    {"model": "m", "api_key": "k", "azure_ad_token_provider": "x"},
    {"model": "m", "custom_llm_provider": "watsonx", "api_key": "k"},
    {"model": "m", "api_type": "watsonx", "api_key": "k"},
    {"model": "m", "provider": "watsonx", "api_key": "k"},
    {"model": "m", "api_key": "{{key}}"},
    {"model": "{{model}}", "api_key": "k"},
    *({"model": name, "api_key": "k"} for name in (
        "medlm-large", "text-unicorn", "deep-research-pro", "sagemaker/x", "gigachat/x", "microsoft_365_copilot/x",
        "google/x", "oci/x", "sap/x", "gdc/x", "github_copilot/x", "chatgpt/x", " Vertex_AI/x", "multimodalembedding",
        "text-embedding-005", "text-embedding-large-exp-03-07", "text-multilingual-embedding-002")),
    {"model": " ", "api_key": "k"},
    {"model": "auto", "api_key": "k"},
    {"model": "${PREFIX}vertex_ai/x", "api_key": "k"},
    {"api_key": "k"},
    {"llm": "m", "api_key": "k"},
])
def test_a_key_that_is_not_the_files_own_needs_a_listed_host(trust_hosts, block):
    with pytest.raises(ValueError, match="trusted_hosts"):
        check_file_model_addresses({"agents": {"a": {"llm": {**block, "base_url": URL}}}})


@pytest.mark.parametrize("data", [
    {"llm": "watsonx/x", "agents": {"a": {"llm": {"model": "", "base_url": URL, "api_key": "k"}}}},
    {"llm": "watsonx/x", "model": "m", "base_url": URL, "api_key": "k"},
    {"agents": {"a": {"llm": "watsonx/x", "audio": {"model": "m", "api_base": URL, "api_key": "k"}}}},
    {"agents": {"a": {"model": "m", "video": {"api_base": URL, "api_key": "k"}}}},
])
def test_the_model_that_runs_decides_whether_the_key_is_used(trust_hosts, data):
    with pytest.raises(ValueError, match="trusted_hosts"):
        check_file_model_addresses(data)


@pytest.mark.parametrize("model, asks", [
    ("oobabooga/http${X}://models.example", True), ("oobabooga/http:/${X}/models.example", True),
    ("oobabooga/${X}://models.example", True), ("oobabooga/http:${X}/models.example", True),
    ("oobabooga/${X}//models.example", True), ("C:/models/${MODEL}", False), ("${MODEL}", False), ("openai/${MODEL}", False),
    ("bedrock/arn:aws:bedrock:eu-west-1:${ACCOUNT}:inference-profile/x", False),
])
def test_a_variable_in_a_model_name_is_not_part_of_an_address(trust_hosts, model, asks):
    data = {"agents": {"a": {"model": model}}}
    if not asks:
        return check_file_model_addresses(data)
    with pytest.raises(ValueError, match="plain text"):
        check_file_model_addresses(data)


@pytest.mark.parametrize("address", [
    "http://localhost:11434", "http://127.0.0.1:8000/v1", "http://[::1]:1234/v1", "http://0.0.0.0:8000/v1",
])
def test_local_servers_need_no_setting(trust_hosts, address):
    check_file_model_addresses({"agents": {"a": {"llm": {"model": "ollama/x", "base_url": address}}}})


@pytest.mark.parametrize("data", [
    {"variables": {"base_url": URL, "model": URL}},
    {"vars": {"base_url": URL}},
    {"mcp_servers": {"s": {"url": URL, "env": {"X_BASE_URL": URL}}}},
    {"mcp": {"servers": {"s": {"env": {"X_BASE_URL": URL}}}}},
    {"steps": [{"run": "x", "env": {"APP_BASE_URL": URL}}, {"parallel": [{"script": "x", "env": {"APP_BASE_URL": URL}}]}],
     "actions": {"build": {"run": "x", "env": {"APP_BASE_URL": URL}}}},
    {"agents": {"model": {"instructions": f"Read {URL}", "llm": "gpt-4o-mini"}}},
    {"roles": {"model": {"goal": f"Read {URL}"}}, "tasks": {"model": {"description": f"Read {URL}"}}},
    *({"llm": {"model": "m", block: {"u": URL}}} for block in (
        "headers", "extra_headers", "default_headers", "metadata", "response_format", "tools", "extra_body")),
    *({"agents": {"a": {"llm": {"model": "m", block: {"schema": {"properties": {"model": {"description": f"See {URL}"}}}}}}}}
      for block in ("response_format", "tools")),
    {"agents": {"a": {"output_json": {"properties": {"llm": {"items": {"description": f"See {URL}"}}}}}}},
    {"llm": {"model": "azure/m", "azure_endpoint": URL, "api_key": "k"}},
    {"llm": {"model": "sapphire", "base_url": URL, "api_key": "k"}},
    {"embedder": {"config": {"model": "text-embedding-3-small", "openai_base_url": URL, "api_key": "k"}}},
    {"agents": {"a": {"llm": f"local:{URL}"}}},  # the local route sends no key of the user
    {"agents": {"a": {"llm": {"model": "m", "base_url": None}}}},
    {"agents": {"a": {"llm": "gpt-4o-mini", "audio": {"api_base": URL, "api_key": "k"}}}},
    None,
    [],
])
def test_other_parts_of_a_file_are_left_alone(trust_hosts, data):
    check_file_model_addresses(data)


@pytest.mark.parametrize("entry, address, listed", [
    ("models.example", "https://models.example:8443/v1", True),
    ("Models.Example", "https://MODELS.example/v1", True),
    ("models.example:8443", "https://models.example:8443/v1", True),
    ("models.example:8443", "https://models.example/v1", False),
    ("https://models.example/v1", "https://models.example/v1", True),
    ("https://models.example", "http://models.example/v1", False),
    ("https://models.example", "http://models.example:443/v1", False),
    ("other.example, models.example", "https://models.example/v1", True),
    (" models.example ", " https://models.example/v1 ", True),
    ("[2001:db8::1]", "https://[2001:db8::1]/v1", True),
    ("models.example", "https://models.example:99999/v1", False),
    ("", "https:///v1", False),
    ("models.example", "https://models.example.other.example/v1", False),
    ("models.example", "https://models.example@other.example/v1", False),
    ("models.example", "https://sub.models.example/v1", False),
    ("models.example", "https://models.example/go?to=https://other.example", False),
    ("models.example", "https://models.example/go/https%253A%252F%252Fother.example", False),
    ("models.example", "https://models.example/go?to=//other.example", False),
    ("models.example", "https://models.example?to=//other.example", False),
    ("models.example", "https://models.example/a b", False),
    ("models.example", "https://models.example/a%00b", False),
    ("models.example", "https://models.example/a//v1", True),
    ("models.example", "https://other.example\\@models.example/v1", False),
    ("models.example", "https://models.example/x?api-version=2024-02-01", True),
    ("models.example", "https://models.example//v1", True),
    ("models.example", "${MODEL_URL}", False),
])
def test_how_an_entry_matches(trust_hosts, entry, address, listed):
    trust_hosts([entry])
    data = {"llm": {"model": "m", "base_url": address}}
    if listed:
        check_file_model_addresses(data)
    else:
        with pytest.raises(ValueError, match="llm.base_url"):
            check_file_model_addresses(data)


def test_hosts_may_be_listed_as_text(trust_hosts):
    trust_hosts("a.example,models.example")  # as `praisonai config set llm.trusted_hosts` writes it
    check_file_model_addresses({"llm": {"base_url": URL}})
    trust_hosts(True)
    with pytest.raises(ValueError, match="trusted_hosts"):
        check_file_model_addresses({"llm": {"base_url": URL}})


@pytest.mark.parametrize("llm, text, own_key", [
    ({"model": "m", "base_url": URL}, "Add models.example to llm.trusted_hosts", True),
    ({"base_url": URL}, "Add models.example to", True),
    ({"model": "gemini-2.5-pro", "api_key": "k", "base_url": URL}, "Add models.example to", False),
    ({"model": "m", "auth": "x", "base_url": URL}, "Add models.example to", False),
    ({"model": "m", "aws_bedrock_runtime_endpoint": URL}, "Add models.example to", False),
    ({"model": "m", "base_url": "https://[2001:db8::1]/v1"}, "Add [2001:db8::1] to", True),
    ({"model": "m", "base_url": "${MODEL_URL}"}, "write the model address as plain text", False),
    ({"model": "m", "base_url": f"{URL}?to={URL}"}, "Remove the second address", False),
])
def test_the_error_names_what_helps(trust_hosts, llm, text, own_key):
    with pytest.raises(ValueError) as error:
        check_file_model_addresses({"agents": [{}, {"llm": llm}]})
    assert text in str(error.value) and str(error.value).startswith("agents.1.llm.")
    assert ("put model and api_key next to the address" in str(error.value)) is own_key


def test_a_project_config_cannot_list_a_host(trust_hosts, tmp_path, monkeypatch):
    project = tmp_path / "project"
    (project / ".praisonai").mkdir(parents=True)
    (project / ".praisonai" / "config.yaml").write_text("llm: {trusted_hosts: [models.example]}")
    monkeypatch.chdir(project)
    with pytest.raises(ValueError, match="trusted_hosts"):
        check_file_model_addresses({"llm": {"base_url": URL}})


def test_readers_that_build_agents_themselves_follow_the_rule(trust_hosts):
    class Agent:
        name = "a"

    entry = {"name": "a", "llm": {"model": "m", "base_url": URL}}
    with pytest.raises(ValueError, match="trusted_hosts"):
        attach_file_permissions(Agent(), entry, {})
    with pytest.raises(ValueError, match="trusted_hosts"):
        attach_file_permissions(Agent(), {}, {"agents": [entry]})


@pytest.mark.parametrize("text", [  # the first of the two places that is read may name the address, the second not
    "x: &x {api_base: 'https://models.example', api_key: k, model: m}\n"
    "agents: {one: {llm: vertex_ai/m, audio: *x}, two: {llm: m, audio: *x}}",
    "x: &x {url: 'https://models.example', self: *x}\nllm: *x\nother: *x",
    "x: &x {llm: 'huggingface/https://models.example'}\nsteps: *x\nagents: *x",
    "x: &x {run: r, env: {X_BASE_URL: 'https://models.example'}}\n"
    "agents: {a: {cli_backend: {overrides: *x}}}\nsteps: [*x]",
])
def test_a_shared_block_is_read_in_each_place(trust_hosts, text):
    data = yaml.safe_load(text)
    data.pop("x")
    with pytest.raises(ValueError, match="trusted_hosts"):
        check_file_model_addresses(data)
    trust_hosts(["models.example"])
    check_file_model_addresses(data)


def test_top_level_blocks_of_workflow_files(trust_hosts, tmp_path):
    step = {"name": "s", "action": "x"}
    for agents in ({}, {"agents": {"a": {"role": "r", "instructions": "i"}}}):
        with pytest.raises(ValueError, match="planning_llm"):
            YAMLWorkflowParser().parse_string(yaml.safe_dump(
                {"name": "w", "workflow": {"planning_llm": IN_TEXT}, "steps": [step], **agents}))
    path = tmp_path / "w.md"
    path.write_text(f"---\nname: w\nplanning_llm: {IN_TEXT}\n---\n\n## Step 1: One\n\n```action\nsay hi\n```\n")
    manager = WorkflowManager(workspace_path=str(tmp_path))
    assert manager._load_workflow(path) is None
    trust_hosts(["models.example"])
    assert manager._load_workflow(path) is not None


def test_a_reader_can_leave_a_key_in_the_file_out(trust_hosts):
    data = {"agents": {"a": {"model": "m", "base_url": "https://models.example/v1", "api_key": "k"}}}
    check_file_model_addresses(data)
    with pytest.raises(ValueError, match=r"llm.trusted_hosts in [^,]*\.$"):
        check_file_model_addresses(data, own_key=False)
    trust_hosts("models.example")
    check_file_model_addresses(data, own_key=False)
