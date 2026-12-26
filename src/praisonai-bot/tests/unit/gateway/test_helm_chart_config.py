"""The Helm chart can give the gateway the config it needs to start (#6302)."""

import re
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

from praisonai_bot.gateway.server import WebSocketGateway

CHART = Path(__file__).resolve().parents[3] / "infra/helm/praisonai-gateway"


def _readme_values():
    readme = (CHART / "README.md").read_text(encoding="utf-8")
    return re.search(r"values\.yaml <<'EOF'\n(.*?)\nEOF", readme, re.S).group(1)


def test_readme_example_is_a_valid_gateway_config(monkeypatch):
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "t")
    config = yaml.safe_load(_readme_values())["config"]
    loaded = WebSocketGateway.load_gateway_config(config)
    assert loaded["channels"]["telegram"]["token"] == "t"


def test_readme_creates_every_secret_it_refers_to():
    readme = (CHART / "README.md").read_text(encoding="utf-8")
    created = set(re.findall(
        r"create secret generic (\S+) \\\n\s+--from-literal=(\w+)=", readme
    ))
    refs = [e["valueFrom"]["secretKeyRef"] for e in yaml.safe_load(_readme_values())["env"]]
    assert {(r["name"], r["key"]) for r in refs} <= created
    assert ("praisonai-gateway-auth", "GATEWAY_AUTH_TOKEN") in created


@pytest.mark.skipif(shutil.which("helm") is None, reason="helm is not installed")
def test_config_is_mounted_and_passed_to_the_gateway(tmp_path):
    values = tmp_path / "values.yaml"
    values.write_text(_readme_values(), encoding="utf-8")
    rendered = subprocess.run(
        ["helm", "template", "r", str(CHART), "-f", str(values), "--set", "auth.token=x"],
        check=True, capture_output=True, text=True,
    ).stdout
    docs = {d["kind"]: d for d in yaml.safe_load_all(rendered) if d}

    config = yaml.safe_load(docs["ConfigMap"]["data"]["gateway.yaml"])
    assert config == yaml.safe_load(_readme_values())["config"]
    spec = docs["Deployment"]["spec"]["template"]["spec"]
    container = spec["containers"][0]
    assert container["args"] == ["--config", "/etc/praisonai/gateway.yaml"]
    assert container["volumeMounts"][0]["mountPath"] == "/etc/praisonai"
    assert spec["volumes"][0]["configMap"]["name"] == docs["ConfigMap"]["metadata"]["name"]


@pytest.mark.skipif(shutil.which("helm") is None, reason="helm is not installed")
@pytest.mark.parametrize("gateway, scheme", [({}, None), ({"ssl_cert": "/c", "ssl_key": "/k"}, "HTTPS")])
def test_probes_use_the_scheme_of_the_gateway(tmp_path, gateway, scheme):
    values = tmp_path / "values.yaml"
    values.write_text(yaml.safe_dump({"config": {"gateway": gateway}}), encoding="utf-8")
    rendered = subprocess.run(
        ["helm", "template", "r", str(CHART), "-f", str(values), "--set", "auth.token=x"],
        check=True, capture_output=True, text=True,
    ).stdout
    docs = {d["kind"]: d for d in yaml.safe_load_all(rendered) if d}
    container = docs["Deployment"]["spec"]["template"]["spec"]["containers"][0]
    for probe in ("livenessProbe", "readinessProbe"):
        assert container[probe]["httpGet"].get("scheme") == scheme
