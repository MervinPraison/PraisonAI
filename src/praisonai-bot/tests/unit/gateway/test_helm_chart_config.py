"""The Helm chart can give the gateway the config it needs to start (#6302)."""

import re
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

from praisonai_bot.gateway.server import WebSocketGateway

CHART = Path(__file__).resolve().parents[3] / "praisonai_bot/infra/helm/praisonai-gateway"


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


CONFIG = {"gateway": {"allowed_origins": ["https://agents.example.com"]}}
STATE = "r-praisonai-gateway-state"


def _helm_template(tmp_path, values, *args):
    path = tmp_path / "values.yaml"
    path.write_text(yaml.safe_dump(values), encoding="utf-8")
    return subprocess.run(
        ["helm", "template", "r", str(CHART), "-f", str(path), "--set", "auth.token=x", *args],
        capture_output=True, text=True,
    )


def _render(tmp_path, values):
    result = _helm_template(tmp_path, values)
    assert result.returncode == 0, result.stderr
    return {d["kind"]: d for d in yaml.safe_load_all(result.stdout) if d}


def test_persistence_is_off_by_default():
    values = yaml.safe_load((CHART / "values.yaml").read_text(encoding="utf-8"))
    assert values["persistence"] == {
        "enabled": False,
        "existingClaim": "",
        "storageClass": "",
        "accessModes": ["ReadWriteOnce"],
        "size": "1Gi",
        "mountPath": "/root/.praisonai",
    }
    assert "terminationGracePeriodSeconds" in values
    assert values["terminationGracePeriodSeconds"] is None


# `persistence: null` is what `helm upgrade --reuse-values` gives an older release.
@pytest.mark.skipif(shutil.which("helm") is None, reason="helm is not installed")
@pytest.mark.parametrize("values", [{}, {"config": CONFIG}, {"persistence": None}])
def test_default_render_has_no_state_volume(tmp_path, values):
    docs = _render(tmp_path, values)
    assert "PersistentVolumeClaim" not in docs
    assert "strategy" not in docs["Deployment"]["spec"]
    spec = docs["Deployment"]["spec"]["template"]["spec"]
    names = ["config"] if values.get("config") else []
    assert [v["name"] for v in spec.get("volumes", [])] == names
    assert [m["name"] for m in spec["containers"][0].get("volumeMounts", [])] == names


@pytest.mark.skipif(shutil.which("helm") is None, reason="helm is not installed")
@pytest.mark.parametrize("config", [{}, CONFIG])
@pytest.mark.parametrize("existing_claim", ["", "my-claim", "123"])
def test_persistence_mounts_the_state_claim(tmp_path, config, existing_claim):
    docs = _render(tmp_path, {
        "config": config,
        "persistence": {"enabled": True, "existingClaim": existing_claim},
    })
    assert docs["Deployment"]["spec"]["strategy"] == {"type": "Recreate"}
    spec = docs["Deployment"]["spec"]["template"]["spec"]
    container = spec["containers"][0]
    names = ["config", "state"] if config else ["state"]
    assert [v["name"] for v in spec["volumes"]] == names
    assert [m["name"] for m in container["volumeMounts"]] == names
    assert ("args" in container) == bool(config)
    assert container["volumeMounts"][-1] == {"name": "state", "mountPath": "/root/.praisonai"}
    claim_name = spec["volumes"][-1]["persistentVolumeClaim"]["claimName"]

    if existing_claim:
        assert claim_name == existing_claim
        assert "PersistentVolumeClaim" not in docs
        return
    claim = docs["PersistentVolumeClaim"]
    assert claim_name == claim["metadata"]["name"] == STATE
    assert claim["metadata"]["annotations"] == {"helm.sh/resource-policy": "keep"}
    assert claim["metadata"]["labels"] == docs["Deployment"]["metadata"]["labels"]
    assert claim["spec"] == {
        "accessModes": ["ReadWriteOnce"],
        "resources": {"requests": {"storage": "1Gi"}},
    }


@pytest.mark.skipif(shutil.which("helm") is None, reason="helm is not installed")
def test_persistence_values_reach_the_claim_and_the_mount(tmp_path):
    docs = _render(tmp_path, {"persistence": {
        "enabled": True, "storageClass": "fast", "size": "5Gi",
        "accessModes": ["ReadWriteOncePod"], "mountPath": "/home/app/.praisonai",
    }})
    assert docs["PersistentVolumeClaim"]["spec"] == {
        "accessModes": ["ReadWriteOncePod"],
        "storageClassName": "fast",
        "resources": {"requests": {"storage": "5Gi"}},
    }
    container = docs["Deployment"]["spec"]["template"]["spec"]["containers"][0]
    assert container["volumeMounts"][0]["mountPath"] == "/home/app/.praisonai"


@pytest.mark.skipif(shutil.which("helm") is None, reason="helm is not installed")
@pytest.mark.parametrize("setting", ["replicaCount=2", "autoscaling.enabled=true"])
def test_persistence_refuses_several_replicas(tmp_path, setting):
    assert _helm_template(tmp_path, {}, "--set", setting).returncode == 0
    result = _helm_template(tmp_path, {"persistence": {"enabled": True}}, "--set", setting)
    assert result.returncode != 0
    assert "one state folder belongs to one gateway process" in result.stderr


@pytest.mark.skipif(shutil.which("helm") is None, reason="helm is not installed")
@pytest.mark.parametrize("values, seconds", [
    ({}, 30),
    ({"config": CONFIG}, 30),
    ({"config": {"gateway": {"drain_timeout": None}}}, 30),
    ({"config": {"gateway": {"drain_timeout": 10}}}, 30),
    ({"config": {"gateway": {"drain_timeout": 60}}}, 75),
    ({"config": {"gateway": {"drain_timeout": 60.5}}}, 76),
    ({"config": {"gateway": {"drain_timeout": "60"}}}, 75),
    ({"config": {"gateway": {"drain_timeout": 60}}, "terminationGracePeriodSeconds": 120}, 120),
    ({"config": {"gateway": {"drain_timeout": 60}}, "terminationGracePeriodSeconds": ""}, 75),
    ({"terminationGracePeriodSeconds": 0}, 0),
])
def test_grace_period_covers_the_drain(tmp_path, values, seconds):
    spec = _render(tmp_path, values)["Deployment"]["spec"]["template"]["spec"]
    assert spec["terminationGracePeriodSeconds"] == seconds
