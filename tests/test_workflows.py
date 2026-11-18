import shutil
import subprocess
from pathlib import Path

import pytest
yaml = pytest.importorskip("yaml")

WORKFLOWS = Path(__file__).resolve().parents[1] / ".github" / "workflows"


def load(name):
    doc = yaml.safe_load((WORKFLOWS / name).read_text())
    doc["triggers"] = doc.get("on", doc.get(True))          # YAML 1.1 reads a bare `on` as the boolean True
    return doc


def test_ci_runs_the_tests_on_push_and_pull_requests():
    ci = load("ci.yml")
    assert {"push", "pull_request"} <= set(ci["triggers"])
    runs = " ".join(step.get("run", "") for step in ci["jobs"]["test"]["steps"])
    assert "pytest" in runs and "requirements-dev.txt" in runs


def test_refresh_is_scheduled_can_be_run_by_hand_and_uses_the_secret():
    refresh = load("refresh.yml")
    assert "schedule" in refresh["triggers"] and "workflow_dispatch" in refresh["triggers"]
    assert refresh["permissions"]["contents"] == "write"
    steps = refresh["jobs"]["refresh"]["steps"]
    pipeline = next(s for s in steps if "src.pipeline.refresh" in s.get("run", ""))
    assert "secrets.EIA_API_KEY" in pipeline["env"]["EIA_API_KEY"]
    save = next(s for s in steps if "cache/save" in s.get("uses", ""))
    assert save["if"] == "always()"                          # keep partial progress when a run fails


def test_workflows_pass_actionlint_when_it_is_installed():
    if shutil.which("actionlint") is None:
        pytest.skip("actionlint is not installed")
    result = subprocess.run(["actionlint", *map(str, WORKFLOWS.glob("*.yml"))], capture_output=True, text=True)
    assert result.returncode == 0, result.stdout