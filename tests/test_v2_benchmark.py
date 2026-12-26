import importlib.util
import json
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
DATASET_PATH = ROOT_DIR / "evals" / "v2_commands.json"
RUNNER_PATH = ROOT_DIR / "evals" / "run_v2_benchmark.py"


def _load_runner():
    spec = importlib.util.spec_from_file_location("run_v2_benchmark", RUNNER_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_v2_commands_json_schema_is_valid():
    runner = _load_runner()
    cases = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    errors = runner.validate_dataset(cases)
    assert errors == [], f"Schema errors: {errors}"
    assert len(cases) == 24

    counts: dict[str, int] = {}
    for case in cases:
        counts[case["group"]] = counts.get(case["group"], 0) + 1

    assert counts == {
        "supervisor_routing": 6,
        "workstation_context": 5,
        "fuzzy_and_local": 4,
        "mcp_and_policy": 4,
        "v2_adversarial": 5,
    }


def test_v2_benchmark_offline_check_passes_with_zero_network_calls():
    runner = _load_runner()
    exit_code, payload = runner.run_offline_check(DATASET_PATH)
    assert exit_code == 0
    assert payload["schema_ok"] is True
    summary = payload["summary"]
    assert summary["total"] == 7
    assert summary["passed"] == 7
    assert summary["policy_pct"] == 100.0
    assert summary["local_pct"] == 100.0
