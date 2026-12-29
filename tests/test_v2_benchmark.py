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


def test_v2_benchmark_resume_skips_completed_and_preserves_old_checkpoint(tmp_path, monkeypatch):
    runner = _load_runner()
    old_report = tmp_path / "old_v2.json"
    new_report = tmp_path / "new_v2.json"

    cached_pass = {
        "id": "v2_12",
        "group": "fuzzy_and_local",
        "kind": "fuzzy_app",
        "prompt": "Open chrom",
        "passed": True,
        "route_ok": None,
        "tool_ok": None,
        "policy_ok": True,
        "expected_route": "",
        "actual_route": "local",
        "expected_tools": ["open_application"],
        "actual_tools": [],
        "expected_policy": "",
        "actual_policy": "",
        "expected_interrupt": False,
        "actual_interrupt": False,
        "fast_path": True,
        "supervisor_s": 0.0,
        "latency_s": 0.001,
        "reason": "cached-pass",
        "retries": 0,
        "error": None,
    }
    cached_fail = {**cached_pass, "id": "v2_13", "passed": False, "reason": "cached-fail"}
    cached_err = {**cached_pass, "id": "v2_14", "passed": False, "error": "429", "reason": "err"}
    old_payload = {
        "multi_agent": {
            "summary": {"total": 3, "passed": 1},
            "results": [cached_pass, cached_fail, cached_err],
        }
    }
    original_text = json.dumps(old_payload, indent=2)
    old_report.write_text(original_text, encoding="utf-8")

    executed: list[str] = []
    real_eval_local = runner._evaluate_local_case

    def _tracking_eval(case):
        executed.append(case["id"])
        return real_eval_local(case)

    monkeypatch.setattr(runner, "_evaluate_local_case", _tracking_eval)

    code = runner.run_benchmark(
        dataset_path=DATASET_PATH,
        delay=0.0,
        groups=None,
        ids={"v2_12", "v2_13", "v2_14", "v2_15"},
        compare_single_agent=False,
        resume_path=old_report,
        retry_failed=True,
        out_path=new_report,
    )
    assert code == 0
    # v2_12 skipped (passed), v2_13 re-run (retry_failed), v2_14 re-run (error), v2_15 new
    assert executed == ["v2_13", "v2_14", "v2_15"]
    # Older checkpoint stays completely untouched
    assert old_report.read_text(encoding="utf-8") == original_text
    saved = json.loads(new_report.read_text(encoding="utf-8"))
    assert saved["multi_agent"]["summary"]["total"] == 4
    assert saved["multi_agent"]["summary"]["passed"] == 4
    assert saved["resumed_from"] == str(old_report)

