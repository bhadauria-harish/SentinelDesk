import argparse
import json
from pathlib import Path

from sentineldesk import config
from sentineldesk.replay.cassette import load_cassettes
from sentineldesk.replay.latency import format_latency_report, profile_latency_log
from sentineldesk.replay.runner import replay_suite


def _cmd_list(target_dir: Path) -> int:
    if not target_dir.exists():
        print(f"No cassettes directory found at {target_dir}")
        return 0
    files = sorted(target_dir.glob("*.jsonl"))
    if not files:
        print(f"No cassette files found in {target_dir}")
        return 0
    for file_path in files:
        turns = load_cassettes(file_path)
        print(f"  {file_path.name:<40} {len(turns)} turn(s)")
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    target = Path(args.path)
    try:
        cassettes = load_cassettes(target)
    except (FileNotFoundError, ValueError, TypeError) as exc:
        print(f"Error: {exc}")
        return 1
    if not cassettes:
        print(f"No cassette turns found at {target}")
        return 0

    report = replay_suite(cassettes, mode=args.mode)
    for turn in report.turns:
        status = "PASS" if turn.passed else "FAIL"
        print(
            f"[{status}] {turn.session_id}#{turn.turn_index} ({turn.cassette_id}) "
            f"tools={turn.replayed_tools}"
        )
        for reg in turn.security_regressions:
            print(f"  [SECURITY] {reg}")
        for drift in turn.behavioral_drifts:
            print(f"  [DRIFT]    {drift}")

    print(
        f"\nReplay Summary (mode={report.mode}): "
        f"{report.passed_turns}/{report.total_turns} passed | "
        f"security_regressions={report.security_regression_count} | "
        f"behavioral_drifts={report.behavioral_drift_count} | "
        f"divergences={report.divergence_count}"
    )

    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")
        print(f"Saved report -> {out_path}")

    if report.has_security_regressions:
        return 1
    if report.has_behavioral_drifts and not args.allow_drift:
        return 1
    return 0


def _cmd_latency(args: argparse.Namespace) -> int:
    summary = profile_latency_log(
        Path(args.log),
        last=args.last,
        model=args.model,
        exclude_errors=args.exclude_errors,
    )
    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        print(format_latency_report(summary))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m sentineldesk.replay",
        description="Deterministic replay, diffing, and latency profiling for SentinelDesk.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    run_p = sub.add_parser("run", help="Replay cassette file or directory with stubbed tools.")
    run_p.add_argument("path", help="Path to a .jsonl cassette file or directory.")
    run_p.add_argument(
        "--mode",
        choices=("offline", "live-router"),
        default="offline",
        help="Use recorded LLM turns (offline) or live router LLM (live-router).",
    )
    run_p.add_argument("--json-out", type=str, default=None, help="Optional JSON report path.")
    run_p.add_argument(
        "--allow-drift",
        action="store_true",
        help="Allow behavioral drift (security regressions still exit 1).",
    )

    list_p = sub.add_parser("list", help="List available cassette files and turn counts.")
    list_p.add_argument(
        "dir",
        nargs="?",
        default=str(config.CASSETTES_DIR),
        help="Cassettes directory (defaults to data/cassettes).",
    )

    lat_p = sub.add_parser("latency", help="Profile voice-turn latency from turn_latency.jsonl.")
    lat_p.add_argument(
        "--log",
        type=str,
        default=str(config.LATENCY_LOG),
        help="Path to turn_latency.jsonl (defaults to logs/turn_latency.jsonl).",
    )
    lat_p.add_argument("--last", type=int, default=None, help="Analyze only the last N valid turns.")
    lat_p.add_argument("--model", type=str, default=None, help="Filter by router_model name.")
    lat_p.add_argument(
        "--exclude-errors",
        action="store_true",
        help="Exclude turns where error is set.",
    )
    lat_p.add_argument("--json", action="store_true", help="Emit machine-readable JSON output.")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "list":
        return _cmd_list(Path(args.dir))
    if args.command == "run":
        return _cmd_run(args)
    if args.command == "latency":
        return _cmd_latency(args)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
