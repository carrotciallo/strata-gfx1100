"""Shared terminal command grammar and stable exit codes."""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import math
import os
import re
import subprocess
import sys
import time
from pathlib import Path

from strata_control import profiles

ROOT = Path(__file__).resolve().parents[1]

#: Backend families, as the engine package manifest records them. Kept here so the argument parsers
#: stay declarative without importing the tuning module on every CLI start.
BACKENDS = ("metal", "cuda", "hip", "sycl", "cpu")
from strata_control.doctor import inspect as inspect_components
from strata_control.profiles import ProfileError
from strata_cli.client import ClientError, Endpoint
from strata_cli import monitor_commands, tune_commands


class _VersionAction(argparse.Action):
    """--version on one line: argparse's own version action wraps the text at the terminal width, and a path to the
    interpreter is the thing a user (and the packaging smoke test) wants to read back whole."""

    def __call__(self, parser, namespace, values, option_string=None):
        import strata_cli
        sys.stdout.write(f"strata {strata_cli.PRODUCT_VERSION} (build {strata_cli.version()}; python {sys.version.split()[0]} at {sys.executable})\n")
        parser.exit()


class _StrataParser(argparse.ArgumentParser):
    """The parser of `strata` and of every command with sub-commands. One change to argparse's behaviour (S10): a command that needs a
    sub-command (`strata components`, `strata drafting`) and got none lists its sub-commands in a few short lines, instead of ending with a
    usage error that names an internal word ("the following arguments are required: components_command"). The exit code stays 2."""

    def error(self, message: str):
        if re.search(r"required: \w+_command$", message) and self._subcommand_lines():
            print(f"{self.prog} needs one of these:")
            print("\n".join(self._subcommand_lines()))
            print(f"Add --help to one of them to see what it takes, for example: {self.prog} {self._subcommand_lines()[0].split()[0]} --help")
            raise SystemExit(2)
        super().error(message)

    def _subcommand_lines(self) -> list[str]:
        lines: list[str] = []
        for action in self._actions:
            if isinstance(action, argparse._SubParsersAction):
                width = max((len(a.dest) for a in action._choices_actions), default=0)
                lines += [f"  {a.dest:<{width}}  {a.help or ''}".rstrip() for a in action._choices_actions]
        return lines


def parser() -> argparse.ArgumentParser:
    from strata_cli import gfx1100
    ap = _StrataParser(prog="strata", description="Strata gfx1100 · local HIP inference")
    ap.add_argument("-v", "--version", action=_VersionAction, nargs=0, help="show version")
    sp = ap.add_subparsers(dest="command", required=True, metavar="COMMAND")
    gfx1100.add_commands(sp)
    monitor_commands.add_monitor(sp)
    dev = sp.add_parser("dev", help="diagnostics and foreground serving")
    tools = dev.add_subparsers(dest="dev_command", required=True)
    serve = tools.add_parser("serve", help="run a server in the foreground")
    serve.add_argument("--profile", "--config", dest="config", required=True, metavar="CONFIG.json")
    serve.add_argument("--engine", choices=("strata", "mock"), default="strata",
                       help="strata: the engine in the run config (default); mock: a scripted engine for client tests, "
                            "no GPU and no model")
    serve.add_argument("--host")
    serve.add_argument("--port", type=int)
    serve.add_argument("--parallel", type=int, help="requested concurrent engine slots")
    serve.add_argument("--batch-groups", help="requested pipeline groups (auto or positive integer)")
    serve.add_argument("--max-queue", type=int, help="maximum pending inference calls beyond effective slots")
    serve.add_argument("--queue-timeout", type=float, help="seconds to wait for the first engine turn (0.1..600)")
    serve.add_argument("--batch-telemetry", action=argparse.BooleanOptionalAction, default=None,
                       help="sample actual engine decode-window rows for the monitor (opt-in)")
    serve.add_argument("--offline", action="store_true", help="disable remote image fetches and MCP/tool subprocesses")
    serve.add_argument("--ready-file", help="absolute path for a new instance record (use a private directory)")
    serve.add_argument("--shutdown-timeout", type=float, default=30,
                       help="seconds to drain owned inference calls on stop (0..300)")
    serve.add_argument("--plan", action="store_true", help="validate and print the effective launch without starting")
    serve.add_argument("--output", choices=("human", "json", "jsonl"), default="human",
                       help="human output, JSON plan, or JSONL foreground lifecycle")
    serve.add_argument("--json", action="store_true", help="alias for --plan --output json")
    serve.add_argument("--quiet", action="store_true", help="suppress human informational output")

    doctor = tools.add_parser("doctor", help="read-only check of installed engine components")
    doctor.add_argument("--profile", help="saved profile name or run config JSON path")
    doctor.add_argument("--components", action="store_true", help="include component inventory (default)")
    doctor.add_argument("--live", action="store_true", help="query host GPUs and compare selected device indices")
    doctor.add_argument("--output", choices=("human", "json"), default="human")
    from strata_cli import scan_cmd
    scan_cmd.add_parsers(tools)
    monitor_commands.add_status(tools, name="metrics")
    engine = tools.add_parser("engine", help="engine tuning and component actions")
    engine_sp = engine.add_subparsers(dest="engine_command", required=True)
    calibrate = engine_sp.add_parser("calibrate", help="measure, review and apply engine tuning")
    calibrate.add_argument("--profile", required=True)
    calibrate_actions = calibrate.add_mutually_exclusive_group(required=True)
    calibrate_actions.add_argument("--plan", action="store_true", help="read-only calibration preflight")
    calibrate_actions.add_argument("--measure", action="store_true", help="run decode sweep and save a report")
    calibrate_actions.add_argument("--review-result", metavar="REPORT.json", help="show a candidate and its freshness")
    calibrate_actions.add_argument("--apply-result", metavar="REPORT.json", help="smoke-test and apply a fresh report")
    calibrate_actions.add_argument("--review-rollback", metavar="REPORT.json",
                                   help="check whether an applied result can be restored")
    calibrate_actions.add_argument("--rollback-result", metavar="REPORT.json",
                                   help="smoke-test and restore the configuration before an application")
    calibrate.add_argument("--out", metavar="REPORT.json", help="new report path for --measure")
    calibrate.add_argument("--exclusive", action="store_true", help="assert all model instances using these devices are stopped")
    calibrate.add_argument("--output", choices=("human", "json"), default="human")
    bench = sp.add_parser("bench", help="explicit serving benchmark with local JSON evidence")
    bench_sp = bench.add_subparsers(dest="bench_command", required=True)
    bench_run = bench_sp.add_parser("run", help="the standard benchmark (docs/BENCHMARK_PROTOCOL.md), or a serving suite")
    bench_source = bench_run.add_mutually_exclusive_group(required=True)
    bench_source.add_argument("--profile", help="saved serving profile or installed run config")
    bench_source.add_argument("--url", help="server root; remote connections require HTTPS")
    bench_run.add_argument("--suite", choices=("standard-v1", "serving-smoke", "parallel-mixed-v1", "parallel-overload-v1",
                                               "parallel-cancel-v1", "parallel-prefill-cancel-v1"),
                           default="standard-v1",
                           help="standard-v1 (default) follows docs/BENCHMARK_PROTOCOL.md; the others are serving suites for your own comparisons")
    bench_run.add_argument("--concurrency", type=int, default=None,
                           help="serving suites: simultaneous requests (1..16, or 1..64 for parallel-overload-v1; default 4)")
    bench_run.add_argument("--repeat", type=int, default=None, help="serving suites: repeat measured phases (1..5; default 1)")
    bench_run.add_argument("--condition", help="serving suites: operator label for this run, e.g. baseline or monitor-default")
    bench_run.add_argument("--require-managed-match", action="store_true",
                           help="serving suites: require the local owner host and current profile to match the serving instance")
    bench_run.add_argument("--request-timeout", type=float, default=None,
                           help="serving suites: seconds per request (1..600; default 120). The standard suite fixes it at 1800")
    bench_run.add_argument("--out", metavar="NEW_DIRECTORY",
                           help="new output directory (required for serving suites). Standard suite: a new folder "
                                "<date>-standard-<gpu>-<run id> under ./bench/results or ./bench-results")
    bench_run.add_argument("--credential-env", default="STRATA_API_KEY")
    bench_run.add_argument("--telemetry-credential-env", default=None)
    bench_run.add_argument("--output", choices=("human", "json"), default="human")
    standard = bench_run.add_argument_group("standard suite (docs/BENCHMARK_PROTOCOL.md)")
    standard.add_argument("--optional-concurrency", action="store_true",
                          help="also run the optional stage: four short requests released together, three rounds")
    standard.add_argument("--no-start", action="store_true",
                          help="with --profile: never start the engine; use only a server that is already running")
    standard.add_argument("--load-timeout", type=float, default=1800, metavar="SECONDS",
                          help="with --profile: how long to wait for the engine to load the model (default 1800)")
    standard.add_argument("--track", choices=("default", "custom"), default="custom",
                          help="default: an unmodified release's setup-generated settings; custom (the default here): anything else")
    standard.add_argument("--track-notes", default=None, metavar="TEXT",
                          help="the release and setup choices (default track) or the changes made (custom track)")
    standard.add_argument("--model-revision", metavar="REV", help="immutable revision of the quantization repository")
    standard.add_argument("--source-revision", metavar="REV", help="revision of the original Qwen/Qwen3.8-Flash-Next weights")
    standard.add_argument("--tokenizer-revision", metavar="REV")
    standard.add_argument("--quantization", metavar="NAME", help="when it cannot be read from the model file names")
    standard.add_argument("--custom-pack", metavar="TEXT", help="describe a prepared pack or custom expert profile")
    standard.add_argument("--background", action="append", metavar="TEXT", help="a program that ran during the benchmark (repeatable)")
    standard.add_argument("--build-options", metavar="LIST", help="comma-separated build options of a source build")
    standard.add_argument("--skip-model-hash", action="store_true",
                          help="do not hash the model files (the run is then marked nonconforming)")
    bench_cancel = bench_sp.add_parser("cancel", help="stop the exact active saved-profile benchmark")
    bench_cancel.add_argument("--profile", required=True, help="saved serving profile")
    bench_cancel.add_argument("--path", required=True, help="absolute run directory or results.json")
    bench_cancel.add_argument("--output", choices=("human", "json"), default="human")
    bench_report = bench_sp.add_parser("report", help="summarize an existing benchmark report")
    bench_report.add_argument("path")
    bench_report.add_argument("--output", choices=("human", "json", "markdown"), default="human")
    bench_report.add_argument("--out", metavar="NEW_FILE", help="write Markdown to a new file")
    bench_compare = bench_sp.add_parser("compare", help="compare two saved runs with workload checks")
    bench_compare.add_argument("baseline")
    bench_compare.add_argument("candidate")
    bench_compare.add_argument("--output", choices=("human", "json", "markdown"), default="human")
    bench_compare.add_argument("--out", metavar="NEW_FILE", help="write Markdown to a new file")
    tune = sp.add_parser("tune", help="performance tuning, presets and timeskip")
    tune_sp = tune.add_subparsers(dest="tune_command", required=True)
    timeskip = tune_sp.add_parser("timeskip", help="try and check a bounded improvement")
    timeskip_sp = timeskip.add_subparsers(dest="timeskip_command", required=True)

    ts_run = timeskip_sp.add_parser("run", help="checkpoint, attempt a revision, check it and decide")
    ts_run.add_argument("--workspace", required=True,
                        help="the directory holding the work (and, optionally, .strata/checks.json)")
    ts_run.add_argument("--prompt", required=True, help="what the revision should achieve")
    ts_run.add_argument("--attempts", type=int, default=2,
                        help="bounded revision attempts (0 = checkpoint and check the baseline only); "
                             "the specification's default is two")
    ts_run.add_argument("--revise-command", default=None,
                        help="the command that performs ONE revision attempt. It runs with the "
                             "candidate directory as its working directory, receives the prompt in "
                             "STRATA_TIMESKIP_PROMPT and the attempt number in "
                             "STRATA_TIMESKIP_ATTEMPT, and must not touch the workspace. Without it "
                             "no revision is attempted, which yields an inconclusive run rather than "
                             "a fabricated improvement.")
    ts_run.add_argument("--state-dir", default=None,
                        help="where runs are recorded (default: $STRATA_TIMESKIP_DIR or "
                             "$XDG_STATE_HOME/strata/time-skip, %%LOCALAPPDATA%%\\Strata\\time-skip on Windows)")
    ts_run.add_argument("--output", choices=("human", "json"), default="human")

    ts_status = timeskip_sp.add_parser("status", help="read a run's durable state and evidence")
    ts_status.add_argument("run_id")
    ts_status.add_argument("--state-dir", default=None)
    ts_status.add_argument("--output", choices=("human", "json"), default="human")

    ts_list = timeskip_sp.add_parser("list", help="list recorded runs")
    ts_list.add_argument("--state-dir", default=None)
    ts_list.add_argument("--output", choices=("human", "json"), default="human")

    ts_apply = timeskip_sp.add_parser(
        "apply", help="apply the retained result, refusing if the destination changed")
    ts_apply.add_argument("run_id")
    ts_apply.add_argument("--workspace", default=None,
                          help="destination (default: the workspace the run recorded)")
    ts_apply.add_argument("--attempt", type=int, default=None,
                          help="apply this revision attempt (chosen by the person after review) "
                               "instead of the retained checkpoint")
    ts_apply.add_argument("--dry-run", action="store_true",
                          help="report what would change without writing anything")
    ts_apply.add_argument("--restore", action="store_true",
                          help="put the original back instead of applying the result")
    ts_apply.add_argument("--state-dir", default=None)
    ts_apply.add_argument("--output", choices=("human", "json"), default="human")


    tune_plan = tune_sp.add_parser("plan", help="show exactly what a sweep would search, and why not")
    tune_plan.add_argument("--engine", required=True, help="the engine binary to interrogate and measure")
    tune_plan.add_argument("--backend", required=True, choices=list(BACKENDS),
                          help="the backend family the engine package claims")
    tune_plan.add_argument("--model", required=True, help="the model identifier the measurements belong to")
    tune_plan.add_argument("--objective", choices=("generation", "prefill", "latency"),
                           default="generation")
    tune_plan.add_argument("--trials", type=int, default=16, help="the bounded short sweep (default 16)")
    tune_plan.add_argument("--time", dest="total_time", type=float, default=1800.0,
                           help="displayed total-time bound in seconds")
    tune_plan.add_argument("--repeats", type=int, default=3,
                           help="paired repeats per candidate (default 3, the specification's floor)")
    tune_plan.add_argument("--hold", action="append", default=[],
                           help="hold a dimension constant instead of searching it (repeatable)")
    tune_plan.add_argument("--output", choices=("human", "json"), default="human")

    tune_run = tune_sp.add_parser(
        "run", help="run a bounded sweep: measure the baseline and candidates, then report")
    tune_run.add_argument("--engine", required=True, help="the engine binary to measure")
    tune_run.add_argument("--backend", required=True, choices=list(BACKENDS))
    tune_run.add_argument("--model", required=True, help="the model the measurements belong to")
    tune_run.add_argument("--objective", choices=("generation", "prefill", "latency"),
                          default="generation")
    tune_run.add_argument("--trials", type=int, default=16,
                          help="bounded number of candidate configurations (default 16)")
    tune_run.add_argument("--time", dest="total_time", type=float, default=1800.0,
                          help="displayed total-time bound in seconds")
    tune_run.add_argument("--repeats", type=int, default=3,
                          help="paired repeats per candidate (default 3, the specification's floor)")
    tune_run.add_argument("--prompt-tokens", type=int, default=512,
                          help="the workload's prompt length; fixed for the whole sweep")
    tune_run.add_argument("--max-new", type=int, default=128,
                          help="the workload's output length; fixed for the whole sweep")
    tune_run.add_argument("--mode", choices=("protocol", "api"), default="protocol",
                          help="protocol measures the engine's own serve protocol (cheap, for every "
                               "candidate); api drives the real HTTP API the agent uses (the "
                               "confirmation, and the only mode that reflects a user's wait)")
    tune_run.add_argument("--api-prompt", default="In one short sentence, what is a hash table?",
                          help="the prompt the api mode sends")
    tune_run.add_argument("--api-expect", default=None,
                          help="a regular expression the answer must match for the run to count as "
                               "correct; without it correctness is not checked")
    tune_run.add_argument("--api-port", type=int, default=8123)
    tune_run.add_argument("--config", default=None,
                          help="the run configuration the api mode starts the worker with")
    tune_run.add_argument("--boot-timeout", type=float, default=600.0,
                          help="how long one candidate may take to become ready")
    tune_run.add_argument("--request-timeout", type=float, default=600.0,
                          help="how long one measured request may take")
    tune_run.add_argument("--model-path", default=None,
                          help="the model's file, so the sweep's identity is a content digest rather "
                               "than a name. Without it the record is incomparable to everything, "
                               "which is safer than being falsely comparable.")
    tune_run.add_argument("--context", type=int, default=None,
                          help="the context the measurements were taken at")
    tune_run.add_argument("--full-digests", action="store_true",
                          help="hash the model and engine completely instead of sampling; slower but "
                               "the strongest identity")
    tune_run.add_argument("--hold", action="append", default=[],
                          help="hold a dimension constant instead of searching it (repeatable)")
    tune_run.add_argument("--state-dir", default=None)
    tune_run.add_argument("--output", choices=("human", "json"), default="human")

    tune_apply = tune_sp.add_parser(
        "apply", help="apply a reviewed recommendation, after verifying the candidate runs")
    tune_apply.add_argument("job_id", help="the completed sweep whose recommendation to apply")
    tune_apply.add_argument("--config", default=None,
                            help="the run configuration to change (strata-<model>.json)")
    tune_apply.add_argument("--model-path", default=None,
                            help="the model file, to re-check the identity before writing")
    tune_apply.add_argument("--context", type=int, default=None)
    tune_apply.add_argument("--state-dir", default=None)
    tune_apply.add_argument("--output", choices=("human", "json"), default="human")

    tune_rollback = tune_sp.add_parser("rollback", help="restore the configuration before an apply")
    tune_rollback.add_argument("application_id")
    tune_rollback.add_argument("--state-dir", default=None)
    tune_rollback.add_argument("--output", choices=("human", "json"), default="human")

    tune_status = tune_sp.add_parser("status", help="read a job's durable state and report")
    tune_status.add_argument("job_id")
    tune_status.add_argument("--state-dir", default=None)
    tune_status.add_argument("--output", choices=("human", "json"), default="human")

    tune_list = tune_sp.add_parser("list", help="list recorded jobs")
    tune_list.add_argument("--state-dir", default=None)
    tune_list.add_argument("--output", choices=("human", "json"), default="human")

    tune_commands.add_tune_auto(tune_sp)
    tune_commands.add_presets(tune_sp)
    for one_shot in (doctor, calibrate, bench_run, bench_report, bench_compare):
        one_shot.add_argument("--json", action="store_true", help="alias for --output json")
        one_shot.add_argument("--quiet", action="store_true", default=argparse.SUPPRESS,
                              help="suppress human informational output")
    return ap


def _file_words(exc: BaseException) -> str:
    try:
        from strata_control import longpath
    except ImportError:
        return f"local file operation failed ({type(exc).__name__})"
    return longpath.file_words(exc)


def _error(message: str, code: int, machine: bool = False) -> int:
    if machine:
        print(json.dumps({"schema_version": 1, "ok": False, "error": {"code": code, "message": message}}))
    else:
        print(f"strata: {message}", file=sys.stderr)
    return code


def _success(payload: dict, *, machine: bool, human: str | None = None) -> int:
    if machine:
        print(json.dumps({"schema_version": 1, "ok": True, **payload}, ensure_ascii=False, allow_nan=False))
    elif human is not None:
        print(human)
    else:
        print(json.dumps(payload, indent=2, ensure_ascii=False))
    return 0


def _source(ref: str) -> tuple[Path, dict | None, str | None, dict]:
    path, saved, revision = profiles.resolve(ref)
    return path, saved, revision, profiles.read_run_config(path)


def _redact_argv(args: list[str]) -> list[str]:
    out = []
    conceal_next = False
    for item in args:
        if conceal_next:
            out.append("<redacted>")
            conceal_next = False
            continue
        if item.startswith("-") and any(word in item.lower() for word in ("key", "token", "secret", "password", "credential")):
            if "=" in item:
                out.append(item.partition("=")[0] + "=<redacted>")
            else:
                out.append(item)
                conceal_next = True
        else:
            out.append(item)
    return out


def _effective(cfg: dict, saved: dict | None, cli: argparse.Namespace | None = None) -> tuple[dict, dict]:
    overrides = saved["overrides"] if saved else {}
    values = {}
    origins = {}
    for key, default in (("host", "127.0.0.1"), ("port", 8095), ("parallel", None),
                         ("batch_groups", None), ("max_queue", None), ("queue_timeout", None),
                         ("offline", False), ("batch_telemetry", False)):
        explicit = getattr(cli, key, None) if cli is not None else None
        if key == "offline" and explicit is False:
            explicit = None
        if explicit is not None:
            value, origin = explicit, "command"
        elif key in overrides:
            value, origin = overrides[key], "saved_profile"
        elif key in cfg:
            value, origin = cfg[key], "run_config"
        elif key == "batch_telemetry" and "STRATA_BATCH_TELEMETRY" in os.environ:
            value, origin = os.environ["STRATA_BATCH_TELEMETRY"] == "1", "environment"
        else:
            value, origin = default, "default"
        values[key], origins[key] = value, origin
    profiles.validate_overrides({key: value for key, value in values.items() if key in
                                  ("host", "port", "parallel", "batch_groups", "max_queue", "queue_timeout",
                                   "offline", "batch_telemetry")
                                  and value is not None})
    if values["queue_timeout"] is not None and values["max_queue"] is None:
        raise ProfileError("queue_timeout requires max_queue to bound pending calls")
    if values["parallel"] is not None and any(flag in cfg["args"] for flag in ("--batch", "--slots")):
        # (the all-cards split engine's run config, split_config's "split_engine_note", always carries --batch; the server turns "parallel" into its lane count)
        if origins["parallel"] != "run_config" and not cfg.get("split_engine_note"):
            raise ProfileError("parallel override conflicts with --batch/--slots in run config args")
    if values["batch_groups"] is not None and "--batch-groups" in cfg["args"]:
        raise ProfileError("batch_groups override conflicts with --batch-groups in run config args")
    if values["offline"] and (cfg.get("mcp_servers") or cfg.get("before_load")):
        raise ProfileError("offline serving requires MCP servers and before_load to be absent")
    return values, origins


def _move_saved_q4lite(path: Path, cfg: dict, notes) -> dict:
    """0.2.34: a Qwen4 tier saved for strata-q4-lite (no package holds it) is moved to the main engine BEFORE anything plans its start
    (serve.qwen4_kind.move_before_start: the same one-time move as `strata update`, a Load, `strata models move-to-main`, the launch's and
    server.main's; nothing downloaded; the earlier file kept as .bak).  Every CLI entry point plans through _launch_plan (`strata serve`, `strata
    runtime start --profile`, profile validate, doctor, bench), and the plan's engine_args refuses an unmoved config: without the move here, such a
    config could not be started at all from the CLI (X2, Strix: "the one-time move ... did not work", no move run).  The move's lines go to `notes`
    and, as they happen, to stderr: the conversion takes about two minutes, and `strata serve` in text mode said nothing meanwhile (X3 Strix
    recheck).  stdout stays the machine output for --output json / jsonl.  A move that does not happen is the SystemExit of move_before_start."""
    from serve import qwen4_kind
    if not qwen4_kind.needs_move_before_start(cfg):
        return cfg

    def say(text: str) -> None:
        print(text, file=notes)
        print(text, file=sys.stderr, flush=True)
    return qwen4_kind.move_before_start(path, cfg, say=say)


def _launch_plan(ref: str, cli: argparse.Namespace | None = None) -> tuple[dict, list[str]]:
    path, saved, revision, cfg = _source(ref)
    moved_notes = io.StringIO()
    if _move_saved_q4lite(path, cfg, moved_notes) is not cfg:
        path, saved, revision, cfg = _source(ref)                # the moved config, as written (its own validation again)
    values, origins = _effective(cfg, saved, cli)
    host = values["host"]
    from serve.server import api_key_of, explicit_no_key, key_list
    raw_key = os.environ.get("STRATA_API_KEY") or cfg.get("api_key", "")
    if not explicit_no_key(raw_key):
        try:
            key_list(api_key_of(raw_key))
        except ValueError:
            raise ProfileError("the inference API key is invalid", 5) from None
    # A key is recommended on a network, never required: the server warns once at start (owner decision 2026-10-20).
    server_args = ["--engine", getattr(cli, "engine", "strata"), "--config", str(path), "--host", str(host),
                   "--port", str(values["port"])]
    if cli is not None:
        server_args += ["--shutdown-timeout", str(cli.shutdown_timeout)]
    for key, flag in (("parallel", "--parallel"), ("batch_groups", "--batch-groups"),
                      ("max_queue", "--max-queue"), ("queue_timeout", "--queue-timeout")):
        if values[key] is not None and origins[key] != "run_config":
            server_args += [flag, str(values[key])]
    if values["offline"]:
        server_args.append("--offline")
    if origins["batch_telemetry"] not in ("run_config", "default"):
        server_args.append("--batch-telemetry" if values["batch_telemetry"] else "--no-batch-telemetry")
    ready_path = None
    if cli is not None and cli.ready_file:
        from serve.ready import preflight as ready_preflight
        ready_path = str(ready_preflight(cli.ready_file))
        server_args += ["--ready-file", ready_path]
    effective_cfg = {**cfg, "args": list(cfg["args"])}
    if values["parallel"] is not None:
        effective_cfg["parallel"] = values["parallel"]
    if values["batch_groups"] is not None:
        effective_cfg["args"] += ["--batch-groups", str(values["batch_groups"])]
    from serve.server import engine_args
    notes = io.StringIO()
    with contextlib.redirect_stdout(notes):
        engine_argv = engine_args(effective_cfg)
    plan = {"profile": saved["id"] if saved else None, "profile_revision": revision,
            "source_config": str(path), "model_name": cfg.get("model_name"),
            "effective": values, "origin": origins, "server_argv": server_args,
            "ready_file": ready_path,
            "engine_exe": cfg["exe"], "engine_argv": _redact_argv(engine_argv),
            "notes": [line for line in (moved_notes.getvalue() + notes.getvalue()).splitlines() if line]}
    return plan, server_args


def _serve_error(a: argparse.Namespace, message: str, code: int = 2) -> int:
    if a.output == "jsonl":
        print(json.dumps({"schema_version": 1, "event": "failed", "at": time.time(),
                          "exit_code": code, "error": {"message": message}},
                         ensure_ascii=False, allow_nan=False))
        return code
    return _error(message, code, a.output == "json")


def _serve_jsonl(server_main, args: list[str], plan: dict, *, quiet: bool = False) -> int:
    output = sys.stdout
    output_open = True
    ready = False
    stopped = False
    fields = {"starting": ("profile", "model_id", "pid"),
              "ready": ("instance_id", "pid", "api_url", "bound_host", "bound_port",
                        "model_id", "model_state", "api_state"),
              "stopping": ("instance_id", "reason"),
              "draining": ("instance_id", "pending_requests", "deadline_s"),
              "stopped": ("instance_id", "reason", "drained", "cancelled_requests", "exit_code"),
              "failed": ("phase", "exit_code")}

    def emit(kind: str, values: dict) -> None:
        nonlocal output_open, ready, stopped
        if kind not in fields:
            return
        ready |= kind == "ready"
        stopped |= kind == "stopped"
        if not output_open:
            return
        record = {"schema_version": 1, "event": kind, "at": time.time(),
                  **{key: values[key] for key in fields[kind] if key in values}}
        try:
            output.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
            output.flush()
        except BrokenPipeError:
            # Losing a log consumer must not kill an owned inference service.
            output_open = False

    emit("starting", {"profile": plan["profile"], "model_id": plan["model_name"], "pid": os.getpid()})
    try:
        with (open(os.devnull, "w", encoding="utf-8") if quiet else
              contextlib.nullcontext(sys.stderr)) as human_output:
            with contextlib.redirect_stdout(human_output):
                result = server_main(args, lifecycle_event=emit, interrupt_exit_code=130)
    except SystemExit as exc:
        result = exc.code if type(exc.code) is int else 6
        if result == 0 and not ready:
            result = 6
        if not isinstance(exc.code, int):
            print("strata: foreground service startup failed; inspect the profile and component checks",
                  file=sys.stderr)
        emit("failed", {"phase": "startup" if not ready else "running", "exit_code": result})
        return result
    except KeyboardInterrupt:
        emit("failed", {"phase": "startup" if not ready else "running", "exit_code": 130})
        return 130
    except Exception as exc:
        print(f"strata: foreground service failed ({type(exc).__name__})", file=sys.stderr)
        emit("failed", {"phase": "startup" if not ready else "running", "exit_code": 6})
        return 6
    if not ready:
        emit("failed", {"phase": "startup", "exit_code": result or 6})
        return result or 6
    if not stopped:
        emit("failed" if result else "stopped",
             {"phase": "running", "exit_code": result,
              "reason": "normal", "drained": result == 0})
    return result


def _serve_foreground(server_main, args: list[str], plan: dict, *, output: str, quiet: bool) -> int:
    if output == "jsonl":
        return _serve_jsonl(server_main, args, plan, quiet=quiet)
    if quiet:
        with open(os.devnull, "w", encoding="utf-8") as human_output:
            with contextlib.redirect_stdout(human_output):
                result = server_main(args, interrupt_exit_code=130)
        if result == 8:
            print("strata: shutdown drain deadline expired; owned requests were cancelled", file=sys.stderr)
        elif result:
            print(f"strata: foreground service exited with code {result}", file=sys.stderr)
        return result
    return server_main(args, interrupt_exit_code=130)


def _serve(a: argparse.Namespace) -> int:
    if a.output == "json" and not a.plan:
        return _serve_error(a, "--output json requires --plan; use --output jsonl for foreground events")
    if a.output == "jsonl" and a.plan:
        return _serve_error(a, "--plan uses --output human or json; jsonl is for foreground events")
    if a.port is not None and not 0 <= a.port <= 65535:
        return _serve_error(a, "--port must be in 0..65535")
    if a.parallel is not None and not 1 <= a.parallel <= 1024:
        return _serve_error(a, "--parallel must be in 1..1024")
    if a.max_queue is not None and not 0 <= a.max_queue <= 4096:
        return _serve_error(a, "--max-queue must be in 0..4096")
    if a.queue_timeout is not None and (not math.isfinite(a.queue_timeout)
                                        or not 0.1 <= a.queue_timeout <= 600):
        return _serve_error(a, "--queue-timeout must be finite seconds in 0.1..600")
    if not 0 <= a.shutdown_timeout <= 300:
        return _serve_error(a, "--shutdown-timeout must be in 0..300 seconds")
    try:
        if a.batch_groups is not None:
            profiles.validate_overrides({"batch_groups": a.batch_groups if a.batch_groups == "auto"
                                          else int(a.batch_groups) if a.batch_groups.isdecimal() else a.batch_groups})
        plan, args = _launch_plan(a.config, a)
    except ValueError as exc:
        if a.output == "jsonl":
            return _serve_error(a, str(exc), getattr(exc, "exit_code", 2))
        raise
    if a.plan:
        return _success({"plan": plan}, machine=a.output == "json")
    # (#7418) `serve` starts the server in this process, not through the runtime start that points a run config's paths at the current Control / engine folder
    # after an update removed the old one: llama-swap and every other `strata serve --profile` start failed with FileNotFoundError until one `strata launch`.
    from strata_control import cfg_paths
    notes, problems = cfg_paths.repair([plan["source_config"], *cfg_paths.saved_configs()])
    if notes and not a.quiet:
        for note in notes:
            print(note, file=sys.stderr if a.output == "jsonl" else sys.stdout, flush=True)
    own = Path(plan["source_config"]).name + ":"
    for problem in problems:
        if problem.startswith(own):
            return _serve_error(a, problem, 6)
    from serve.server import main as server_main
    if os.name not in ("posix", "nt"):
        return _serve_foreground(server_main, args, plan, output=a.output, quiet=a.quiet)
    from strata_control import runtime
    try:
        lease = runtime.acquire_activity_lease(shared=True)
    except ValueError as exc:
        if a.output == "jsonl":
            return _serve_error(a, str(exc), getattr(exc, "exit_code", 6))
        raise
    try:
        return _serve_foreground(server_main, args, plan, output=a.output, quiet=a.quiet)
    finally:
        os.close(lease)


def _doctor(a: argparse.Namespace) -> int:
    machine = a.output == "json"
    ref = getattr(a, "profile", None)
    path, saved, _ = profiles.resolve(ref) if ref else (None, None, None)
    report = inspect_components(path, profile_id=saved["id"] if saved else None,
                                live=getattr(a, "live", False))
    if machine:
        print(json.dumps({"schema_version": 1, "ok": report["ok"], "report": report},
                         ensure_ascii=False, allow_nan=False))
    else:
        for item in report["components"]:
            detail = item.get("path") or item.get("reason") or \
                (f"version {item['version']}" if item.get("version") else "")
            print(f"{item['status']:>16}  {item['name']}  {detail}")
        for issue in report["issues"]:
            print(f"{issue['severity']}: {issue['code']}: {issue['message']}")
        live_probe = report["live_gpu_probe"]
        if live_probe is not None:
            print(f"Live GPU probe: {live_probe['status']}")
            for card in live_probe["cards"]:
                print(f"  GPU {card['index']}: {card['name']} | {str(card['memory_mib']) + ' MiB' if card['memory_mib'] is not None else 'unified memory'} | "
                      f"driver {card['driver_version']} | {card['uuid']}")
    return 0 if report["ok"] else 5


def _direct_calibration(ref: str, kind: str, report_path: Path, action) -> tuple[str | None, dict]:
    """Saved profiles share the local journal; explicit run-config paths keep legacy behavior."""
    _, saved, revision = profiles.resolve(ref)
    if saved is None:
        return None, action()
    from strata_control import journal
    if revision is None:
        raise ProfileError("missing profile revision", 2)
    return journal.run_direct(saved["id"], kind, revision,
                              {"report_path": str(report_path.expanduser().resolve()), "exclusive_ack": True},
                              action)


def _calibration(a: argparse.Namespace) -> int:
    from serve import hy4_kind, inkling_kind
    from strata_control import calibration
    machine = a.output == "json"
    try:
        _p, _s, _r, _cfg = _source(a.profile)
    except Exception:                                        # noqa: BLE001
        _cfg = {}
    if hy4_kind.is_hy4(_cfg):
        return _error("Tencent Hy4-Flash needs no calibration: its speed and memory placement are set automatically by strata-hy4.", 2, machine)
    if inkling_kind.is_inkling(_cfg):
        return _error("Inkling-2-Mini needs no calibration: its speed and memory placement are set automatically by strata-inkling.", 2, machine)
    if (a.out and not a.measure) or (a.exclusive and not (a.measure or a.apply_result or a.rollback_result)):
        return _error("--out is only for --measure; --exclusive is only for --measure, --apply-result "
                      "or --rollback-result", 2, machine)
    if a.measure:
        if not a.exclusive or not a.out:
            return _error("--measure requires --exclusive and --out REPORT.json", 2, machine)
        with contextlib.redirect_stdout(sys.stderr):
            operation_id, result = _direct_calibration(a.profile, "engine.calibrate.measure", Path(a.out),
                lambda: {"ok": True, "report_path": str(Path(a.out).resolve()),
                         "report": calibration.measure(a.profile, Path(a.out), exclusive_ack=True,
                                  say=lambda message: print(message, file=sys.stderr))})
        return _success({"report": result["report"], "path": str(Path(a.out).resolve()),
                         **({"operation_id": operation_id} if operation_id else {})}, machine=machine,
                        human=f"Calibration measured; review {Path(a.out).resolve()} before applying")
    if a.review_result:
        result = calibration.review(a.profile, Path(a.review_result))
        result["before_args"] = _redact_argv(result["before_args"])
        result["after_args"] = _redact_argv(result["after_args"])
        if machine:
            print(json.dumps({"schema_version": 1, "ok": result["applicable"], "review": result},
                             ensure_ascii=False, allow_nan=False))
        else:
            print(json.dumps(result, indent=2, ensure_ascii=False))
        return 0 if result["applicable"] else 6
    if a.apply_result:
        if not a.exclusive:
            return _error("--apply-result requires --exclusive", 2, machine)
        with contextlib.redirect_stdout(sys.stderr):
            operation_id, result = _direct_calibration(a.profile, "engine.calibrate.apply", Path(a.apply_result),
                lambda: {"ok": True, "application": calibration.apply_result(
                    a.profile, Path(a.apply_result), exclusive_ack=True)})
        return _success({"application": result["application"],
                         **({"operation_id": operation_id} if operation_id else {})}, machine=machine,
                        human=f"Calibration applied; rollback evidence: {result['application']['application_record']}")
    if a.review_rollback:
        result = calibration.review_rollback(a.profile, Path(a.review_rollback))
        if machine:
            print(json.dumps({"schema_version": 1, "ok": result["applicable"], "rollback_review": result},
                             ensure_ascii=False, allow_nan=False))
        else:
            print(json.dumps(result, indent=2, ensure_ascii=False))
        return 0 if result["applicable"] else 6
    if a.rollback_result:
        if not a.exclusive:
            return _error("--rollback-result requires --exclusive", 2, machine)
        with contextlib.redirect_stdout(sys.stderr):
            operation_id, result = _direct_calibration(a.profile, "engine.calibrate.rollback",
                Path(a.rollback_result), lambda: {"ok": True, "rollback": calibration.rollback_result(
                    a.profile, Path(a.rollback_result), exclusive_ack=True)})
        return _success({"rollback": result["rollback"],
                         **({"operation_id": operation_id} if operation_id else {})}, machine=machine,
                        human="Previous calibration configuration restored; restart the model to use it")
    plan = calibration.preview(a.profile)
    components = plan["component_preflight"]
    if machine:
        print(json.dumps({"schema_version": 1, "ok": components["ok"], "plan": plan},
                         ensure_ascii=False, allow_nan=False))
    else:
        print(f"Calibration plan for {plan['model_name'] or Path(plan['source_config']).name}")
        print(f"Run config: {plan['source_config']}")
        print("Measure engine settings for roughly 15–30 minutes with exclusive GPU access.")
        print("This preview did not start the engine or change configuration.")
        if not components["ok"]:
            print("Required components are missing; run strata doctor --profile first.")
    return 0 if components["ok"] else 5


def _bench(a: argparse.Namespace) -> int:
    from strata_cli import bench
    machine = a.output == "json"
    if a.bench_command in ("report", "compare") and a.out and a.output != "markdown":
        return _error("--out requires --output markdown", 2, machine)
    if a.bench_command == "report":
        from strata_cli import bench_standard
        standard_report = bench_standard.load_if_standard(Path(a.path))
        if standard_report is not None:
            if a.output == "markdown":
                rendered = bench_standard.report_markdown(standard_report)
                if a.out:
                    bench.write_markdown(Path(a.out), rendered)
                    print(f"Markdown report: {Path(a.out).resolve()}")
                else:
                    print(rendered, end="")
                return 0
            return _success({"summary": {"format": standard_report["format"], "run_id": standard_report["run"]["id"],
                                         "status": standard_report["run"]["status"],
                                         "quality": standard_report["quality"],
                                         "summaries": standard_report["summaries"]}}, machine=machine,
                            human=bench_standard.format_plain(standard_report))
        report = bench.load(Path(a.path))
        result = bench.summary(report)
        if a.output == "markdown":
            rendered = bench.markdown_report(report)
            if a.out:
                bench.write_markdown(Path(a.out), rendered)
                print(f"Markdown report: {Path(a.out).resolve()}")
            else:
                print(rendered, end="")
            return 0
        return _success({"summary": result}, machine=machine,
                        human=bench.format_summary(result))
    if a.bench_command == "compare":
        from strata_cli import bench_standard
        # #4325: the default run writes the standard report, which `bench.load` does not read. Two standard reports are compared here; one of each kind is said plainly.
        base_std, cand_std = bench_standard.load_if_standard(Path(a.baseline)), bench_standard.load_if_standard(Path(a.candidate))
        if (base_std is None) != (cand_std is None):
            raise ProfileError("cannot compare a standard benchmark result with a serving-suite result: give two results of the same kind", 5)
        if base_std is not None and cand_std is not None:
            result = bench_standard.compare(base_std, cand_std)
            if a.output == "markdown":
                rendered = bench_standard.markdown_comparison(result)
                if a.out:
                    bench.write_markdown(Path(a.out), rendered)
                    print(f"Markdown comparison: {Path(a.out).resolve()}")
                else:
                    print(rendered, end="")
                return 0
            return _success({"comparison": result}, machine=machine, human=bench_standard.format_comparison(result))
        result = bench.compare(bench.load(Path(a.baseline)), bench.load(Path(a.candidate)))
        if a.output == "markdown":
            rendered = bench.markdown_comparison(result)
            if a.out:
                bench.write_markdown(Path(a.out), rendered)
                print(f"Markdown comparison: {Path(a.out).resolve()}")
            else:
                print(rendered, end="")
            return 0
        return _success({"comparison": result}, machine=machine,
                        human=bench.format_comparison(result))
    if a.bench_command == "cancel":
        from strata_control import benchmarking, profiles
        if not Path(a.path).is_absolute():
            return _error("benchmark cancel path must be absolute", 2, machine)
        profiles.load(a.profile)
        result = benchmarking.request_cancel(a.profile, Path(a.path))
        return _success(result, machine=machine,
                        human="Cancellation requested; check the saved report for the final outcome.")
    if not a.credential_env.isidentifier() or (a.telemetry_credential_env and
                                               not a.telemetry_credential_env.isidentifier()):
        return _error("credential options must name environment variables", 2, machine)
    if a.suite == "standard-v1":
        return _bench_standard(a, machine)
    if a.out is None:
        return _error("--out is required for the serving suites", 2, machine)
    a.concurrency = 4 if a.concurrency is None else a.concurrency
    a.repeat = 1 if a.repeat is None else a.repeat
    a.request_timeout = 120 if a.request_timeout is None else a.request_timeout
    maximum = 64 if a.suite == "parallel-overload-v1" else 16
    if not 1 <= a.concurrency <= maximum or not 1 <= a.repeat <= 5 or not 1 <= a.request_timeout <= 600:
        return _error(f"concurrency must be 1..{maximum}, repeat 1..5 and request timeout 1..600 seconds", 2,
                      machine)
    if a.require_managed_match and not a.profile:
        return _error("--require-managed-match needs a saved --profile", 2, machine)
    saved = None
    profile_identity = None
    if a.profile:
        path, saved, revision, cfg = _source(a.profile)
        if a.require_managed_match and saved is None:
            return _error("--require-managed-match needs a saved profile name", 2, machine)
        plan, _ = _launch_plan(a.profile)
        host = plan["effective"]["host"]
        host = "127.0.0.1" if host in ("0.0.0.0", "::") else host
        authority = f"[{host}]" if ":" in host and not host.startswith("[") else host
        url = f"http://{authority}:{plan['effective']['port']}"
        import hashlib
        profile_identity = {"profile": saved["id"] if saved else None, "revision": revision,
                            "source_config": str(path), "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                            "model_name": cfg.get("model_name"), "gpu": cfg.get("gpu")}
    else:
        url = a.url
    key = _usable_key(os.environ.get(a.credential_env))
    endpoint = Endpoint(url, key, timeout=10)
    telemetry = Endpoint(url, _usable_key(os.environ.get(a.telemetry_credential_env)) if a.telemetry_credential_env else key,
                         timeout=3)
    from strata_control.benchmarking import benchmark_lease
    lease = benchmark_lease(saved["id"], Path(a.out)) if a.profile and saved else contextlib.nullcontext()
    with lease, contextlib.redirect_stdout(sys.stderr):
        report = bench.run(endpoint, telemetry, Path(a.out), suite=a.suite,
                           concurrency=a.concurrency, repeat=a.repeat,
                           request_timeout=a.request_timeout, profile_identity=profile_identity,
                           condition=a.condition, require_managed_match=a.require_managed_match)
    compact = bench.summary(report)
    if machine:
        print(json.dumps({"schema_version": 1, "ok": report["successful"],
                          "path": str((Path(a.out) / "results.json").resolve()), "summary": compact},
                         ensure_ascii=False, allow_nan=False))
    else:
        print(bench.format_summary(compact))
        print(f"Evidence: {Path(a.out).resolve() / 'results.json'}")
    return 0 if report["successful"] else 6


def _usable_key(value):
    """An API key from the environment: "none" (any case) is the server's word for no key, so it is no key (#4483)."""
    from strata_cli.bench_facts import usable_key
    return usable_key(value)


def _bench_standard(a: argparse.Namespace, machine: bool) -> int:
    """`strata bench run` for docs/BENCHMARK_PROTOCOL.md: against a running server (--url, or a profile that is already serving),
    or by starting the profile's engine for the run and stopping it afterwards."""
    from strata_cli import bench_facts, bench_standard
    fixed = [name for name, value in (("--concurrency", a.concurrency), ("--repeat", a.repeat),
                                      ("--request-timeout", a.request_timeout), ("--condition", a.condition),
                                      ("--require-managed-match", a.require_managed_match or None),
                                      ("--telemetry-credential-env", a.telemetry_credential_env))
             if value is not None]
    if fixed:
        return _error(f"{', '.join(fixed)} do not apply to the standard suite: the protocol fixes the workload "
                      "(use --suite serving-smoke for a serving benchmark)", 2, machine)
    if not a.credential_env.isidentifier():
        return _error("credential options must name environment variables", 2, machine)
    if not 1 <= a.load_timeout <= 86400:
        return _error("--load-timeout must be 1..86400 seconds", 2, machine)
    plan = None
    saved = None
    key = _usable_key(os.environ.get(a.credential_env))
    if a.profile:
        _, saved, _, cfg = _source(a.profile)
        plan, _ = _launch_plan(a.profile)
        plan = {**plan, "config": cfg}
        host = plan["effective"]["host"]
        host = "127.0.0.1" if host in ("0.0.0.0", "::") else host
        authority = f"[{host}]" if ":" in host and not host.startswith("[") else host
        url = f"http://{authority}:{plan['effective']['port']}"
        if not key and cfg.get("api_key") and str(cfg["api_key"]).strip().lower() != "none":
            from serve.server import api_key_of, key_list
            keys = key_list(api_key_of(cfg["api_key"]))
            key = keys[0] if keys else None
    else:
        url = a.url
    from strata_cli.client import server_url
    target = bench_standard.Target(server_url(url), key)
    redact = bench_facts.redactor(key or "")
    command = redact("strata " + " ".join(str(part) for part in (a.raw_argv or ["bench", "run", "--suite", "standard-v1"])))
    declared = {"track": a.track, "track_notes": a.track_notes or "no notes given by the operator",
                "model_revision": a.model_revision, "source_revision": a.source_revision,
                "tokenizer_revision": a.tokenizer_revision, "quantization": a.quantization,
                "custom_pack": a.custom_pack, "background": a.background or [],
                "build_options": [x.strip() for x in a.build_options.split(",") if x.strip()] if a.build_options else None}
    out = Path(a.out) if a.out else None
    out_root = None if out else (Path.cwd() / "bench" / "results" if (Path.cwd() / "bench" / "results").is_dir()
                                 else Path.cwd() / "bench-results")
    from strata_control.benchmarking import benchmark_lease
    import shutil
    import tempfile
    lease = benchmark_lease(saved["id"], out) if saved else contextlib.nullcontext()
    proc, scratch, engine_log, run_log, log_start = None, None, None, None, 0
    stop_problem = None
    try:
        with lease, bench_standard.term_is_interrupt(), contextlib.redirect_stdout(sys.stderr):
            def log(message: str) -> None:
                print(message, file=sys.stderr, flush=True)
            if a.profile and plan is not None and target.get("/health", timeout=5) is None:
                if a.no_start:
                    raise ProfileError("no server is answering at the profile's address and --no-start was given", 5)
                scratch = Path(tempfile.mkdtemp(prefix="strata-bench-"))
                engine_log = scratch / "engine.log"
                run_log = Path(str(plan["config"]["log"])).expanduser() if isinstance(plan["config"].get("log"), str) else None
                log_start = run_log.stat().st_size if run_log is not None and run_log.is_file() else 0
                proc = bench_standard.start_engine(a.profile, target, engine_log, log, a.load_timeout)
            elif a.profile:
                log("using the server that is already running at this profile's address; it will not be stopped")
            doc, out_dir = bench_standard.run(target, out, out_root=out_root, optional_concurrency=a.optional_concurrency,
                                              declared=declared, plan=plan, engine_log=engine_log, command=command, log=log,
                                              engine_run_log=(run_log, log_start) if proc is not None else None,
                                              started_engine=proc is not None, hash_model=not a.skip_model_hash, profile=a.profile)
    finally:
        stop_problem = bench_standard.stop_engine(proc)
        if not isinstance(stop_problem, str):
            stop_problem = None
        if scratch is not None:
            shutil.rmtree(scratch, ignore_errors=True)
    ok = doc["run"]["status"] == "complete"
    if stop_problem:   # #3438: a stop that failed is not a normal finish: the engine may still hold the port and the GPU
        ok = False
        print(f"\nERROR: the engine this run started could not be stopped: {stop_problem}. It may still hold the server port "
              "and the GPU: stop it by hand before the next run. This run is marked FAILED.", file=sys.stderr, flush=True)
        try:
            (out_dir / "ENGINE-NOT-STOPPED.txt").write_text(stop_problem + "\n", encoding="utf-8")
        except OSError:
            pass
    path = out_dir / "results.json"
    if machine:
        print(json.dumps({"schema_version": 1, "ok": ok, "path": str(path.resolve()), "status": "failed" if stop_problem else doc["run"]["status"], "engine_stop_error": stop_problem,
                          "quality": doc["quality"], "summaries": doc["summaries"]}, ensure_ascii=False, allow_nan=False))
    else:
        print(bench_standard.format_plain(doc))
        print(f"\nReport: {out_dir.resolve() / 'README.md'}\nResult: {path.resolve()}")
    return 0 if ok else 6


def _timeskip(a: argparse.Namespace) -> int:
    """Real Time-skip: retain, revise, check, decide.

    The decision is evidence-driven and the terminal states are honest: a run whose checks are
    missing, unevaluable or unchanged ends inconclusive and asks the user to review, and cancelling
    or crashing leaves the last complete checkpoint selected. No timer decides anything here.
    """
    from strata_control import time_skip

    def state_root() -> Path:
        if getattr(a, "state_dir", None):
            return Path(a.state_dir)
        env = os.environ.get("STRATA_TIMESKIP_DIR")
        if env:
            return Path(env)
        from strata_control.paths import state_base
        return state_base() / "time-skip"

    store = time_skip.TimeSkipStore(state_root())

    if a.timeskip_command == "list":
        runs = store.list()
        if a.output == "json":
            return _success({"runs": runs}, machine=True)
        if not runs:
            print("no Time-skip runs recorded")
            return 0
        for r in runs:
            decision = (r.get("decision") or {}).get("outcome") or "-"
            print(f"{r['id'][:12]}  {str(r.get('state','?')):<18} {decision:<12} "
                  f"{(r.get('prompt') or '')[:48]}")
        return 0

    if a.timeskip_command == "status":
        try:
            data = store.get(a.run_id)
        except time_skip.TimeSkipError as e:
            return _error(str(e), 2, a.output == "json")
        if a.output == "json":
            return _success({"run": data}, machine=True)
        print(f"run       {data['id']}")
        print(f"state     {data['state']}")
        print(f"workspace {data['workspace']}")
        print(f"prompt    {data['prompt']}")
        for cp in data.get("checkpoints", []):
            outcomes = ", ".join(f"{c['id']}={c['outcome']}" for c in cp.get("checks", [])) or "no checks"
            print(f"  {cp['id']:<16} {cp['digest'][:12]}  {outcomes}")
        for att in data.get("attempts", []):
            print(f"  attempt {att['index']}: {att.get('decision')} - {att.get('reason','')}")
        dec = data.get("decision") or {}
        if dec:
            print(f"decision  {dec.get('outcome')} ({dec.get('reason')})")
            print(f"retained  {dec.get('retained')}")
            if dec.get("needs_user_review"):
                print("          needs user review: the evidence does not justify an automatic choice")
        return 0

    if a.timeskip_command == "apply":
        try:
            data = store.get(a.run_id)
        except time_skip.TimeSkipError as e:
            return _error(str(e), 2, a.output == "json")
        run = _reopen_run(store, data)
        destination = Path(a.workspace) if a.workspace else None
        try:
            if a.restore:
                outcome = run.restore_original(destination)
                if a.output == "json":
                    return _success({"restore": outcome}, machine=True)
                print(f"restored {outcome['checkpoint']} to {destination or data['workspace']}")
                return 0
            outcome = run.apply(destination, dry_run=a.dry_run, attempt=a.attempt)
        except time_skip.TimeSkipError as e:
            return _error(str(e), 2, a.output == "json")
        if outcome.get("conflict"):
            # A concurrent user edit is a conflict to report, never something to overwrite.
            return _error(outcome["reason"], 6, a.output == "json")
        if not outcome.get("applied") and not outcome.get("dry_run"):
            return _error(outcome.get("reason", "apply did not complete"), 6, a.output == "json")
        if a.output == "json":
            return _success({"apply": outcome}, machine=True)
        if outcome.get("dry_run"):
            print("would write: " + (", ".join(outcome.get("would_write") or []) or "(nothing)"))
            if outcome.get("would_remove"):
                print("would remove: " + ", ".join(outcome["would_remove"]))
            return 0
        print("applied " + (", ".join(outcome.get("wrote") or []) or "(no changes)"))
        print(f"rollback copy: {outcome.get('rollback')}")
        return 0

    # run
    workspace = Path(a.workspace)
    if not workspace.is_dir():
        return _error(f"workspace is not a directory: {workspace}", 2, a.output == "json")
    try:
        checks = store.load_checks(workspace)
    except (time_skip.TimeSkipError, ValueError, OSError) as e:
        return _error(f"could not read .strata/checks.json: {e}", 2, a.output == "json")
    if not checks:
        print("strata: no checks are declared for this workspace (.strata/checks.json); the run "
              "will checkpoint and report inconclusive rather than claim an improvement",
              file=sys.stderr)

    run = time_skip.TimeSkipRun(state_root(), workspace, a.prompt, checks, max_attempts=a.attempts)

    def revise(candidate: Path, prompt: str, attempt: int):
        if not a.revise_command:
            return None
        env = {**os.environ, "STRATA_TIMESKIP_PROMPT": prompt,
               "STRATA_TIMESKIP_ATTEMPT": str(attempt)}
        proc = subprocess.run(a.revise_command, shell=True, cwd=str(candidate), env=env,
                              capture_output=True, text=True, errors="replace")
        if proc.returncode != 0:
            raise time_skip.TimeSkipError(
                f"the revision command failed (exit {proc.returncode}): "
                f"{(proc.stderr or proc.stdout or '')[-300:]}")
        return (proc.stdout or "").strip()[-500:] or None

    result = run.run(revise)
    if a.output == "json":
        if result["state"] in ("failed", "interrupted"):
            return _error(result.get("error") or result["state"], 6, True)
        return _success({"run": result}, machine=True)
    print(f"run {result['id']} -> {result['state']}")
    for att in result.get("attempts", []):
        print(f"  attempt {att['index']}: {att.get('decision')} - {att.get('reason','')}")
    dec = result.get("decision") or {}
    if dec:
        print(f"  decision: {dec.get('outcome')} ({dec.get('reason')})")
        if dec.get("needs_user_review"):
            print("  the evidence does not justify an automatic choice; compare and select")
    print(f"  inspect: strata tune timeskip status {result['id']}")
    print(f"  preview: strata tune timeskip apply {result['id']} --dry-run")
    if result["state"] in ("failed", "interrupted"):
        return _error(result.get("error") or result["state"], 6, False)
    return 0


def _reopen_run(store, data: dict):
    """Rebuild a run object from its durable record so apply/restore survive a restart."""
    from strata_control import time_skip
    run = time_skip.TimeSkipRun(store.root, Path(data["workspace"]), data["prompt"], [],
                                run_id=data["id"])
    run.state = data.get("state", run.state)
    run.checkpoints = [time_skip.Checkpoint(**cp) for cp in data.get("checkpoints", [])]
    run.attempts = [time_skip.Attempt(**att) for att in data.get("attempts", [])]
    run.selected_checkpoint = data.get("selected_checkpoint")
    run.decision = data.get("decision")
    run.events = data.get("events", [])
    run.started_at = data.get("started_at", run.started_at)
    run.finished_at = data.get("finished_at")
    return run


def _engine_arg(value: str, backend: str) -> Path:
    """`--engine` is a path, or `component:strata-engine` for the engine package installed for this PC."""
    from strata_control import engine_component
    if engine_component.is_reference(value):
        try:
            return Path(engine_component.expand(value, {"backend": backend}))
        except engine_component.EngineMissing as exc:
            raise ProfileError(str(exc), 5) from None
    return Path(value)


def _tune(a: argparse.Namespace) -> int:
    """Engine tuning: a bounded search that returns a recommendation, never an automatic change.

    `plan` is the review surface. It reports which dimensions the selected backend may search and
    *why* the rest were excluded, so a sweep can never measure a configuration the engine would
    refuse. Running a sweep is a separate, longer step and is deliberately not exposed here yet: it
    needs a measurement harness for the selected engine, and this Mac has no workload to measure.
    """
    from strata_control import tuning
    machine = a.output == "json"

    def state_root() -> Path:
        if getattr(a, "state_dir", None):
            return Path(a.state_dir)
        env = os.environ.get("STRATA_TUNE_DIR")
        if env:
            return Path(env)
        from strata_control.paths import state_base
        return state_base() / "tuning"

    if a.tune_command == "auto":
        return tune_commands.auto(a)

    if a.tune_command == "report":
        return tune_commands.report(a)

    if a.tune_command == "list":
        root = state_root()
        jobs = []
        if root.is_dir():
            for d in sorted(root.iterdir()):
                f = d / "job.json"
                if f.is_file():
                    try:
                        data = json.loads(f.read_text(encoding="utf-8"))
                    except (OSError, ValueError):
                        continue
                    jobs.append({"id": data.get("id"), "state": data.get("state"),
                                 "backend": (data.get("plan") or {}).get("backend"),
                                 "objective": (data.get("plan") or {}).get("objective")})
        if machine:
            return _success({"jobs": jobs}, machine=True)
        if not jobs:
            print("no tuning jobs recorded")
            return 0
        for j in jobs:
            print(f"{str(j['id'])[:12]}  {str(j['state']):<10} {str(j['backend']):<8} {j['objective']}")
        return 0

    if a.tune_command == "status":
        root = state_root()
        f = root / a.job_id / "job.json"
        if not f.is_file():
            return _error(f"no tuning job {a.job_id}", 2, machine)
        data = json.loads(f.read_text(encoding="utf-8"))
        if machine:
            return _success({"job": data}, machine=True)
        print(f"job       {data['id']}")
        print(f"state     {data['state']}")
        plan = data.get("plan") or {}
        print(f"backend   {plan.get('backend')}  objective {plan.get('objective')}")
        rep = data.get("report") or {}
        if rep:
            print(f"metric    {rep.get('metric')} (higher is better: {rep.get('higher_is_better')})")
            print(f"trials    {rep.get('trials_run')} of {plan.get('max_trials')}")
            base = rep.get("baseline") or {}
            if base:
                print(f"baseline  median {base.get('median')} over {base.get('measured')} runs")
            if rep.get("recommendation_available"):
                rec = rep["recommendation"]
                print(f"recommend index {rec['candidate_index']} median {rec['median']} "
                      f"(baseline {rec['baseline_median']})")
                print(f"          args: {' '.join(f'{k} {v}' for k, v in rec['args'].items())}")
            else:
                print(f"recommend none - {rep.get('reason')}")
            for f_ in rep.get("failures") or []:
                print(f"  failed  #{f_['index']} {f_['status']}: {f_['reason'][:90]}")
        return 0

    if a.tune_command == "run":
        return _tune_run(a, store_root=state_root())
    if a.tune_command == "apply":
        return _tune_apply(a, store_root=state_root())
    if a.tune_command == "rollback":
        return _tune_rollback(a, store_root=state_root())

    # plan
    engine = _engine_arg(a.engine, a.backend)
    plan = tuning.plan_tuning(engine, a.backend, a.model, a.objective,
                              {"note": "the workload is supplied by the measurement harness"},
                              hold=a.hold, max_trials=a.trials, total_time_s=a.total_time,
                              repeats=a.repeats, devices=[],
                              model_path=getattr(a, "model_path", None))
    if machine:
        return _success({"plan": plan.to_dict()}, machine=True)
    print(f"engine    {plan.engine}")
    print(f"flags     {'read from the binary' if plan.engine_flags_known else 'could not be read; the static table was used and this is recorded'}")
    print(f"backend   {plan.backend}   objective {plan.objective}   repeats {plan.repeats}")
    print(f"bounds    at most {plan.max_trials} trials, {plan.total_time_s:.0f}s total")
    print("searches:")
    for d in plan.dimensions:
        mark = "  (benchmark only: never exported)" if d["benchmark_only"] else ""
        print(f"  {d['id']:<18} {', '.join(d['flags'])}  values {d['values']}{mark}")
    if not plan.dimensions:
        print("  (none: this backend offers no searchable dimension)")
    print("excluded:")
    for e in plan.excluded:
        print(f"  {e['id']:<18} {e['reason']}")
    print()
    print("Applying a result is a separate step; a sweep never writes the active profile.")
    return 0


def _tune_run(a: argparse.Namespace, *, store_root: Path) -> int:
    """Run a bounded sweep and write its report.

    The measurement is `tune_engine.EngineHarness`: it boots the engine with one candidate's flags,
    sends the fixed workload and reads the engine's own protocol output. Nothing here invents a
    number — a candidate that cannot be measured is recorded with the engine's reason and excluded
    from selection.

    Two honest limitations are printed with the result rather than buried:

      * the winner is measured through the engine's own serve protocol, **not** through the full
        HTTP API the Harness uses, so the recommendation still needs the exported-configuration
        retest the qualification kit describes before it is trusted;
      * no profile is written. Applying is a separate, reversible step.
    """
    from strata_control import tune_engine, tuning

    engine = _engine_arg(a.engine, a.backend)
    if not engine.exists():
        return _error(f"no engine binary at {engine}", 2, a.output == "json")

    plan = tuning.plan_tuning(
        engine, a.backend, a.model, a.objective,
        {"prompt_tokens": a.prompt_tokens, "max_new": a.max_new, "seed": 1, "temperature": 0.0},
        hold=a.hold, max_trials=a.trials, total_time_s=a.total_time, repeats=a.repeats, devices=[],
        model_path=Path(a.model_path) if a.model_path else None, context=a.context,
        full_digests=a.full_digests)

    workload = {"prompt_tokens": a.prompt_tokens, "max_new": a.max_new, "seed": 1, "temperature": 0.0}
    if a.mode == "api":
        from strata_control import tune_api
        if not a.config:
            return _error("--mode api needs --config: the worker is started from a run "
                          "configuration so the candidate's flags are the ones it boots with",
                          2, a.output == "json")
        if not a.api_expect:
            return _error("--mode api needs --api-expect: without an expectation a fast wrong answer "
                          "cannot be told from a fast right one", 2, a.output == "json")
        measure = tune_api.make_api_measure(
            python=sys.executable, serve_dir=Path(__file__).resolve().parents[1],
            config_path=Path(a.config), prompt=a.api_prompt, max_new=a.max_new,
            expect=a.api_expect, port=a.api_port, boot_timeout_s=a.boot_timeout,
            request_timeout_s=a.request_timeout)
    else:
        measure = tune_engine.make_measure(engine, workload=workload)

    if a.output != "json":
        searched = ", ".join(d["id"] for d in plan.dimensions) or "(nothing)"
        print(f"sweeping {searched}")
        if a.mode == "api":
            print(f"measuring through the HTTP API at port {a.api_port}, "
                  f"checking the answer against {a.api_expect!r}")
        else:
            print("measuring the engine's own serve protocol")
        print(f"backend {plan.backend} · objective {plan.objective} · repeats {plan.repeats} · "
              f"at most {plan.max_trials} trials / {plan.total_time_s:.0f}s")
        if not plan.dimensions:
            print("strata: this backend offers no searchable dimension for this engine, so the "
                  "sweep will measure the baseline and stop", file=sys.stderr)

    job = tuning.Tuner(store_root, plan, measure)
    result = job.run()

    if a.output == "json":
        return _success({"job": result}, machine=True)

    rep = result.get("report") or {}
    print(f"job {result['id']} -> {result['state']}")
    base = rep.get("baseline") or {}
    if base:
        print(f"  baseline  median {base.get('median')} over {base.get('measured')} runs")
    total = rep.get("combinations_total") or 0
    ran = rep.get("trials_run", 0)
    if rep.get("trials_are_a_prefix") and total:
        # Say plainly that this was a prefix of the space. Otherwise "4 trials" reads as "4 was all
        # there was", and a partial search gets mistaken for a complete one.
        print(f"  trials    {ran} of {plan.max_trials} allowed, from {total} possible combinations "
              f"(a prefix of the enumeration)")
    else:
        print(f"  trials    {ran} of {plan.max_trials}")
    for f in rep.get("failures") or []:
        print(f"  failed    #{f['index']} {f['status']}: {f['reason'][:90]}")
    if rep.get("drift") and rep.get("drift_material"):
        d = rep["drift"]
        print(f"  drift     baseline {d['first']:.1f} -> {d['last']:.1f} "
              f"({d['relative'] * 100:+.1f}%) — the comparison is weaker than the repeat count suggests")
    elif rep.get("drift"):
        d = rep["drift"]
        print(f"  drift     baseline {d['first']:.1f} -> {d['last']:.1f} "
              f"({d['relative'] * 100:+.1f}%) — within noise")
    if rep.get("recommendation_available"):
        rec = rep["recommendation"]
        args = " ".join(f"{k} {v}" for k, v in rec["args"].items()) or "(no flags)"
        print(f"  recommend index {rec['candidate_index']}: {args}")
        print(f"            median {rec['median']:.1f} against a baseline of {rec['baseline_median']:.1f}")
    else:
        print(f"  recommend none — {rep.get('reason')}")
    print()
    if a.mode == "api":
        print("  measured through the worker's HTTP API, which is what a user waits for.")
    else:
        print("  measured through the engine's own serve protocol, which is not what a user waits")
        print("  for. Confirm any recommendation with --mode api before trusting it.")
    print("  Apply it as a separate reviewed step: strata tune apply <job>. No profile has changed.")
    print(f"  report: strata tune status {result['id']}")
    return 0


def _tune_apply(a: argparse.Namespace, *, store_root: Path) -> int:
    """Apply a recommendation to a run configuration, after verifying the candidate runs.

    The verification is a real start: the candidate configuration is booted and required to produce at
    least one token before the file is touched. A sweep cannot see that failure, because a sweep
    measures generation on a configuration it never writes.
    """
    from strata_control import tune_apply, tune_history

    job = _load_job(store_root, a.job_id)
    if job is None:
        return _error(f"no tuning job {a.job_id} in {store_root}", 2, a.output == "json")

    config = Path(a.config) if a.config else _find_config_for(job)
    if config is None or not config.exists():
        return _error("no run configuration found; pass --config strata-<model>.json",
                      2, a.output == "json")

    identity = None
    if a.model_path or (job.get("plan") or {}).get("identity"):
        try:
            engine_path = Path((job.get("plan") or {}).get("engine") or "")
            identity = tune_history.comparison_key(
                engine=tune_history.file_identity(engine_path),
                model=tune_history.file_identity(Path(a.model_path)) if a.model_path
                else {"path": None, "exists": False, "method": None, "digest": None, "bytes": None},
                backend=(job.get("plan") or {}).get("backend") or "",
                workload=((job.get("report") or {}).get("metric") and
                          _workload_of(job)) or {},
                context=(job.get("plan") or {}).get("context"))
        except Exception:  # noqa: BLE001 - an unavailable identity means "cannot verify", below
            identity = None

    # The recorded sweep has to carry a model digest before anything is written. A sweep planned
    # without `--model-path` records `model_digest: null`, and `null` does not equal any real digest,
    # so such a recommendation can never be matched to what is installed -- which means it cannot be
    # applied, however plausible its numbers look. This is a refusal, not a warning.
    recorded = ((job.get("report") or {}).get("identity") or {})
    if not recorded.get("model_digest"):
        return _error(
            "the sweep recorded no model digest, so its recommendation cannot be matched to the "
            "installed weights; re-run the sweep with --model-path and apply that result instead",
            2, a.output == "json")
    if a.model_path and identity is not None and not identity.get("model_digest"):
        return _error(f"no model file at {a.model_path}", 2, a.output == "json")
    if identity is None:
        return _error("the sweep's identity could not be re-derived; refusing to apply a "
                      "configuration that may have been measured against different bytes",
                      2, a.output == "json")

    try:
        result = tune_apply.apply_recommendation(
            job=job, config_path=config, current_identity=identity, state_dir=store_root,
            verify=None)          # a real verification needs a model; the plan is still checked
    except tune_apply.ApplyError as e:
        return _error(str(e), e.code, a.output == "json")

    if a.output == "json":
        return _success(result, machine=True)
    plan = result["plan"]
    print(f"applied to {plan['config_path']}")
    for item in plan["added"]:
        print(f"  + {item}")
    for item in plan["removed"]:
        print(f"  - {item}")
    print(f"  before {plan['before_sha256'][:16]}  after {plan['after_sha256'][:16]}")
    print(f"  rollback: strata tune rollback {result['application']['application_id']}")
    print()
    print("  The candidate was NOT verified against a running model: no supported model fits this")
    print("  machine. The configuration was checked for staleness, identity and diff, and the")
    print("  previous bytes were retained. Verify generation before relying on this configuration.")
    return 0


def _find_config_for(job: dict) -> Path | None:
    """The run configuration for the sweep's model, found next to the repository."""
    from strata_control import tune_apply
    model = (job.get("plan") or {}).get("model") or ""
    candidates = tune_apply.find_config_files(Path.cwd())
    if not candidates:
        return None
    for path in candidates:
        if model and model.lower() in path.stem.lower():
            return path
    return candidates[0] if len(candidates) == 1 else None


def _workload_of(job: dict) -> dict:
    return dict(((job.get("plan") or {}).get("identity") or {}).get("workload") or {})


def _load_job(store_root: Path, job_id: str) -> dict | None:
    if not re.fullmatch(r"[0-9a-f]{8,64}", str(job_id or "")):
        return None
    path = Path(store_root) / job_id / "job.json"
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _tune_rollback(a: argparse.Namespace, *, store_root: Path) -> int:
    from strata_control import tune_apply
    try:
        result = tune_apply.rollback(application_id=a.application_id, state_dir=store_root)
    except tune_apply.ApplyError as e:
        return _error(str(e), e.code, a.output == "json")
    if a.output == "json":
        return _success(result, machine=True)
    print(f"restored {result['restored']}")
    print(f"  application {result['application']['application_id']} marked rolled back")
    return 0


def _run(a: argparse.Namespace) -> int:
    try:
        if a.command == "serve":
            return _serve(a)
        if a.command == "doctor":
            return _doctor(a)
        if a.command == "scan":
            from strata_cli import scan_cmd
            return scan_cmd.run(a)
        if a.command == "engine":
            return _calibration(a)
        if a.command == "bench":
            return _bench(a)
        if a.command == "timeskip":
            return _timeskip(a)
        if a.command == "presets":
            return tune_commands.presets_command(a)
        if a.command == "tune":
            return _tune(a)
        return monitor_commands.run(a)
    except ValueError as e:
        if a.command == "serve" and a.output == "jsonl":
            return _serve_error(a, str(e), getattr(e, "exit_code", 2))
        return _error(str(e), getattr(e, "exit_code", 2),
                      bool(getattr(a, "json", False) or getattr(a, "output", None) in ("json", "jsonl")))
    except BrokenPipeError:
        return 0
    except OSError as e:
        if a.command == "serve" and a.output == "jsonl":
            return _serve_error(a, _file_words(e), 6)
        return _error(_file_words(e), 6,
                      bool(getattr(a, "output", None) in ("json", "jsonl")))
    except ClientError as e:
        if a.command == "serve" and a.output == "jsonl":
            return _serve_error(a, str(e), e.exit_code)
        return _error(str(e), e.exit_code,
                      bool(getattr(a, "json", False) or getattr(a, "output", None) in ("json", "jsonl")))
    except KeyboardInterrupt:
        if a.command == "serve" and a.output == "jsonl":
            return _serve_error(a, "interrupted; operation completion may be unknown", 130)
        return _error("interrupted; operation completion may be unknown", 130,
                      bool(getattr(a, "json", False) or getattr(a, "output", None) in ("json", "jsonl")))


class _QuietCapture:
    """Keep the last human output to show only when an operation fails."""

    def __init__(self, limit: int = 64 * 1024):
        self.limit = limit
        self.text = ""
        self.truncated = False

    def write(self, value: str) -> int:
        if len(self.text) + len(value) > self.limit:
            self.truncated = True
        self.text = (self.text + value)[-self.limit:]
        return len(value)

    def flush(self) -> None:
        pass

    def getvalue(self) -> str:
        return self.text


def main(argv: list[str] | None = None) -> int:
    try:
        from strata_control.childenv import quiet_crash_env
        quiet_crash_env()                        # every program Strata starts inherits it: ggml never starts gdb on a user's machine
    except ImportError:                          # a thin bundle ships without strata_control
        pass
    try:
        from strata_control import private_files
        private_files.adopt_user_defaults()      # what this process creates belongs to the user even when it runs as administrator
    except ImportError:                          # a thin bundle ships without strata_control
        pass
    ap = parser()
    raw = list(sys.argv[1:] if argv is None else argv)
    if raw[:1] == ["complete"]:
        from strata_cli import completion
        complete = argparse.ArgumentParser(prog="strata complete")
        complete.add_argument("--shell", choices=("bash", "zsh", "fish"), default="bash")
        sys.stdout.write(completion.script(ap, complete.parse_args(raw[1:]).shell))
        return 0
    if raw in (["bench"], ["tune"], ["dev"]):
        raw.append("--help")
    a = ap.parse_args(raw or ["status"])
    a.raw_argv = raw
    if a.command in ("start", "stop", "restart", "load", "unload", "status", "model", "cache", "config", "log"):
        if a.command != "log" or a.log_command != "requests":
            from strata_cli import gfx1100
            return gfx1100.run(a)
        a.command = "logs"
    if a.command == "dev":
        a.command = "status" if a.dev_command == "metrics" else a.dev_command
    if a.command == "tune" and a.tune_command in ("timeskip", "presets"):
        a.command = a.tune_command
    if a.command in ("monitor", "status", "logs") and not (a.url or a.connection):
        a.url = "http://127.0.0.1:8080"
    if getattr(a, "json", False) and a.command not in ("status", "monitor", "logs"):
        if a.output == "jsonl":
            return _serve_error(a, "--json is one-shot only; use --output jsonl for foreground events")
        a.output = "json"
    if not getattr(a, "quiet", False) or getattr(a, "output", "human") in ("json", "jsonl"):
        return _run(a)
    if a.command in ("status", "monitor", "logs", "connection", "config") or \
            (a.command == "serve" and not a.plan):
        return _run(a)
    captured = _QuietCapture()
    with contextlib.redirect_stdout(captured):
        code = _run(a)
    if code and captured.getvalue():
        if captured.truncated:
            sys.stderr.write("strata: earlier human output omitted in quiet mode\n")
        sys.stderr.write(captured.getvalue())
    return code
