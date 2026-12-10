"""``evoab models | benchmarks`` commands.

``--json`` prints machine-readable JSON for scripts and agents. API keys are
read from standard input or an environment variable, never from command-line
arguments.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from types import SimpleNamespace
from typing import Any

from evoab.apps.workbench import benchmarks

COMMANDS = ("models", "benchmarks")


def _print_json(value: Any) -> None:
    print(json.dumps(value, indent=2, ensure_ascii=False, default=str))


def _table(rows: list[list[Any]], header: list[str]) -> None:
    cells = [header, *[["—" if c is None else str(c) for c in row] for row in rows]]
    widths = [max(len(row[i]) for row in cells) for i in range(len(header))]
    for index, row in enumerate(cells):
        print("  ".join(cell.ljust(widths[i]) for i, cell in enumerate(row)).rstrip())
        if index == 0:
            print("  ".join("-" * w for w in widths))


def _read_key(args) -> str | None:
    if getattr(args, "key_env", None):
        key = os.environ.get(args.key_env)
        if not key:
            sys.exit(f"environment variable {args.key_env} is empty")
        return key
    if getattr(args, "key_stdin", False):
        return sys.stdin.readline().strip()
    return None


def _models(args) -> None:
    from evoab.agent.models import catalog

    action = args.action or "list"
    if action == "list":
        data = catalog.settings()
        if args.json:
            _print_json(data)
            return
        print("presets (use as --model):")
        _table([[p["name"], p.get("resolved_provider") or p["provider"], p["model"], p.get("reasoning_effort") or "-",
                 p.get("max_tokens"), p.get("context_window_tokens")] for p in data["presets"]],
               ["PRESET", "PROVIDER", "MODEL", "EFFORT", "MAX_OUT", "CONTEXT"])
        print("\nproviders:")
        _table([[p["name"], p.get("label"), p.get("api_base") or p.get("default_api_base") or "(built-in)",
                 ",".join((p.get("api") or {}).get("supported_apis") or p.get("request_apis") or [])]
                for p in data["providers"] if p.get("configured")], ["KEY", "NAME", "API BASE", "APIS"])
        return
    if action == "catalog":
        result = catalog.provider_models(args.provider, args.refresh)
        if args.json:
            _print_json(result)
        else:
            for row in result.get("models") or []:
                print(row.get("id") if isinstance(row, dict) else row)
        return
    if action in ("add-provider", "set-provider"):
        fields = {"name": args.name, "api_base": args.base_url, "thinking_style": args.reasoning_format}
        if args.apis:
            apis = args.apis.split(",")
            fields["api"] = {"supportedApis": apis, "preferredApi": args.preferred_api or apis[0]}
        if key := _read_key(args):
            fields["api_key"] = key
        if action == "add-provider":
            result = catalog.save_provider(fields)
        else:
            fields.pop("name")
            result = catalog.save_provider({k: v for k, v in fields.items() if v is not None}, existing=args.name)
    elif action == "remove-provider":
        result = catalog.delete_provider(args.name)
    elif action in ("add-preset", "edit-preset"):
        fields = {"name": args.new_name if action == "edit-preset" else args.name, "provider": args.provider,
                  "model": args.model, "reasoning_effort": args.effort, "max_tokens": args.max_tokens,
                  "context_window_tokens": args.context, "temperature": args.temperature}
        fields = {k: v for k, v in fields.items() if v is not None}
        result = catalog.save_preset(fields, existing=args.name if action == "edit-preset" else None)
    elif action == "remove-preset":
        result = catalog.delete_preset(args.name)
    if args.json:
        _print_json(result)
    else:
        print("saved")


def _target(benchmark: str | None) -> tuple[str | None, str]:
    if not benchmark:
        return None, "default"
    from evoab.envs import resolve_benchmark
    integration, manifest = resolve_benchmark(benchmark)
    return integration, manifest or "default"


def _dimension(task: dict) -> str:
    dimension = (task.get("category") or "—").replace("_", "-")
    return f"{dimension} ({task['variant']})" if task.get("variant") else dimension


def _clip(text: str, width: int) -> str:
    return text if len(text) <= width else text[: width - 1] + "…"


def _task_count(integration: str, profile: str) -> str:
    tasks = benchmarks.tasks_for(integration, profile)
    if not tasks:
        return "—"
    suites = benchmarks.suite_overview(integration, tasks)
    return f"{len(tasks)} ({len(suites)} suites)" if suites else str(len(tasks))


def _benchmarks(args) -> None:
    if args.action == "list":
        items = benchmarks.overview()
        if args.json:
            _print_json(items)
            return
        rows = []
        for b in items:
            entries = ([(p["profile"], [p]) for p in b["profiles"]] if b["integration"] == "custom"
                       else [(b["integration"], b["profiles"])])
            for name, profiles in entries:
                ready = next((p for p in profiles if p["status"] == "ready"), None)
                rows.append([name, b["title"], _task_count(*_target(name)) if ready else "—",
                             "image pulled" if ready else "no image"])
        _table(rows, ["BENCHMARK", "TITLE", "TASKS", "STATUS"])
        print("\nTasks of a benchmark:  evoab benchmarks tasks BENCHMARK")
    elif args.action == "tasks":
        _tasks(args)
    elif args.action == "previews":
        _previews(args.benchmark)
    elif args.action == "check":
        result = benchmarks.system_check()
        if args.json:
            _print_json(result)
            return
        for check in result["checks"]:
            print(f"{'ok ' if check['ok'] else 'NO '} {check['key']:<15} {check['detail']}" + (f"\n      fix: {check['fix']}" if check["fix"] else ""))


def _tasks(args) -> None:
    integration, profile = _target(args.benchmark)
    tasks = benchmarks.tasks_for(integration, profile)
    if not tasks:
        raise ValueError(f"{args.benchmark} has no tasks yet; pull its image first: evoab images pull {args.benchmark}")
    suites = benchmarks.suite_overview(integration, tasks)
    if args.suite:
        if args.suite not in {s["suite"] for s in suites}:
            known = ", ".join(s["suite"] for s in suites) or "none (this benchmark has no suites)"
            raise ValueError(f"{args.benchmark} has no suite {args.suite!r}; suites: {known}")
        tasks = [t for t in tasks if benchmarks.suite_of(t["task"]) == args.suite]
    elif suites and not args.all:
        if args.json:
            _print_json(suites)
            return
        _table([[s["suite"], s["tasks"], "/".join(map(str, s["max_steps"])) or "—", s["summary"] or "—"]
                for s in suites], ["SUITE", "TASKS", "MAX_STEPS", "WHAT IT TESTS"])
        print(f"\nTasks of one suite:  evoab benchmarks tasks {args.benchmark} --suite {suites[0]['suite']}")
        print(f"All {len(tasks)} tasks:       evoab benchmarks tasks {args.benchmark} --all")
        return
    if args.json:
        _print_json(tasks)
        return
    embodiments = {t.get("embodiment") for t in tasks}
    dimensions = any(t.get("category") for t in tasks)
    if len(embodiments) == 1 and None not in embodiments:
        print(f"Robot: {embodiments.pop()}")
        embodiments = set()
    _table([[t["task"], *([_dimension(t)] if dimensions else []), *([t.get("embodiment")] if embodiments else []),
             t.get("max_steps") or "—", _clip(t.get("instruction") or "—", 70)] for t in tasks],
           ["TASK", *(["DIMENSION"] if dimensions else []), *(["ROBOT"] if embodiments else []),
            "MAX_STEPS", "INSTRUCTION"])
    print(f"\nRun one:  evoab run --benchmark {args.benchmark} --task {tasks[0]['task']} --model PRESET")


def _previews(benchmark: str) -> None:
    from evoab.envs import apply_target
    from evoab.envs.docker.config import adapter_for
    from evoab.envs.docker.runtime import read_runtime
    args = SimpleNamespace(benchmark=benchmark, task=None, command="images", cache_dir=None)
    apply_target(args)
    adapter = adapter_for(args)
    download = getattr(adapter, "prepare_previews", None)
    if download is None:
        raise ValueError(f"{benchmark} has no expert previews")
    download(read_runtime(args, adapter.recipe(args)))
    print(f"{benchmark}: expert previews downloaded")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="evoab", allow_abbrev=False)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--json", action="store_true", help="Print the machine-readable payload")
    sub = parser.add_subparsers(dest="command", required=True)

    models = sub.add_parser("models", parents=[common], help="Model providers and presets (default: list)")
    models.set_defaults(handler=_models)
    mo = models.add_subparsers(dest="action")
    p = mo.add_parser("list", parents=[common], help="Presets and configured providers")
    p.set_defaults(handler=_models)
    p = mo.add_parser("catalog", parents=[common], help="Models a provider offers")
    p.add_argument("provider")
    p.add_argument("--refresh", action="store_true")
    p.set_defaults(handler=_models)
    for name, help_text in (("add-provider", "Add an OpenAI-compatible or Anthropic-compatible provider"),
                            ("set-provider", "Change a provider (also sets keys of built-in providers)")):
        p = mo.add_parser(name, parents=[common], help=help_text)
        p.add_argument("name", help="Display name (add-provider) or provider key (set-provider)")
        p.add_argument("--base-url", required=name == "add-provider")
        p.add_argument("--apis", help="Supported request APIs, e.g. chat_completions,responses or anthropic_messages")
        p.add_argument("--preferred-api")
        p.add_argument("--reasoning-format", choices=("thinking_type", "enable_thinking", "reasoning_split"))
        key = p.add_mutually_exclusive_group()
        key.add_argument("--key-stdin", action="store_true", help="Read the API key from the first line of standard input")
        key.add_argument("--key-env", metavar="VAR", help="Read the API key from this environment variable")
        p.set_defaults(handler=_models)
    p = mo.add_parser("remove-provider", parents=[common])
    p.add_argument("name")
    p.set_defaults(handler=_models)
    for name in ("add-preset", "edit-preset"):
        p = mo.add_parser(name, parents=[common], help="Create or change a model preset")
        p.add_argument("name")
        if name == "edit-preset":
            p.add_argument("--new-name")
        p.add_argument("--provider", required=name == "add-preset")
        p.add_argument("--model", required=name == "add-preset")
        p.add_argument("--effort")
        p.add_argument("--max-tokens", type=int)
        p.add_argument("--context", type=int, help="Context window tokens")
        p.add_argument("--temperature", type=float)
        p.set_defaults(handler=_models)
    p = mo.add_parser("remove-preset", parents=[common])
    p.add_argument("name")
    p.set_defaults(handler=_models)

    bm = sub.add_parser("benchmarks", help="Benchmarks and their tasks (images: evoab images)").add_subparsers(
        dest="action", required=True)
    p = bm.add_parser("list", parents=[common], help="Benchmarks and whether their image is pulled")
    p.set_defaults(handler=_benchmarks)
    p = bm.add_parser("tasks", parents=[common],
                      help="A benchmark's suites, or its task IDs (--suite NAME, --all) from the pulled image")
    p.add_argument("benchmark")
    choice = p.add_mutually_exclusive_group()
    choice.add_argument("--suite", help="Tasks of this suite, e.g. libero_spatial")
    choice.add_argument("--all", action="store_true", help="Every task, without the suite overview")
    p.set_defaults(handler=_benchmarks)
    p = bm.add_parser("previews", parents=[common], help="Download optional expert preview videos (LIBERO-PRO)")
    p.add_argument("benchmark")
    p.set_defaults(handler=_benchmarks)
    p = bm.add_parser("check", parents=[common], help="Check Docker, GPU containers, disk and model presets for deployment")
    p.set_defaults(handler=_benchmarks)
    return parser


def main(argv: list[str]) -> int:
    from evoab.agent.models import catalog

    args = build_parser().parse_args(argv)
    try:
        args.handler(args)
    except (catalog.CatalogError, ValueError, RuntimeError) as error:
        print(f"evoab {args.command}: {error}", file=sys.stderr)
        return 2
    return 0
