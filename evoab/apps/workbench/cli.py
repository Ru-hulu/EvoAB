"""``evoab runs | methods | models | benchmarks | usage | settings | studio`` commands.

Each command calls the same :class:`Workbench` method as the matching Studio
page. ``--json`` prints the exact payload the Studio API returns, for scripts
and other agents. API keys are read from standard input or an environment
variable, never from command-line arguments.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

COMMANDS = ("runs", "methods", "models", "benchmarks", "usage", "settings", "studio")


def _print_json(value: Any) -> None:
    print(json.dumps(value, indent=2, ensure_ascii=False, default=str))


def _table(rows: list[list[Any]], header: list[str]) -> None:
    cells = [header, *[["—" if c is None else str(c) for c in row] for row in rows]]
    widths = [max(len(row[i]) for row in cells) for i in range(len(header))]
    for index, row in enumerate(cells):
        print("  ".join(cell.ljust(widths[i]) for i, cell in enumerate(row)).rstrip())
        if index == 0:
            print("  ".join("-" * w for w in widths))


def _when(epoch: float | None) -> str:
    return time.strftime("%Y-%m-%d %H:%M", time.localtime(epoch)) if epoch else "—"


def _tokens(n: int | None) -> str:
    if not n:
        return "0"
    return f"{n / 1e6:.2f}M" if n >= 1e6 else f"{n / 1e3:.1f}k" if n >= 1e3 else str(n)


def _tool_time(call: dict) -> str:
    duration = call.get("duration_s")
    elapsed = f"{duration:.2f}s" if duration is not None else "—"
    wait = call.get("queue_wait_s")
    return f"{elapsed} (queue {wait:.2f}s)" if wait is not None else elapsed


# -- runs -----------------------------------------------------------------------


def _runs_list(bench, args) -> None:
    runs = bench.runs()
    if args.status:
        runs = [r for r in runs if r["status"] == args.status]
    runs = runs[: args.limit] if args.limit else runs
    if args.json:
        _print_json(runs)
        return
    _table([[f"#{r['short_id']}", r["status"], (r.get("task") or "").split("/")[-1][:48], r.get("benchmark"),
             r.get("model"), r.get("attempt"), r.get("environment_steps"), f"{r.get('elapsed_s') or 0:.0f}s",
             _tokens(r["usage"].get("total_tokens")), _when(r.get("started_at"))] for r in runs],
           ["ID", "STATUS", "TASK", "SUITE", "MODEL", "N", "STEPS", "TIME", "TOKENS", "STARTED"])


def _runs_show(bench, args) -> None:
    run = bench.find_run(args.run)
    if args.json:
        _print_json(run)
        return
    for key in ("short_id", "id", "directory", "launch_id", "status", "integration", "benchmark", "task", "method", "provider",
                "model", "reasoning_effort", "attempt", "environment_steps", "max_steps", "elapsed_s", "error",
                "agent_message"):
        if run.get(key) not in (None, ""):
            print(f"{key:18} {run[key]}")
    print(f"{'started':18} {_when(run.get('started_at'))}")
    usage = run.get("usage") or {}
    cache_bits = [f"{_tokens(usage.get('cached_input_tokens'))} cached"]
    if usage.get("cache_write_tokens"):
        cache_bits.append(f"{_tokens(usage.get('cache_write_tokens'))} cache_write")
    reasoning = f", {_tokens(usage.get('reasoning_tokens'))} reasoning" if usage.get("reasoning_tokens") else ""
    estimated = f" ({_tokens(usage.get('estimated_tokens'))} est)" if usage.get("estimated_tokens") else ""
    print(f"{'usage':18} {usage.get('requests', 0)} requests, {_tokens(usage.get('input_tokens'))} in "
          f"({', '.join(cache_bits)}), {_tokens(usage.get('output_tokens'))} out"
          f"{reasoning}, {_tokens(usage.get('total_tokens'))} total{estimated}")
    if run.get("usage_complete") is False:
        print("Provider usage is incomplete because some ledger data could not be recorded or read.")
    elif run.get("usage_recorded") is False:
        print("No provider call ledger was recorded for this run.")
    by_phase = run.get("usage_by_phase") or {}
    if len(by_phase) > 1 or "compaction" in by_phase:
        parts = [f"{k}={_tokens(v.get('total_tokens'))} ({v.get('requests', 0)} req)" for k, v in by_phase.items()]
        print(f"{'usage_by_phase':18} {', '.join(parts)}")
    by_role = run.get("usage_by_role") or {}
    if len(by_role) > 1:
        parts = [f"{k}={_tokens(v.get('total_tokens'))} ({v.get('requests', 0)} req)" for k, v in by_role.items()]
        print(f"{'usage_by_role':18} {', '.join(parts)}")
    by_model = run.get("usage_by_model") or {}
    if by_model:
        parts = [f"{model}={_tokens(usage['total_tokens'])} ({usage['requests']} req)" for model, usage in by_model.items()]
        print(f"{'usage_by_model':18} {', '.join(parts)}")
    timing = run.get("timing") or {}
    if timing:
        print(f"{'timing':18} llm {timing.get('llm_s', 0):.1f}s, tools {timing.get('tools_s', 0):.1f}s, "
              f"queue {timing.get('queue_wait_s', 0):.2f}s "
              f"(startup {timing.get('startup_s', 0):.1f}s, finalize {timing.get('finalize_s', 0):.1f}s)")
        if timing.get("llm_by_model"):
            durations = (f"{model}={duration:.2f}s" for model, duration in timing["llm_by_model"].items())
            print(f"{'model_timing':18} {', '.join(durations)}")
        tools_by_name = timing.get("tools_by_name") or {}
        if tools_by_name:
            top = [f"{k} {_tool_time(v)} ({v['calls']}x)" for k, v in list(tools_by_name.items())[:5]]
            print(f"{'tools_timing':18} {', '.join(top)}")
            if timing.get("tool_timing_complete") is False:
                print("Tool and queue totals include only the measured intervals.")


def _runs_trace(bench, args) -> None:
    run = bench.find_run(args.run)
    if not run.get("id"):
        sys.exit(f"run #{run['short_id']} has no run directory yet")
    if args.round is not None:
        _print_json(bench.round(run["id"], args.round - 1))
        return
    trace = bench.trace(run["id"])
    if args.json:
        _print_json(trace)
        return
    if trace.get("kind") == "direct":
        from evoab.apps.workbench.direct_trace import summary_lines
        print("\n".join(summary_lines(trace)))
        for line in (trace.get("ending") or {}).get("chain", []):
            print("  " + line)
        return
    t0 = trace["t0"] or 0
    clock = lambda t: f"+{int((t or t0) - t0) // 60:02d}:{int((t or t0) - t0) % 60:02d}"  # noqa: E731
    for stage in trace["stages"]:
        print(f"{clock(stage.get('at'))}  [code]     {stage['title']}")
    calls = {c["call_id"]: c for c in trace["calls"]}
    for r in trace["rounds"]:
        u = r["usage"]
        rt = r.get("timing") or {}
        split = f" (llm {rt['llm_s']:.1f}s, tool {rt['tool_s']:.1f}s)" if "llm_s" in rt else ""
        cw = f", cw {_tokens(u['cache_write'])}" if u.get("cache_write") else ""
        rs = f", rsn {_tokens(u['reasoning'])}" if u.get("reasoning") else ""
        usage_text = (f"in {_tokens(u['input'])} (cached {_tokens(u['cached'])}{cw})  out {_tokens(u['output'])}{rs}"
                      if r.get("usage_complete") is not False else "usage incomplete")
        print(f"{clock(r['started_at'])}  [round {r['index'] + 1:>3}] {r['trigger']['kind']:<18} "
              f"{r['duration_s'] or 0:6.1f}s{split}  {usage_text}")
        for item in r["output"]:
            if item["type"] == "message" and item.get("text"):
                print(f"           say: {item['text'][:160]!r}")
        for call_id in r["calls"]:
            call = calls[call_id]
            used = f"→ round {call['used_in_round'] + 1}" if call.get("used_in_round") is not None else "→ unused"
            facts = call.get("robot") or {}
            effect = (f" steps {facts['native_steps']}" + (f" stop={facts['stop_reason']}" if facts.get("stop_reason") else "")
                      if facts.get("native_steps") is not None else "")
            print(f"           call {call['name']} [{call['executor']}] {_tool_time(call)}{effect} {used}")
            for nested in call["nested"]:
                facts = nested.get("robot") or {}
                steps = f" steps {facts['native_steps']}" if facts.get("native_steps") is not None else ""
                print(f"             └ {nested['name']} {_tool_time(nested)}{steps}")
    if trace.get("ending"):
        print("ending:")
        for line in trace["ending"]["chain"]:
            print(f"  - {line}")


def _models(bench, args) -> None:
    action = args.action or "list"
    if action == "list":
        data = bench.model_settings()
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
        result = bench.provider_models(args.provider, args.refresh)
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
            result = bench.save_provider(fields)
        else:
            fields.pop("name")
            result = bench.save_provider({k: v for k, v in fields.items() if v is not None}, existing=args.name)
    elif action == "remove-provider":
        result = bench.delete_provider(args.name)
    elif action in ("add-preset", "edit-preset"):
        fields = {"name": args.new_name if action == "edit-preset" else args.name, "provider": args.provider,
                  "model": args.model, "reasoning_effort": args.effort, "max_tokens": args.max_tokens,
                  "context_window_tokens": args.context, "temperature": args.temperature}
        fields = {k: v for k, v in fields.items() if v is not None}
        result = bench.save_preset(fields, existing=args.name if action == "edit-preset" else None)
    elif action == "remove-preset":
        result = bench.delete_preset(args.name)
    if args.json:
        _print_json(result)
    else:
        print("saved")


def _target(benchmark: str | None) -> tuple[str | None, str]:
    """(integration, Studio profile) for a benchmark name; a custom benchmark is its own profile."""
    if not benchmark:
        return None, "default"
    from evoab.envs import resolve_benchmark
    integration, manifest = resolve_benchmark(benchmark)
    return integration, manifest or "default"


def _runs_launch(bench, args) -> None:
    from evoab.apps.workbench.launcher import preferred_choice

    args.integration, profile = _target(args.benchmark)

    settings = bench.settings()
    method, agent = args.method, args.agent
    if method is None:
        method, saved_agent = preferred_choice(args.integration, settings.get("default_method"),
                                               settings.get("default_agent"))
        agent = agent or saved_agent
    params = {}
    for text in args.set or ():
        name, sep, value = text.partition("=")
        if not sep:
            sys.exit(f"--set expects PATH=VALUE, got {text!r}")
        params[name] = value
    payload = {
        "integration": args.integration,
        "profile": profile,
        "task": args.task,
        "model": args.model or settings.get("default_model"),
        "reasoning_effort": args.effort or settings.get("default_effort") or "low",
        "method": method,
    }
    if agent is not None:
        payload["agent"] = agent
    if args.instruction is not None:
        payload["instruction"] = args.instruction
    if args.verifier_model is not None:
        payload["verifier_model"] = args.verifier_model
    if params:
        payload["params"] = params
    result = bench.launch(payload)
    if args.json:
        _print_json(result)
    else:
        print(f"launched #{result['short_id']} (launch {result['launch_id']}); follow with: evoab runs show {result['short_id']}")


# -- methods ------------------------------------------------------------------


def _methods(bench, args) -> None:
    action = getattr(args, "action", None) or "list"
    from evoab.cli import selected_integration
    args.integration = selected_integration(args)
    if action == "list":
        items = bench.methods(args.integration)
        if args.json:
            _print_json(items)
            return
        _table([[m["id"], "+".join(m["act"]), len(m["roles"]), m["label"], m["file"]] for m in items],
               ["ID", "ACT", "ROLES", "LABEL", "RECIPE"])
    elif action == "components":
        catalog = bench.components(args.integration)
        if args.json:
            _print_json(catalog)
            return
        for slot, items in catalog.items():
            print(f"{slot}:")
            for item in items:
                tools = f" [{', '.join(item['tools'])}]" if item.get("tools") else ""
                print(f"  {item['id']:20} {item['label']}{tools}")
    elif action == "validate":
        from evoab.recipe.compiler import compile_recipe
        from evoab.recipe.methods import get_method
        from evoab.envs import load_integration
        method = get_method(args.recipe)
        compiled = compile_recipe(method.recipe, load_integration(args.integration).get_integration_spec(),
                                  base_dir=method.root)
        for name, role in compiled.roles.items():
            print(f"{name:12} {'+'.join(role.act):18}"
                  + (f" delegates={', '.join(role.role.delegates)}" if role.role.delegates else ""))
        print(f"{method.id}: valid for {args.benchmark or args.integration}")


def _runs_stop(bench, args) -> None:
    run = bench.find_run(args.run)
    if not run.get("launch_id"):
        sys.exit("only runs started from Studio or `evoab runs launch` can be stopped here")
    result = bench.stop(run["launch_id"])
    _print_json(result) if args.json else print(f"stop requested for #{run['short_id']}")


def _runs_log(bench, args) -> None:
    run = bench.find_run(args.run)
    if not run.get("launch_id"):
        sys.exit("this run has no launcher log")
    print(bench.log(run["launch_id"], args.lines))


# -- keys -----------------------------------------------------------------------


def _read_key(args) -> str | None:
    if getattr(args, "key_env", None):
        key = os.environ.get(args.key_env)
        if not key:
            sys.exit(f"environment variable {args.key_env} is empty")
        return key
    if getattr(args, "key_stdin", False):
        return sys.stdin.readline().strip()
    return None


# -- benchmarks, usage, settings --------------------------------------------------


def _dimension(task: dict) -> str:
    dimension = (task.get("category") or "—").replace("_", "-")
    return f"{dimension} ({task['variant']})" if task.get("variant") else dimension


def _clip(text: str, width: int) -> str:
    return text if len(text) <= width else text[: width - 1] + "…"


def _task_count(bench, integration: str, profile: str) -> str:
    """'130 (5 suites)', '34', or '—' when the benchmark's image is not pulled."""
    tasks = bench.tasks(integration, profile)
    if not tasks:
        return "—"
    suites = bench.suites(integration, profile)
    return f"{len(tasks)} ({len(suites)} suites)" if suites else str(len(tasks))


def _benchmarks(bench, args) -> None:
    if args.action == "list":
        items = bench.benchmarks()
        if args.json:
            _print_json(items)
            return
        rows = []
        for b in items:
            # One row per registered custom benchmark; a benchmark is ready when its image is pulled.
            entries = ([(p["profile"], [p]) for p in b["profiles"]] if b["integration"] == "custom"
                       else [(b["integration"], b["profiles"])])
            for name, profiles in entries:
                ready = next((p for p in profiles if p["status"] == "ready"), None)
                rows.append([name, b["title"], _task_count(bench, *_target(name)) if ready else "—",
                             "image pulled" if ready else "no image"])
        _table(rows, ["BENCHMARK", "TITLE", "TASKS", "STATUS"])
        print("\nTasks of a benchmark:  evoab benchmarks tasks BENCHMARK")
    elif args.action == "tasks":
        _tasks(bench, args)
    elif args.action == "previews":
        _previews(args.benchmark)
    elif args.action == "check":
        result = bench.system_check()
        if args.json:
            _print_json(result)
            return
        for check in result["checks"]:
            print(f"{'ok ' if check['ok'] else 'NO '} {check['key']:<15} {check['detail']}" + (f"\n      fix: {check['fix']}" if check["fix"] else ""))


def _tasks(bench, args) -> None:
    """Suites first for a benchmark that has them; tasks of one suite (--suite) or all (--all)."""
    integration, profile = _target(args.benchmark)
    tasks = bench.tasks(integration, profile)
    if not tasks:
        raise ValueError(f"{args.benchmark} has no tasks yet; pull its image first: evoab images pull {args.benchmark}")
    suites = bench.suites(integration, profile)
    from evoab.apps.workbench.benchmarks import suite_of
    if args.suite:
        if args.suite not in {s["suite"] for s in suites}:
            known = ", ".join(s["suite"] for s in suites) or "none (this benchmark has no suites)"
            raise ValueError(f"{args.benchmark} has no suite {args.suite!r}; suites: {known}")
        tasks = [t for t in tasks if suite_of(t["task"]) == args.suite]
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
    print(f"\nRun one:  evoab run --benchmark {args.benchmark} --task {tasks[0]['task']} --recipe action --model PRESET")


def _previews(benchmark: str) -> None:
    """Download a benchmark's optional expert preview videos (Studio shows them beside tasks)."""
    from types import SimpleNamespace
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


def _usage(bench, args) -> None:
    data = {"calls": bench.model_usage(), "runs": bench.usage()}
    if args.json:
        _print_json(data)
        return
    calls = data["calls"]
    print(f"model calls, last 30 days: {calls.get('requests_30d', 0)} requests, "
          f"{_tokens(calls.get('total_tokens_30d'))} tokens ({calls.get('failed_requests_30d', 0)} failed)")
    _table([[row["provider"], row["model"], row["requests"], _tokens(row["input_tokens"]),
             _tokens(row["cache_read_tokens"]), _tokens(row["output_tokens"])] for row in calls.get("providers_30d", [])],
           ["PROVIDER", "MODEL", "REQUESTS", "IN", "CACHED", "OUT"])
    print("\nby run:")
    _table([[row["key"], row.get("runs"), row.get("success"), row.get("requests"), _tokens(row.get("input_tokens")),
             _tokens(row.get("cached_input_tokens")), _tokens(row.get("output_tokens")),
             _tokens(row.get("reasoning_tokens")), _tokens(row.get("total_tokens"))]
            for row in data["runs"]["by_model"]],
           ["MODEL", "RUNS", "OK", "REQUESTS", "IN", "CACHED", "OUT", "REASONING", "TOTAL"])


def _settings(bench, args) -> None:
    if args.action == "set":
        _print_json(bench.update_settings({args.key: args.value or None}))
    else:
        _print_json(bench.config() if args.json else bench.settings())


# -- parser -----------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="evoab", allow_abbrev=False)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--runs-root", type=Path, default=None, help="Run directory (default: $EVOAB_RUNS_ROOT or ~/evoab-runs)")
    common.add_argument("--json", action="store_true", help="Print the machine-readable payload")
    sub = parser.add_subparsers(dest="command", required=True)

    runs = sub.add_parser("runs", help="List, launch, inspect and stop runs").add_subparsers(dest="action", required=True)
    p = runs.add_parser("list", parents=[common], help="List runs, newest first")
    p.add_argument("--status", choices=("running", "starting", "success", "unverified", "failure", "error", "interrupted", "failed"))
    p.add_argument("--limit", type=int, default=0)
    p.set_defaults(handler=_runs_list)
    for name, handler, help_text in (("show", _runs_show, "Summary of one run"),
                                     ("stop", _runs_stop, "Stop a running run"),
                                     ("log", _runs_log, "Launcher log of a run")):
        p = runs.add_parser(name, parents=[common], help=help_text)
        p.add_argument("run", help="Short ID (e.g. 721e018e), run directory name or launch ID")
        if name == "log":
            p.add_argument("--lines", type=int, default=200)
        p.set_defaults(handler=handler)
    p = runs.add_parser("trace", parents=[common], help="Step-by-step account of a run (rounds, tool calls, ending)")
    p.add_argument("run")
    p.add_argument("--round", type=int, help="Full input and output of round N (1-based), as JSON")
    p.set_defaults(handler=_runs_trace)
    p = runs.add_parser("launch", parents=[common], help="Start a run in the background (same as Studio)")
    p.add_argument("--benchmark", required=True, help="libero, libero_pro, calvin or a registered custom benchmark")
    p.add_argument("--task", required=True, help="Task ID as listed by `evoab benchmarks tasks`, e.g. libero_object/pick_up_...")
    p.add_argument("--instruction", help="Override the benchmark task's default instruction")
    p.add_argument("--verifier-model", help="EvoAB model preset for post-run VLM verification (auto-enabled on custom instructions)")
    p.add_argument("--model", help="Model preset (default: the last one launched)")
    p.add_argument("--effort", help="Reasoning effort (default: settings.default_effort or low)")
    p.add_argument("--method", help="Method id from `evoab methods list` (default: the last one launched)")
    p.add_argument("--agent", help="Override the method's entry agent runtime (for example native or codex)")
    p.add_argument("--set", action="append", default=[], metavar="PATH=VALUE",
                   help="Override a recipe value by dotted path, e.g. --set 'roles.main.action.horizon=[16,32]'")
    p.set_defaults(handler=_runs_launch)

    from evoab.cli import add_target_arguments
    me = sub.add_parser("methods", help="The method library and its components").add_subparsers(dest="action")
    p = me.add_parser("list", parents=[common], help="Methods and how they act")
    add_target_arguments(p)
    p.set_defaults(handler=_methods)
    p = me.add_parser("components", parents=[common], help="Building blocks a recipe can name")
    add_target_arguments(p)
    p.set_defaults(handler=_methods)
    p = me.add_parser("validate", parents=[common], help="Compile a method id or recipe file against a benchmark")
    p.add_argument("recipe")
    add_target_arguments(p, required=True)
    p.set_defaults(handler=_methods)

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
    p = sub.add_parser("usage", parents=[common], help="Recorded model calls and token usage by run")
    p.set_defaults(handler=_usage)

    st = sub.add_parser("settings", help="Show or change Studio defaults").add_subparsers(dest="action")
    p = st.add_parser("show", parents=[common])
    p.set_defaults(handler=_settings)
    p = st.add_parser("set", parents=[common])
    p.add_argument("key")
    p.add_argument("value", nargs="?")
    p.set_defaults(handler=_settings)
    return parser


def main(argv: list[str]) -> int:
    if argv and argv[0] == "studio":
        from evoab.apps.studio.server import main as studio_main
        studio_main(argv[1:])
        return 0
    from evoab.apps.workbench import Workbench, WorkbenchError

    args = build_parser().parse_args(argv)
    if args.command == "settings" and not getattr(args, "action", None):
        args.action, args.json, args.runs_root, args.handler = "show", False, None, _settings
    if args.command == "methods" and not getattr(args, "action", None):
        args.action, args.json, args.runs_root, args.handler = "list", False, None, _methods
        args.benchmark = args.robot = args.backend = None
    bench = Workbench(args.runs_root)
    try:
        args.handler(bench, args)
    except (WorkbenchError, ValueError) as error:
        print(f"evoab {args.command}: {error}", file=sys.stderr)
        return 2
    return 0
