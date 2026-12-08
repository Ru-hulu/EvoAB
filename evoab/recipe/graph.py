"""Project a recipe onto nodes and edges for display (Studio graph view, docs).

The graph has two layers. The assembly layer shows, for every role, its brain,
ways of acting (``act``), context and capabilities, all wired to the body (the environment). The
loop layer shows delegation edges between roles and the episode sequence.
Run traces annotate nodes with call counts (``annotate_with_trace``).
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

from evoab.agent.context import TOOL_CONTEXT
from evoab.recipe.schema import Loop, Recipe, Role


def recipe_graph(recipe: Recipe) -> dict[str, Any]:
    return _graph(recipe.id, recipe.roles, recipe.loop, TOOL_CONTEXT)


def recorded_graph(record: dict, run_dir: Path) -> dict[str, Any]:
    """Display an archived run using its recorded roles and actual entry schemas."""
    document = record["recipe"]
    roles = {name: Role.model_validate({key: value for key, value in data.items() if key in Role.model_fields})
             for name, data in document["roles"].items()}
    loop = Loop.model_validate(document["loop"])
    graph = _graph(document["id"], roles, loop, record.get("agent_context", "identity"))
    path = run_dir / "tools.json"
    if path.is_file():
        schemas = json.loads(path.read_text(encoding="utf-8"))
        names = [schema["name"] for schema in schemas]
        for node in graph["nodes"]:
            if node["id"] == f"{loop.entry}:tools":
                node["detail"] = ", ".join(names)
        for name in names:
            if name.startswith("delegate_") and name.removeprefix("delegate_") in roles:
                _delegation_edge(graph["edges"], loop.entry, name.removeprefix("delegate_"))
    return annotate_with_trace(graph, run_dir)


def _delegation_edge(edges, source, target):
    edge = {"from": f"{source}:channel", "to": f"role:{target}", "kind": "delegates"}
    if edge not in edges:
        edges.append(edge)


def _graph(recipe_id: str, roles: dict[str, Role], loop: Loop, agent_context: str) -> dict[str, Any]:
    nodes: list[dict] = []
    edges: list[dict] = []

    def node(id_: str, kind: str, label: str, **extra):
        nodes.append({"id": id_, "kind": kind, "label": label, **extra})
        return id_

    body = node("body", "body", "Environment", detail="Simulation benchmark in Docker")
    for name, role in roles.items():
        role_id = node(f"role:{name}", "role", name, entry=name == loop.entry,
                       detail=role.description)
        brain = role.brain
        label = "model" if role.stateless else "agent"
        edges.append({"from": node(f"{name}:brain", "brain", label,
                                   detail=" · ".join(filter(None, [brain.model_preset or brain.model, brain.reasoning_effort]))),
                      "to": role_id, "kind": "drives"})
        channel_detail = ""
        if role.action is not None:
            channel_detail = f"{role.action.representation}, {role.action.horizon[0]}–{role.action.horizon[1]} rows"
            if role.stateless:
                channel_detail += f", history {role.action.history[0]}:{role.action.history[1]}"
        # The "channel" node shows the role's ways of acting, e.g. "tools+action".
        channel = node(f"{name}:channel", "channel", "+".join(role.act), detail=channel_detail, act=list(role.act))
        edges.append({"from": role_id, "to": channel, "kind": "acts through"})
        context = "stateless_window" if role.stateless else agent_context
        edges.append({"from": node(f"{name}:context", "context", context), "to": role_id, "kind": "context"})
        if "action" in role.act:
            edges.append({"from": channel, "to": body, "kind": "action chunks"})
        for target in role.delegates:
            _delegation_edge(edges, name, target)
        if not role.stateless:
            cap = node(f"{name}:tools", "capability", "Episode tools",
                       detail="All tools registered by the connected episode")
            edges.append({"from": channel, "to": cap, "kind": "calls"})
            edges.append({"from": cap, "to": body, "kind": "operates"})
    episodes = loop.episodes
    if episodes.repeat > 1 or episodes.carry:
        sequence = node("loop", "loop", f"{episodes.repeat} episodes",
                    detail=f"carry {', '.join(episodes.carry) or 'nothing'} (keep: {episodes.keep})")
        edges.append({"from": sequence, "to": f"role:{loop.entry}", "kind": "repeats"})
    return {"recipe": recipe_id, "nodes": nodes, "edges": edges}


def annotate_with_trace(graph: dict[str, Any], run_dir: Path) -> dict[str, Any]:
    """Count executed tool calls per capability from a run's trajectory (read-only)."""
    tools = Counter()
    role_calls = Counter()
    trajectory = Path(run_dir) / "trajectory.jsonl"
    if trajectory.is_file():
        for line in trajectory.read_text(encoding="utf-8", errors="replace").splitlines():
            try:
                event = json.loads(line)
            except ValueError:
                continue
            if event.get("type") == "ToolExecution" and event.get("phase") == "started" and event.get("tool_name"):
                name = event["tool_name"]
                tools[name] += 1
                role_calls[event.get("role") or "", name] += 1

    for role, name in role_calls:
        if role and name.startswith("delegate_"):
            _delegation_edge(graph["edges"], role, name.removeprefix("delegate_"))
    episode_calls = [name for name in tools if not name.startswith("delegate_")]
    agents = sum(item["kind"] == "capability" for item in graph["nodes"])
    for item in graph["nodes"]:
        if item["kind"] == "role" and not item.get("entry"):
            item["calls"] = tools.get(f"delegate_{item['label']}", 0)
        if item["kind"] == "capability":
            role = item["id"].split(":", 1)[0]
            ambiguous = agents > 1 and any(role_calls["", name] for name in episode_calls)
            item["calls"] = None if ambiguous else sum(role_calls[role, name] + role_calls["", name]
                                                       for name in episode_calls)
    graph["tool_calls"] = tools
    return graph
