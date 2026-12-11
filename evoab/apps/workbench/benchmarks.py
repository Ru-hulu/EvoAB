"""Benchmark registry, prepared Docker image inspection and task catalogs."""

from __future__ import annotations

import ast
import json
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import yaml

from evoab import __version__
from evoab.envs.catalog import REGISTRY
from evoab.envs.docker.config import adapter_for
from evoab.envs.docker.runtime import cache_root, runtime_root


_BY_INTEGRATION = {info.integration: info for info in REGISTRY}


def _split_task_target(integration: str, profile: str, task: str) -> tuple[str | None, str]:
    info = _BY_INTEGRATION.get(integration)
    if not info or not info.task_selector:
        raise ValueError(f"{integration} has no task selector")
    if info.task_selector == "suite/task":
        suite, name = task.split("/", 1)
        return suite, name
    return (profile if info.task_selector == "profile" else None), task


def _spec(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    try:
        parsed = ast.literal_eval(str(value))
    except (ValueError, SyntaxError):
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _task_metadata(path: str) -> dict[str, Any]:
    """Description and metadata from a task's ``task.md`` YAML front matter."""
    try:
        text = (Path(path) / "task.md").read_text(encoding="utf-8")
    except OSError:
        return {}
    if not text.startswith("---"):
        first = next((line.strip().lstrip("# ") for line in text.splitlines() if line.strip()), "")
        return {"description": first}
    try:
        front = yaml.safe_load(text.split("---", 2)[1]) or {}
    except (yaml.YAMLError, IndexError):
        return {}
    meta = front.get("metadata") or {}
    return {
        "description": (front.get("task") or {}).get("description", ""),
        "suite": meta.get("suite"),
        "category": meta.get("category"),
        "difficulty": meta.get("difficulty"),
        "source": meta.get("source_benchmark"),
    }


def _embodiment(spec: dict[str, Any]) -> str:
    robots = spec.get("robots")
    if isinstance(robots, (list, tuple)):
        return " + ".join(str(r) for r in robots)
    if robots:
        return str(robots)
    for key in ("embodiment", "robot"):
        if spec.get(key):
            return str(spec[key])
    return ""


@dataclass(frozen=True)
class PreparedRuntime:
    integration: str
    profile: str
    root: Path
    prepared_at: float
    package_version: str
    tasks: dict[str, dict[str, Any]]
    validation: dict[str, Any]
    python: str
    recipe_digest: str
    native_root: Path | None
    container: dict[str, Any] | None = None


_parsed: dict[Path, tuple[tuple[int, int, int, int], PreparedRuntime | None]] = {}


def prepared_runtimes(root: Path | None = None) -> list[PreparedRuntime]:
    """Runtimes prepared by ``evoab images pull``; parsed once per runtime.json change."""
    root = root or cache_root()
    runtimes = []
    for record in sorted(root.glob("*/*/runtime.json")):
        stat = record.stat()
        fingerprint = (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns)
        cached = _parsed.get(record)
        if cached is None or cached[0] != fingerprint:
            cached = (fingerprint, _parse_runtime(record))
            _parsed[record] = cached
        runtime = cached[1]
        if runtime is None or not runtime.container:
            continue
        if runtime.container.get("imported_image") and not runtime.validation.get("launch_verified"):
            continue
        if _BY_INTEGRATION[runtime.integration].task_selector:
            args = SimpleNamespace(integration=runtime.integration, runtime_profile=runtime.profile, cache_dir=root)
            try:
                recipe = adapter_for(args).recipe(args)
            except (FileNotFoundError, ValueError):
                continue
            from evoab.envs.docker.container import adapter_spec
            try:
                spec = adapter_spec(args, adapter_for(args))
            except ValueError:
                continue
            expected_root = runtime_root(args, recipe)
            local = runtime.container.get("recipe_digest") == spec.digest
            if (runtime.root.resolve() != expected_root.resolve() or runtime.recipe_digest != recipe.digest
                    or runtime.package_version != __version__ or not local):
                continue
        runtimes.append(runtime)
    return runtimes


def _integration_task_metadata(integration: str, task: str, native_root: str | None = None) -> dict[str, Any]:
    try:
        from evoab.envs import load_integration
        describe = getattr(load_integration(integration), "task_metadata", None)
        if describe is None:
            return {}
        return describe(task, native_root) if native_root else describe(task)
    except Exception:  # noqa: BLE001 - a catalog without extra facts still lists its tasks.
        return {}


def _parse_runtime(record: Path) -> PreparedRuntime | None:
    known = sorted((b.integration for b in REGISTRY), key=len, reverse=True)
    try:
        data = json.loads(record.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    name = str(data.get("name", record.parent.parent.name))
    integration = next((k for k in known if name == k or name.startswith(k + "-")), None)
    if integration is None:
        return None
    profile = name[len(integration) + 1:] or "default"
    payload = data.get("data") or {}
    selector = _BY_INTEGRATION[integration].task_selector
    from evoab.envs.docker.config import RECORD_SCHEMA
    if selector and (data.get("schema_version") != RECORD_SCHEMA or name != record.parent.parent.name
                     or Path(data.get("root") or ".").resolve() != record.parent.resolve()):
        return None
    tasks = {}
    for task_id, entry in (payload.get("tasks") or {}).items():
        if selector == "suite/task" and "/" not in task_id:
            continue
        spec = _spec(entry.get("spec"))
        meta = _task_metadata(entry["path"]) if entry.get("path") else {}
        scenario = spec.get("scenario") if isinstance(spec.get("scenario"), dict) else {}
        tasks[task_id] = {
            "task": task_id,
            "suite": str(meta.get("suite") or spec.get("backend") or "default"),
            "backend": spec.get("backend"),
            "instruction": scenario.get("goal") or meta.get("description") or scenario.get("title") or "",
            "category": meta.get("category"),
            "difficulty": meta.get("difficulty"),
            "source": meta.get("source"),
            "embodiment": _embodiment(spec),
            "max_steps": spec.get("max_steps"),
        }
        if selector:
            runtime_profile, task_name = _split_task_target(integration, profile, task_id)
            tasks[task_id].update(runtime_profile=runtime_profile, native_task=task_name)
        facts = _integration_task_metadata(integration, task_id, payload.get("native_root"))
        tasks[task_id].update({key: value for key, value in facts.items()
                               if value is not None or key not in tasks[task_id]})
    try:
        validation = json.loads((record.parent / "validation.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        validation = {}
    return PreparedRuntime(integration, profile, record.parent, record.stat().st_mtime,
                           str(data.get("package_version", "")), tasks, validation, str(data.get("python") or "."),
                           str(data.get("recipe_digest", "")), Path(payload["native_root"]) if payload.get("native_root") else None,
                           payload.get("container"))


def preferred_runtimes() -> dict[tuple[str, str], PreparedRuntime]:
    """One runtime per (integration, profile)."""
    result: dict[tuple[str, str], PreparedRuntime] = {}
    for runtime in prepared_runtimes():
        result.setdefault((runtime.integration, runtime.profile), runtime)
    return result


def container_info(integration: str) -> dict[str, Any] | None:
    """The integration's container recipe metadata, or None."""
    from evoab.envs.docker.container import spec_for
    try:
        spec = spec_for(integration)
    except ValueError:
        return None
    if spec is None:
        return None
    return {"source": "image" if spec.image else "build", "image": spec.image, "dockerfile": spec.dockerfile,
            "gpu": spec.gpu, "license": spec.license, "docker": shutil.which("docker") is not None}


def overview() -> list[dict[str, Any]]:
    """Every registered benchmark with the status of each runtime profile."""
    prepared = preferred_runtimes()
    items = []
    for info in REGISTRY:
        if info.integration == "custom":
            items += _custom_items(prepared)
            continue
        container = container_info(info.integration)
        profiles = info.profiles or ("default",)
        entries = []
        for profile in profiles:
            runtime = prepared.get((info.integration, profile))
            if runtime is None and profile == "default":
                runtime = next((r for (i, _), r in prepared.items() if i == info.integration), None)
            status = "ready" if runtime is not None else ("not_prepared" if container is not None else info.setup)
            suites: dict[str, int] = {}
            for task in (runtime.tasks.values() if runtime else ()):
                suites[task["suite"]] = suites.get(task["suite"], 0) + 1
            entries.append({
                "profile": profile,
                "status": status,
                "task_count": len(runtime.tasks) if runtime else 0,
                "suites": suites,
                "prepared_at": runtime.prepared_at if runtime else None,
                "package_version": runtime.package_version if runtime else None,
                "image": (runtime.container or {}).get("image") if runtime else None,
            })
        items.append({
            "container": container,
            "deploy": "container" if container else None,
            "integration": info.integration,
            "title": info.title,
            "simulator": info.simulator,
            "embodiment": info.embodiment,
            "setup": info.setup,
            "description": info.description,
            "requirements": info.requirements,
            "profiles": entries,
        })
    return items


def _custom_items(prepared: dict) -> list[dict[str, Any]]:
    """One entry per registered custom benchmark (runtime profile = benchmark name)."""
    from evoab.envs.custom import manifest as manifests
    items = []
    for name in manifests.registered():
        try:
            manifest = manifests.load(name)
        except ValueError as error:
            items.append({"integration": "custom", "title": name, "simulator": "", "embodiment": "",
                          "setup": "custom", "description": f"Invalid manifest: {error}", "requirements": "", "profiles": []})
            continue
        runtime = prepared.get(("custom", name))
        status = "ready" if runtime is not None else "not_prepared"
        items.append({
            "integration": "custom", "title": manifest.title, "simulator": manifest.simulator,
            "embodiment": manifest.embodiment, "setup": "custom", "description": manifest.description,
            "requirements": f"{manifest.make} · {manifest.image}", "name": name,
            "profiles": [{"profile": name, "status": status, "task_count": len(runtime.tasks) if runtime else 0,
                          "suites": {name: len(runtime.tasks)} if runtime else {},
                          "prepared_at": runtime.prepared_at if runtime else None,
                          "package_version": runtime.package_version if runtime else None,
                          "image": (runtime.container or {}).get("image") if runtime else None}],
        })
    return items


def _shown_runtime(integration: str, profile: str, prepared: dict) -> PreparedRuntime | None:
    runtime = prepared.get((integration, profile))
    if runtime is None and profile == "default":
        runtime = next((entry for (name, _), entry in prepared.items() if name == integration), None)
    return runtime


def _recorded_images(root: Path) -> list[tuple[str, str]]:
    """(deployment, image) for every other runtime record naming a Docker image."""
    target = Path(root).resolve()
    found = []
    for record in sorted(cache_root().glob("*/*/runtime.json")):
        if record.parent.resolve() == target:
            continue
        try:
            data = json.loads(record.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        payload = data.get("data") if isinstance(data, dict) else None
        deployment = (payload or {}).get("container") if isinstance(payload, dict) else None
        image = deployment.get("image") if isinstance(deployment, dict) else None
        if image:
            found.append((record.parent.parent.name, str(image)))
    return found


def uninstall(integration: str, profile: str = "default", *, timeout: float = 5.0) -> dict[str, Any]:
    """Remove one Docker deployment's image and records; keep runs, assets and caches."""
    from evoab.envs.docker import container as runtime_images

    info = _BY_INTEGRATION.get(integration)
    if info is None or info.integration == "custom":
        raise ValueError(f"unknown benchmark {integration!r}")
    if container_info(integration) is None:
        raise ValueError(f"{integration} has no Docker recipe to uninstall")
    if profile not in (info.profiles or ("default",)):
        raise ValueError(f"unknown profile {profile!r} for {integration}")
    runtime = _shown_runtime(integration, profile, preferred_runtimes())
    if runtime is None:
        raise ValueError(f"{integration}/{profile} is not deployed")
    if not runtime.root.resolve().is_relative_to(cache_root().resolve()):
        raise ValueError("The recorded runtime is outside the EvoAB cache; not uninstalling it")
    try:
        result = runtime_images.uninstall_runtime(runtime.root, integration,
                                                  others=_recorded_images(runtime.root), timeout=timeout)
    except TimeoutError as error:
        raise ValueError(f"{integration} is being prepared; wait for deployment to finish") from error
    remaining = _shown_runtime(integration, profile, preferred_runtimes())
    return {**result, "integration": integration, "profile": profile, "runtime_profile": runtime.profile,
            "remaining": {"profile": remaining.profile} if remaining else None}


def tasks_for(integration: str, profile: str) -> list[dict[str, Any]]:
    runtime = preferred_runtimes().get((integration, profile))
    if runtime is not None:
        return sorted(runtime.tasks.values(), key=lambda t: (t["suite"], t["task"]))
    return []


def suite_of(task_id: str) -> str | None:
    """The suite a task ID names (``SUITE/TASK``), or None for a benchmark without suites."""
    suite, separator, _ = task_id.rpartition("/")
    return suite if separator and suite else None


def declared_suites(integration: str) -> dict[str, str]:
    """Suite name -> summary, in the order the benchmark declares them; {} when it declares none."""
    try:
        from evoab.envs import load_integration
        spec = load_integration(integration).get_integration_spec()
        return {suite.name: suite.summary for suite in spec.suites}
    except Exception:  # noqa: BLE001 - suites still group by task ID without descriptions.
        return {}


def suite_overview(integration: str, tasks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """One row per suite present in the task catalog; [] when the benchmark has no suites."""
    groups: dict[str, list[dict[str, Any]]] = {}
    for task in tasks:
        suite = suite_of(task["task"])
        if suite is None:
            return []
        groups.setdefault(suite, []).append(task)
    declared = declared_suites(integration)
    order = [name for name in declared if name in groups] + sorted(set(groups) - set(declared))
    return [{"suite": name, "tasks": len(groups[name]), "summary": declared.get(name, ""),
             "max_steps": sorted({t["max_steps"] for t in groups[name] if t.get("max_steps")})}
            for name in order]


def system_check() -> dict[str, Any]:
    """Check local Docker, GPU containers, disk space, OpenAI runtime and build network."""
    import importlib.util
    import os
    from evoab.envs.docker.network import resolve_build_network

    checks = []

    def add(key, ok, detail, fix=""):
        checks.append({"key": key, "ok": bool(ok), "detail": detail, "fix": "" if ok else fix})

    docker = shutil.which("docker")
    add("docker", docker, docker or "docker not found", "Install Docker Engine (docs.docker.com/engine/install).")
    info = None
    if docker:
        result = subprocess.run([docker, "info", "--format", "{{json .Runtimes}}"], capture_output=True, text=True,
                                timeout=30)
        info = result.stdout if result.returncode == 0 else None
        add("docker_access", info is not None, "Docker daemon reachable" if info else (result.stderr.strip()[-200:]),
            "Add this user to the docker group (sudo usermod -aG docker $USER), then log in again.")
    toolkit = shutil.which("nvidia-ctk") or shutil.which("nvidia-container-runtime")
    add("gpu_containers", toolkit and info and "nvidia" in info,
        "NVIDIA Container Toolkit configured" if toolkit and info and "nvidia" in info else "GPU containers unavailable",
        "Install nvidia-container-toolkit, run sudo nvidia-ctk runtime configure --runtime=docker, restart Docker.")
    free = shutil.disk_usage(Path.home()).free / 2**30
    add("disk", free >= 120, f"{free:.0f} GiB free", "Free at least 120 GiB (images and assets).")
    has_openai = importlib.util.find_spec("openai") is not None
    add("agent_runtime", has_openai, "openai SDK installed" if has_openai else "openai SDK not installed",
        "pip install 'evoab[agent]'")
    has_endpoint = bool(
        os.environ.get("EVOAB_API_KEY")
        or os.environ.get("OPENAI_API_KEY")
        or os.environ.get("EVOAB_BASE_URL")
        or os.environ.get("OPENAI_BASE_URL")
    )
    add("model_credentials", has_endpoint,
        "API key or base URL configured" if has_endpoint else "no OPENAI_API_KEY / EVOAB_BASE_URL set",
        "Set OPENAI_API_KEY (or EVOAB_API_KEY / EVOAB_BASE_URL) in the environment.")
    try:
        network = resolve_build_network()
        add("network", True, network.label)
    except ValueError as error:
        add("network", False, str(error), "Set EVOAB_CONTAINER_BUILD_PROXY to '0' or '1', or unset it.")
    return {"ok": all(c["ok"] for c in checks), "checks": checks}
