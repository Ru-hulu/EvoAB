"""Exercise RoboTwin actor and Direct tools through the shared EvoAB executor."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path

from evoab.config import SessionConfig
from evoab.session import assemble_session


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env-url", default="http://127.0.0.1:18783")
    parser.add_argument("--actor-url", default="http://127.0.0.1:8601")
    parser.add_argument("--checkpoint-sha256", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--baseline", action="store_true",
                        help="Run actor-only until the native evaluator or budget stops the episode")
    options = parser.parse_args()
    config = SessionConfig(
        integration="robotwin", env_url=options.env_url,
        action_model_url=options.actor_url, no_sam3=True,
        recipe="agent_policy", recipe_overrides={"execution.return_mode": "immediate"},
        integration_options={"action_model_checkpoint_sha256": options.checkpoint_sha256, "vla_review": False},
    ).resolve()
    config.command = "run"
    config._session_dir = str(options.output.resolve())
    options.output.mkdir(parents=True, exist_ok=False)
    assembly = assemble_session(config)
    session = assembly.integration_session
    episode = session.episode
    try:
        with (assembly.session_dir / "probe_trace.jsonl").open("x") as trace:
            def call(tool, arguments):
                before = episode.state.state_version
                result = assembly.executor.call(tool, arguments)
                if result.job_id is not None:
                    result = assembly.executor.job_result(result.job_id, 300)
                output = result.output.to_dict()
                event = {"tool": tool, "arguments": arguments, "state_before": before,
                         "state_after": episode.state.state_version, "return": output}
                trace.write(json.dumps(event) + "\n")
                trace.flush()
                print(f"{tool}: {before} -> {episode.state.state_version} "
                      f"success={result.output.success} error={result.output.error}", flush=True)
                if not result.output.success or result.output.error:
                    raise RuntimeError(f"{tool} failed: {result.output.error}")
                if episode.state.state_version <= before:
                    raise RuntimeError(f"{tool} did not advance the simulator")

            def actor(steps):
                call("actor_act", {"instruction": episode.instruction, "active_groups": ["left", "right"],
                                  "actions_per_chunk": steps, "max_chunks": 1})

            if options.baseline:
                while not episode.state.ended:
                    actor(50)
            else:
                actor(2)
                call("hold", {"steps": 1})
                actor(2)
        outcome = session.finalize(agent_result=None, error=None)
        result = {"evaluation": "vla_only" if options.baseline else "control_switch_probe",
                  "environment": episode.description.model_dump(mode="json"),
                  "outcome": asdict(outcome)}
        (assembly.session_dir / "probe_result.json").write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result["outcome"]), flush=True)
        print(f"ROBOTWIN_HYBRID_PROBE_OK {assembly.session_dir}", flush=True)
    finally:
        assembly.executor.close()
        if assembly.observation_profile is not None:
            assembly.observation_profile.close()
        session.close()
        assembly.telemetry.close()
        assembly.artifacts.close()


if __name__ == "__main__":
    main()
