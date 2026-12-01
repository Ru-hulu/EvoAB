"""Host a prepared episode behind the shared environment HTTP protocol."""

import json


def serve_episode(factory, args, integration, *, capabilities=("pose", "published_observations")):
    from evoab.records.artifacts.store import ArtifactStore
    from evoab.envs.protocol.contracts import EpisodeInfo
    from evoab.envs.protocol.owner import OwnedAdapter
    from evoab.envs.protocol.routes import build_router
    from evoab.envs.protocol.service import EnvironmentService
    from evoab.servers.hosting import create_app, serve

    output = args.output_dir.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=False)
    (output / "config.json").write_text(json.dumps(vars(args), default=str, indent=2) + "\n")
    adapter = OwnedAdapter(factory)
    artifacts = None
    service = None
    try:
        instruction, metadata = adapter.episode_identity()
        artifacts = ArtifactStore(output / "artifacts")
        info = EpisodeInfo(episode_id=args.run_id, task=instruction, integration=integration,
                           environment=adapter.description, metadata=metadata,
                           capabilities=list(capabilities))
        service = EnvironmentService(adapter, info, artifacts)
        service.initialize()
        serve(create_app(build_router(service)), host=args.host, port=args.port)
    finally:
        if service is not None:
            service.close()
        else:
            try:
                adapter.close()
            finally:
                if artifacts is not None:
                    artifacts.close()
