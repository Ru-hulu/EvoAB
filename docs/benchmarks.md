# Benchmarks

How to prepare each environment. Managed deployments use a published,
ready-to-pull simulator image. For R1 Lite simulation and hardware, see
[Connect a robot](guide.md#connect-a-robot). Running methods on a prepared environment is in
the [guide](guide.md#run-from-the-command-line); adding a new environment is in
[architecture](architecture.md#extend-evoab).

| `--benchmark` | Kind | Image | Tools | Notes |
|---|---|---|---|---|
| `libero` | Original LIBERO | Public | Motion, policy (StarVLA) | Spatial, Object, Goal, Long, 90 |
| `libero_pro` | LIBERO-PRO suites | Public | Motion, policy (StarVLA) | `_env`, `_object`, `_swap`, `_task`, `_lan` variants |
| `calvin` | CALVIN Panda | Public | Motion, policy (StarVLA) | One task per episode |
| `NAME` (custom) | Your Gym-style benchmark | Your image | Motion | See [custom benchmarks](#custom-benchmarks) |

## Simulation image recording

Direct and Hybrid archive one camera group at step zero and then about every
400 ms of simulation time. The environment service rounds 400 ms to a whole
number of native steps and uses that stride throughout the episode.

CALVIN uses a stride of 12 steps and the LIBERO family uses 8. Custom
benchmarks set their stride through `control_hz`.

The environment artifact store saves one PNG per available camera in `images/`
and snapshot manifests in `artifacts/` under the environment's output directory
(`environment/images/` and `environment/artifacts/` inside a managed run
directory). The manifests identify the archived groups by `sampled_step` and
`captured_at`. Fresh camera observations for policy inference and tools use
temporary storage. Rebuild and restart existing environment services to use this
policy.

## Benchmark images

Benchmark simulators run in Docker, one image per benchmark (every LIBERO suite
shares one image). `evoab images pull BENCHMARK` pulls the published upstream
image (pinned by digest), adds a small local layer with EvoAB's Python
dependencies and records the image and the tasks it ships under `~/.cache/evoab`
(or `--cache-dir`). Each command does one thing:

| Command | What it does |
|---|---|
| `evoab images pull BENCHMARK` | Pull (or `--archive` import, or build) the image, add EvoAB's dependency layer, record its tasks |
| `evoab images check BENCHMARK` | Start one task's environment from the pulled image once, then stop it (GPU, rendering, assets) |
| `evoab images list` | Benchmark images on this machine and their task counts |
| `evoab images rm BENCHMARK` | Remove one benchmark's image and record; runs stay |
| `evoab benchmarks tasks BENCHMARK` | Its suites with task counts and what each tests; `--suite NAME` lists that suite's task IDs (e.g. `libero_spatial/pick_up_the_black_bowl_…`), `--all` every task. A benchmark without suites lists its tasks directly |

Each launch then starts one container with
host networking, the run directory mounted at the same path and EvoAB's own code
mounted read-only from the host, and removes it afterwards. Nothing is hosted by
EvoAB.

**Images and code are separate.** An image holds the simulator, the benchmark at
a pinned revision and EvoAB's dependencies, never EvoAB's code, and its tag is
derived from exactly those inputs (`evoab/<name>:env-<hash>`). Updating or
editing EvoAB needs no new pull; `images pull` rebuilds only when a benchmark's recipe or
EvoAB's dependencies change, and otherwise reuses the image. LIBERO, LIBERO-PRO
and CALVIN use AllenAI's published images
([vla-evaluation-harness](https://github.com/allenai/vla-evaluation-harness)).

Benchmark containers need the NVIDIA Container Toolkit. Studio: 设置 → 评测集 →
部署, or:

```bash
evoab benchmarks check                       # Docker, GPU containers, disk, model presets
evoab images pull libero
evoab benchmarks tasks libero --suite libero_spatial
evoab run --benchmark libero --task libero_spatial/TASK …   # starts the container, runs, stops it
```

Image builds (`evoab images pull`, Studio, and the SDK) share one build-network
resolver: reachable unauthenticated HTTP(S) host proxies are verified per protocol
and forwarded automatically, stale or unreachable proxies are ignored, and
package/model mirrors (Tsinghua and `hf-mirror.com`) are injected automatically
when direct access to Hugging Face fails. Set `PIP_INDEX_URL`, `HF_ENDPOINT` and similar variables to override mirrors, or
set `EVOAB_CONTAINER_BUILD_PROXY=0` to disable host proxy forwarding. Setting
`EVOAB_CONTAINER_BUILD_PROXY=1` forwards the full host proxy URLs as
`docker build --build-arg` values, including any embedded credentials (visible
in the host process list and potentially in image metadata). An image archive made with `docker save` can be imported instead of pulling
(`evoab images pull BENCHMARK --archive FILE`, or Studio). `evoab images rm` (Studio: 卸载) removes a Docker deployment.
LIBERO-PRO's optional expert preview videos are downloaded separately with
`evoab benchmarks previews libero_pro`. `--wheel`
bakes a matching `evoab-runtime` release into the image instead of mounting the
running package, for pinned, reproducible evaluation images.

`evoab deploy env --benchmark calvin --task open_drawer --gpu 0` runs one
environment container in the foreground for runs that connect with
`--env-url`. `deploy env` takes `--no-depth` itself; `evoab run` takes it from
the recipe's `inputs`. Each environment
service serves one prepared episode.

**Policy and perception services are yours to run.** Docker holds benchmark
environments only. A policy (VLA/WAM actor) or SAM3 server runs wherever you
serve models, and EvoAB is its client: methods with the policy tool pass
`--action-model-url` and `--action-model-checkpoint-sha256`; methods that
enable scene segmentation pass `--sam3-url`. EvoAB's own servers speak these
protocols and can be started in any Python environment that has the model's
dependencies:

```bash
python -m evoab.servers.actor.server --config ACTOR.toml        # backends: starvla_calvin, starvla_libero
python -m evoab.servers.perception.server --checkpoint sam3.pt --port 18762
```

Services bind localhost and have no internet-facing authentication: run them on
trusted machines.

## LIBERO, LIBERO-PRO

Two separate images; stock LIBERO and its fork never share an interpreter. Each
image serves all of its suites: a task ID is `SUITE/TASK`, as
`evoab benchmarks tasks libero` lists it.

- **LIBERO**: public image; suites Spatial, Object, Goal, Long (`libero_10`) and
  `libero_90`, with official starting states selected by `--init-state-index`.
- **LIBERO-PRO**: public image of the pinned
  [LIBERO-PRO](https://github.com/Zxy-MLlab/LIBERO-PRO). The four base suites and
  their `_env`, `_object`, `_swap`, `_task`, `_lan` variants are admitted;
  initial states must exist for the exact task.

```bash
evoab run --benchmark libero_pro \
  --task libero_object/pick_up_the_cream_cheese_and_place_it_in_the_basket --recipe action --model my-model
```

LIBERO and LIBERO-PRO can use `actor_act` with RoboScope's `starvla_libero_policy.py`
and `StarVLA/Qwen2.5-VL-OFT-LIBERO-4in1`. Prepare the checkpoint with the
RoboScope LIBERO configuration and start its policy socket. Run
`python -m evoab.servers.actor.server --config ACTOR.toml` with the RoboScope
SDK available. Use the same actor configuration fields as [CALVIN](#calvin)
with `backend = "starvla_libero"`.

```bash
evoab run --benchmark libero --env-url http://127.0.0.1:18801 \
  --recipe examples/recipes/policy.yaml --model MODEL_PRESET \
  --set 'roles.main.capabilities=[scene, hybrid, episode]' \
  --action-model-url http://127.0.0.1:8601 \
  --action-model-checkpoint-sha256 CHECKPOINT_SHA256
```

The binding uses `active_groups=["arm"]` and delivers the agent-view and wrist
images in the benchmark's training orientation. Each prediction is a chunk of
native relative OSC actions. Use the policy recipe's default capabilities for
mixed control. Initial state index and hash are recorded by the native service.
For LIBERO-PRO, select `--benchmark libero_pro`. The task ID names the exact
suite (`--task libero_spatial_lan/TASK`) and `--init-state-index` selects the
official starting state. The episode instruction comes from the selected
BDDL problem, including language variants.

## CALVIN

Public image with the pinned `calvin` and `calvin_env` revisions; Studio runs
scene D with the native scene reset and 360 steps, one task per episode.

For controlled comparisons, start the same prepared CALVIN environment with
`--initial-state CASE.npz` in place of `--scene-reset`. The service records the
reset hash and continues to score the outcome with the native task oracle.

The CALVIN StarVLA bridge was validated with RoboScope's StarVLA runtime and
the `Simplicissimus-S/StarVLA-QwenGR00T_Qwen2.5-VL-3B-Instruct-Action_calvin_D_D`
checkpoint. Start a fresh StarVLA policy socket, then run
`python -m evoab.servers.actor.server --config ACTOR.toml` in a runtime that
has the RoboScope SDK on its Python path. The bridge checks the checkpoint
hash and loads the CALVIN D-to-D policy on that socket.

```toml
backend = "starvla_calvin"
socket_path = "/path/to/starvla.sock"
checkpoint = "/path/to/the/prepared/checkpoint.pt"
checkpoint_sha256 = "<checkpoint SHA-256>"
```

For an Agent trial with only `actor_act` available for motion:

```bash
evoab run --benchmark calvin --task open_drawer \
  --recipe examples/recipes/policy.yaml --model MY_PRESET \
  --set 'roles.main.capabilities=[scene, hybrid, episode]' \
  --action-model-url http://127.0.0.1:8601 \
  --action-model-checkpoint-sha256 CHECKPOINT_SHA256
```

When delegating a CALVIN subtask, use `active_groups=["arm"]`. The binding
sends the original static and wrist RGB and native robot state. It executes
the policy's relative actions through CALVIN's controller, using one full
model chunk by default. Use the policy recipe's default capabilities to enable
both `actor_act` and the motion tools. The CALVIN binding runs without a chunk
reviewer.

Each benchmark package's `SOURCE.md` pins the sources, assets and weights it was
validated with.

## OpenArm capsule clearance probe

The standalone probe in `scripts/validation/openarm_capsules/` reads the
existing OpenArm Gazebo instance's `/robot_description` and `/joint_states`.
It fits capsules to the URDF collision geometry and reports the closest pair
of links across the arms, their surface clearance, and the requested margin.
Run the probe from an EvoAB checkout. It publishes no commands.

Run it on the Gazebo host or inside its ROS 2 container with the same ROS
domain and sourced ROS and workspace setup. The interpreter needs
`rclpy`, the ROS message packages, NumPy, SciPy, and trimesh, and must be
able to resolve the URDF mesh paths.

```bash
python3 -m scripts.validation.openarm_capsules.gazebo_probe --margin-mm 10
```

To check a sampled path from the measured posture, pass `--goal goals.json`
with a JSON object mapping arm joint names to targets in radians or metres.
The margin is chosen by the caller. Capsules conservatively enclose the
modeled meshes, so they may overlap before the meshes touch. The check
covers inter-arm link pairs at the sampled poses, with links in the same
fixed assembly excluded. Obstacles, carried objects, same-arm collisions,
and the volume swept between samples are outside its scope.

OpenArm's `check_move_feasibility` checks sampled same-arm clearance after
each IK solution. It uses fixed capsules fitted to the pinned OpenArm 2.0
collision meshes and checks the active arm's mounting link, moving links,
and gripper body. Adjacent links and three close-neighbour pairs with
overlapping home-pose envelopes are excluded (base–link2, link1–link3,
link5–gripper body). The guard samples a joint-space segment at intervals of
at most 0.05 rad in any joint. A `self_collision` failure identifies the
link pair, signed clearance in metres, and fraction of the waypoint segment.
The guard omits scenery, the other arm, finger links, and carried objects.
It uses the nominal joint path and commands no motion.

Run the geometry and pose-path regressions with
`python3 -m unittest discover -s scripts/validation/openarm_capsules` from
an EvoAB checkout with the pinned RuboClaw OpenArm IK package on
`PYTHONPATH`. The tests do not require Gazebo.

## Custom benchmarks

Bring your own simulator as a Docker image, Harbor-style: EvoAB adds its
dependencies on top, mounts its code and starts one container per episode. Register a TOML manifest in
`~/.config/evoab/benchmarks/NAME.toml` naming the image (local or pullable, with
a Python ≥ 3.10 that has pip), the interpreter inside it, a `make(task_id, seed)`
function returning a Gym-style environment, its tasks, and how to read
observations, write actions and detect success
([schema](../evoab/envs/custom/manifest.py)). `path` and `mounts` name
host directories mounted at the same paths; `gpu = true` requests the GPU.

```bash
evoab images pull NAME
evoab run --benchmark NAME --task TASK …
```

## RoboDojo training

Run the training worker on the host that provides the RoboDojo simulation
runtime. Install the training extra on that host and prepare an RLSetting using
[EnvironmentSettingCode](agent_skills/environment-setting-code/SKILL.md).

The `training.adapter` field refers to a trusted Python file relative to the
RLSetting. Its `make_environment(setting)` creates one isolated RoboDojo
simulator and returns the `RoboDojoBinding` from
[`evoab.servers.training.rollout`](../evoab/servers/training/rollout.py).

- Declare Box observation and action spaces and a finite episode step limit.
- `restore(scene, sample, snapshot, seed)` applies the layout and recorded
  boundary, verifies the restored robot and object state, and returns the
  measured observation and confirmed `EvaluationStart`. Terminal samples with
  no snapshot must be reproducible from their declared numeric state and layout.
- `signals(stage)` evaluates the entry, success and failure predicates and
  supplies a dense reward when configured. Returning `reward=None` uses the
  default sparse reward. `step(action)` returns the observation and the native
  terminated and truncated flags. `close()` releases the simulator.

For an agent recipe on a custom benchmark, select `rl_sop` with
`options.settings_root` pointing to the directory of prepared settings.
`options.python` can select a separate interpreter on the training host. For a
dedicated training workflow, `evoab rl-sop taskname_subname_RLSetting.json`
starts the same job without a robot episode deadline or an LLM connection.
When using an agent recipe, set its episode timeout long enough to include the
training job.

The tool accepts `rl_setting_path` and an optional `stop_success_rate` in
`(0, 1]`, default `0.95`. The LOOP reports progress every five minutes and
publishes terminal results when the worker exits. The worker allows five hours
for the run, including audit and evaluation, and up to thirty minutes for each
training block. An evaluation episode times out when it reaches the adapter's
step limit. These episodes count in the success-rate denominator.

Twenty percent of the layouts are held out consistently across stages. Evaluation
uses their fixed snapshots and seeds and measures success from each stage to
the end of the subtask. The output directory contains the worker log, a progress
JSON, and, after passing, `policy.zip` and `taskname_subname.json` with the entry
condition, example start state, policy I/O, and evaluation results.
