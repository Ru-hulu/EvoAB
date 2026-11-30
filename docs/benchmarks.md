# Benchmarks

How to prepare each environment. Managed deployments use a published,
ready-to-pull simulator image. The R1 Lite simulator is started as a separate
prepared service. Running methods on a prepared environment is in
the [guide](guide.md#run-from-the-command-line); adding a new environment is in
[architecture](architecture.md#extend-evoab).

| `--benchmark` | Kind | Image | Tools | Notes |
|---|---|---|---|---|
| `libero` | Original LIBERO | Public | Motion, policy (StarVLA) | Spatial, Object, Goal, Long, 90 |
| `libero_pro` | LIBERO-PRO suites | Public | Motion, policy (StarVLA) | `_env`, `_object`, `_swap`, `_task`, `_lan` variants |
| `calvin` | CALVIN Panda | Public | Motion, policy (StarVLA) | One task per episode |
| `r1_lite_mujoco` | Galaxea R1 Lite in MuJoCo | Prepared service | Motion | [Start the simulator service](#galaxea-r1-lite-in-mujoco) |
| `NAME` (custom) | Your Gym-style benchmark | Your image | Motion | See [custom benchmarks](#custom-benchmarks) |

## Simulation image recording

Direct and Hybrid archive one camera group at step zero and then about every
400 ms of simulation time. The environment service rounds 400 ms to a whole
number of native steps and uses that stride throughout the episode.

CALVIN uses a stride of 12 steps and the LIBERO family uses 8. Custom
benchmarks set their stride through `control_hz`.

The environment artifact store saves one PNG per available camera in `images/`.
Snapshot manifests in `artifacts/` identify the archived groups by
`sampled_step` and `captured_at`. Fresh camera observations for policy inference
and tools use temporary storage. Rebuild and restart existing environment
services to use this policy.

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

Builds pick package and model mirrors automatically when Hugging Face is
unreachable; set `PIP_INDEX_URL`, `HF_ENDPOINT` and similar variables to
override, or `EVOAB_CONTAINER_BUILD_PROXY=1` to forward the host proxy. An
image archive made with `docker save` can be imported instead of pulling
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

## Galaxea R1 Lite in MuJoCo

The [R1 Lite MuJoCo adapter](../evoab/envs/r1_lite/mujoco_sim.py) serves a
prepared episode for the `r1_lite_mujoco` benchmark. It uses Galaxea's R1 Lite
URDF and meshes, fixes the base and torso, and exposes both six-joint arms,
both grippers, and one RGB scene camera. `stack_blocks` is an EvoAB tabletop
task. Its native outcome requires the red block to rest on the blue block
after release.

The `gripper` capability offers `check_move` when the service advertises pose
path collision checking. It accepts the same arguments and defaults as `move`
and reuses its waypoint generation and native IK solver. The result reports
`safe`, `collision_checked`, the checked `state_version`, and the reason for the
first failure with its arm and zero-based waypoint index when available.
Exhausting `max_steps` before the nominal goal returns `step_budget_exhausted`.

The simulator checks each solved waypoint and samples the joint-space segments
between waypoints, including the first segment from measured state. Samples are
spaced by at most 0.02 rad per arm joint and 2 mm per finger joint. The check
interpolates the gripper goals from the measured openings during the first
segment. A robot contact that penetrates more than 0.1 mm deeper than at the
measured start returns `collision`, with an allowance for the opposing pads of
the same gripper to meet during closure. The check assumes ideal tracking, samples
contacts discretely and holds scene objects at their measured poses. The robot
state and simulation step count stay unchanged. Restart an older simulator
service to expose the tool.

On the remote Linux simulation runner, install Python 3.11 or newer and an
offscreen OpenGL provider. For example, use `libosmesa6` on Debian or Ubuntu.
From the EvoAB checkout, run the following in a dedicated Python environment.

```bash
python -m pip install -e '.[agent]' mujoco==3.3.7
git clone --filter=blob:none --sparse https://github.com/OpenGalaxea/GalaxeaManipSim.git ../GalaxeaManipSim
git -C ../GalaxeaManipSim sparse-checkout set galaxea_sim/assets/r1_lite
git -C ../GalaxeaManipSim checkout --detach abe7f5161eeaa150e6eaffdf443af5df7f23f356
MUJOCO_GL=osmesa python -m evoab.envs.r1_lite.mujoco_sim \
  --native-root ../GalaxeaManipSim --task stack_blocks --seed 0 \
  --run-id r1-lite-seed-0 --output-dir /tmp/r1-lite-seed-0 --port 18790
```

From a second terminal on the runner, connect EvoAB to the prepared episode.
Use a fresh episode ID and output directory for each run.

```bash
evoab run --benchmark r1_lite_mujoco --env-url http://127.0.0.1:18790 \
  --run-id r1-lite-seed-0 --task stack_blocks --recipe tools --model MODEL_PRESET
```

For acceptance, restart a fresh episode with the same seed and compare its
initial joint state and scene image. Send a short joint-position command
through the environment client and verify measured motion and the step
receipt. Then complete a stacking episode and verify the service archives
the RGB observations and reports native `task_success: true`.

## Galaxea R1 Lite hardware

The [R1 Lite hardware adapter](../evoab/embody/r1_lite/adapter.py) uses Galaxea's
ROS 2 Humble pose controller, arm and gripper feedback, and a compressed RGB
camera. In a prepared episode, the EvoAB `move` tool controls arm pose and
supports grasping, releasing, and holding in place. It uses the
SDK's end-effector origin in one fixed control frame. Keep the torso and
chassis fixed. See Galaxea's [motion control interface](https://docs.galaxea-dynamics.com/R1Lite/en/docs/2026/software_interface/r1lite_motion_control/)
and [driver interface](https://docs.galaxea-dynamics.com/R1Lite/en/docs/2026/software_interface/r1lite_driver/).

Run the service on the SDK host. Install EvoAB in its Python 3.11+ environment
and source the ROS 2 Humble and installed Galaxea SDK overlays in the same
shell. The service starts a local child under the SDK's Python 3.10 to use
`rclpy`. Pass `--ros-python` if the sourced SDK uses a different interpreter.
Bring up the official **pose** controller in SDK target-topic mode and make
sure it is the controller for both arms. Verify the robot has one command
source and that the operator can stop it through the hardware controls.

Create a TOML file with the installed `sdk_version` and fixed `frame_id`.
To limit an arm's end-effector position, add `[workspace.left]` or
`[workspace.right]` with both `lower_m` and `upper_m` XYZ arrays in meters
in `frame_id`. Omit the section for each arm that needs no EvoAB XYZ limit.
Before dispatch, the adapter checks each configured arm's measured and target
positions, including the measured position of an arm holding still. The
per-step translation and rotation limits apply to both arms in every configuration.

Set `feedback_frame_id` if the SDK uses a different header label
for that **same** frame, including an empty label when the frame has been
verified separately. Override `scene_topic` if the compressed head RGB
topic differs on the installed SDK. Run a read-only probe first.

The hardware `check_move_feasibility` tool checks arm kinematics. To expose it
during a hardware episode, install MuJoCo in
the EvoAB environment with `uv pip install mujoco==3.3.7` and add the
installed robot's calibrated, expanded URDF to the hardware configuration.
The path is relative to the TOML file unless absolute.

```toml
[kinematics]
urdf = "r1-installed.urdf"
base_link = "sdk_reference_link"
tip_links = { left = "left_sdk_tip", right = "right_sdk_tip" }
```

Use the URDF link aligned with `frame_id` and the two links at the origins
reported by the SDK's end-effector pose topics. Each chain from that base
must contain the six SDK arm joints in feedback order, named
`left_arm_joint1` through `left_arm_joint6` and their right-arm counterparts,
with calibrated joint limits. Model shared mounts as fixed at their measured
deployment pose. The hardware probe checks that forward kinematics agrees with
measured SDK poses to within 5 mm and 0.05 rad. The service repeats that
comparison before each check and rejects a start that drifts by more than
1 mm or 0.01 rad in pose, or 0.01 rad in any arm joint.

The hardware tool accepts the same `move` arguments and reports the first
waypoint where the modeled joints cannot reach the requested pose. It reads
feedback without publishing commands and checks kinematics only. Configured
workspaces, collisions, dynamics, and SDK execution are outside its scope.
The tool is available when the service starts with a verified model.

```bash
python -m evoab.embody.r1_lite.server --hardware-config r1-lite.toml --probe
```

After verifying the measured pose, gripper and RGB feedback and the work
area, an operator can start a supervised episode.

```bash
python -m evoab.embody.r1_lite.server --hardware-config r1-lite.toml --enable-motion \
  --instruction "Your tabletop task" --run-id r1-episode-1 --output-dir runs/r1-episode-1

evoab run --benchmark r1_lite --env-url http://127.0.0.1:18790 \
  --run-id r1-episode-1 --recipe tools --model MODEL_PRESET
```

A successful step receipt confirms publication and fresh measured feedback.
Higher-level motion tools check pose arrival against that feedback. If
publication might have occurred and feedback fails, the service reports
uncertain execution and blocks subsequent motion for the episode. Resolve
that state at the robot before starting a new episode. SDK topics do not give
this adapter per-command acknowledgements or a confirmed stop. The adapter
leaves native task success unknown until an evaluator is provided.
