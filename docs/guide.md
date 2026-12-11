# Guide

Install EvoAB, connect models, and run, compose and inspect methods. How it is
built and extended is in [architecture](architecture.md); preparing each
simulator is in [benchmarks](benchmarks.md).

## Install

Use Linux with Python 3.11 (3.12 works for the CLI), [uv](https://docs.astral.sh/uv/) and Docker to run a benchmark.
Methods that use a policy or SAM3 connect to a service you run separately. macOS can view runs and drive remote
environments.

```bash
git clone https://github.com/Elvin-yk/EvoAB.git ~/evoab && cd ~/evoab
uv venv -p 3.11 && source .venv/bin/activate
uv pip install -e '.[agent]'
evoab doctor
```

Install uv with `curl -LsSf https://astral.sh/uv/install.sh | sh`; `uv venv -p 3.11`
downloads Python 3.11 when the machine lacks it. The environment has no `pip`:
install into it with `uv pip`, since a bare `pip` reaches another Python.

If cloning fails, run `gh auth login` and `gh repo clone Elvin-yk/EvoAB ~/evoab`.
Extras add harness-side dependencies only (`agent` is required; `benchmarks`,
`dev`); benchmark images and model checkpoints are prepared separately
([benchmarks](benchmarks.md)).

**Docker**: Docker Engine and the user in the `docker` group, plus the NVIDIA
Container Toolkit (`sudo nvidia-ctk runtime configure --runtime=docker`, then
restart Docker). Allow about 60 GiB of disk for the benchmark images.
`evoab benchmarks check` reports anything missing.

**Networks.** If proxy variables break HTTPS to PyPI, install without them
(`env -u https_proxy -u http_proxy …`); in mainland China set
`UV_DEFAULT_INDEX=https://pypi.tuna.tsinghua.edu.cn/simple`, which
`evoab images pull` also forwards into image builds. Start Studio with
`env -u all_proxy -u ALL_PROXY` when `all_proxy` is a SOCKS proxy.

**Coding agents installing EvoAB** check `nvidia-smi` and free disk, install as
above, set up Docker GPU access asking before every `sudo`, start Studio in tmux,
run `evoab benchmarks check` and hand over the Studio URL. They never ask for,
type or store API keys: the user enters them in Studio.

## Models

The built-in agent calls models through **presets**: a provider (base URL,
protocol, key) plus a model ID with its limits and reasoning effort. Presets and
recorded usage live in `~/.config/evoab/agent/` (keys mode 600), managed in
Studio (设置 → 模型) or with the CLI, which reads keys only from an environment
variable or standard input:

```bash
evoab models add-provider "My API" --base-url https://host/v1 --key-env MY_API_KEY
evoab models add-preset my-model --provider my_api --model MODEL_ID --effort medium
evoab models list
evoab usage
```

Every method runs on EvoAB's built-in agent; `--model` picks the preset.

## Studio

```bash
tmux new-session -d -s evoab-studio "evoab studio --port 8770"
```

Open `http://<host>:8770`. The sidebar header shows the commit Studio runs and
turns amber when that build has local changes or was updated while the page was
open. Under **新运行**, choose a deployed benchmark, scene, method (`tools`,
`code`, `action`) and model preset with reasoning effort from the capsule
pickers, then enter any task instruction (or click **填入默认指令** to load the
scene's native reference task). Starting the run launches its Docker container
on the Studio host; custom instructions override the scene's default task via
`--instruction` and automatically attach the shared VLM verifier
(`--verifier-model` using the selected model preset unless `EVOAB_VERIFIER_URL`
or `EVOAB_VERIFIER_MODEL` is set) so custom-instruction runs receive a visual
`success` / `failure` / `insufficient_evidence` verdict instead of relying on
the fixed native detector.
If no benchmarks are ready yet, deploy or import one under **评测集** in the
sidebar footer. For robot simulation or hardware, choose **连接外部机器人服务…**
from the benchmark picker, select the backend, enter its service URL and choose
**只读检测并连接**. Review the active episode ID and cameras before launching.
Studio reserves the service-generated episode instance ID until the run exits.
Launchers sharing the same Studio configuration reject a duplicate with HTTP 409
across all addresses of that service. Independent services can reuse a run ID.
Studio trusts its callers to choose services reachable from the Studio host.
Use its default loopback binding and an authenticated tunnel for remote operators.
Studio's stop action interrupts the local run process. Use the robot's hardware
controls to stop physical motion and confirm it has stopped.
Studio and `evoab runs list` read runs throughout the configured runs root,
including sessions inside experiment folders. Filter the sidebar run list by
instruction, task, run ID, or relative directory. The CLI accepts that directory
as a run reference even when several experiments use the same run folder name.
Selecting a run opens the center scene stage (user task instruction banner,
synchronized multi-camera live/replay viewport with physical end-effector
telemetry, and outcome card, plus **同场景重跑** to relaunch in the same scene)
paired with a full-height right execution inspector that projects `action`,
`tools` and `code` traces into a continuous semantic step rail (with key-step
filtering, per-step frame-sync chips, clickable VLM verification evidence
frames, and a collapsible **详情** drawer unfolding above the timeline for
token, verifier and environment telemetry). Clicking any step jumps the camera
stage to that frame; in the viewport header, switch between the frame timeline
and any recorded MP4/WebM track. Runs with only a recording open directly in video mode.
Studio plays MP4 or WebM files in the run directory or its `videos/` folder.
Open Studio on loopback or through an authenticated SSH tunnel to list and play
recordings. For runs with camera frames, the first playback creates a seekable
MP4. The generated movies share a 1 GiB limit under
`.studio/video-cache/`. If it fills, stop Studio and clear the generated files
there to make room. Studio discovers runs and aliases inside the configured runs
root. To open a separate archive, select it explicitly with `evoab replay PATH`.
An archive with only an MP4 or WebM is playable and has an unverified outcome.
Studio requires the local operator connection for original camera images and raw
run files, including originals in its replay monitor. Viewers with access to
Studio can read run summaries, structured traces and resized replay previews
from the selected runs root and its discovered subdirectories.
Runs without recorded footage show an empty state.
The sidebar footer links to **模型** (provider and preset management), **评测集**
(Docker deployment, offline image import and uninstall) and **用量** (30-day
model usage overview). Every Studio action is also a command
(`evoab runs launch [--instruction TEXT]`, `evoab runs list|trace|stop`,
`evoab benchmarks list|tasks`, add `--json`); the HTTP API is at `/openapi.json`.

## Run from the command line

One `evoab run` is one episode. The split is strict:

- **The recipe says how the agent works**: what it is given (`inputs`), how it
  acts (`act`: tools, code, action), which tools and options it has, its context, budget
  and loop. Change it in the YAML or for one run with `--set PATH=VALUE`.
- **The command line says which run**: benchmark, task and scene, where the
  environment and services run, which model, and where output goes.

EvoAB starts the benchmark's container for the episode and stops it afterwards.
Unset `EVOAB_ENV_URL` to select Docker when your shell provides a prepared episode URL.
An explicit `--env-url` selects a prepared benchmark episode.

```bash
evoab run --benchmark calvin --task open_drawer \
  --recipe tools --model my-model --monitor

# the same method, RGB only, acting through tools and action chunks
evoab run --benchmark calvin --task open_drawer --recipe tools --model my-model \
  --set inputs.depth=false --set 'roles.main.act=[tools,action]'
```

| Flag | Selects |
|---|---|
| `--benchmark`, `--recipe`, `--set` | The benchmark (`libero`, `libero_pro`, `calvin` or a custom one), the method (id, directory or file), recipe overrides |
| `--task`, `--seed`, `--instruction` | The episode; task IDs are what `evoab benchmarks tasks` lists (LIBERO: `SUITE/TASK`) |
| `--env-gpu` | Which GPU the environment's container uses |
| `--sam3-url`, `--action-model-url`, `--action-model-checkpoint-sha256` | Where perception and policy services run, and which checkpoint |
| `--model`, `--reasoning-effort` | Which model preset, and its effort |
| `--verifier-model`, `--verifier-url` | Run post-episode VLM visual verification in-process with a model preset (`none` disables automatic verification), or submit to a shared verifier service |
| `--episode-timeout-s`, `--output-dir`, `--experience-dir`, `--monitor` | Wall-clock budget, outputs, live console |
| `--debug` | Verbose logs and raw model requests in the run record; never changes what the agent sees or does |
| `--validate-config`, `--print-config` | Check or print the resolved configuration offline |

`evoab run --benchmark X --help` lists everything.

**Outcomes.** Tool success, agent completion and task success are separate. The
agent ends with `finish`, which returns an acknowledgement; the environment
decides success and the agent never sees the verdict.

## Connect a robot

Studio accepts robot probes and launches from a local operator. Use the loopback
Studio URL, or an authenticated SSH tunnel terminating on the Studio host.
Set `EVOAB_STUDIO_ROBOT_URLS` to the comma-separated base URLs of prepared
services before starting Studio. The defaults are `http://127.0.0.1:18790`
and `http://127.0.0.1:18791`. The CLI and SDK use the URL selected by the
operator directly. A Studio worker reserves its episode for the local OS user across Studio configurations.
Use one operator host and user per prepared robot service for the duration of an episode.
Other hosts and direct SDK clients do not share the Studio reservation.
On hardware, each released worker claims its prepared episode instance for one
run. If it exits before remote finalization, confirm the physical robot is
stopped and prepare a fresh service instance before running another episode.
After loss or replacement of the coordinator's claim storage, treat any
still-active hardware service as previously claimed and prepare a fresh instance.

List targets with `evoab robots list`. Start the selected backend on the robot or simulation host.
Set `ENV_URL` to its episode service address as reachable from the harness.
Inspect the identity and cameras before starting the agent. A prepared service hosts one episode.
The probe returns an `episode_instance_id` specific to that service instance.
Studio pins it automatically. Pass `--episode-instance-id` to pin it in a CLI
run or set `SessionConfig.episode_instance_id` in the SDK. A replacement service
requires a fresh probe, even when it uses the same address and run ID.

```bash
evoab robots probe --robot "$ROBOT" --backend "$BACKEND" --env-url "$ENV_URL"
evoab run --robot "$ROBOT" --backend "$BACKEND" --env-url "$ENV_URL" \
  --instruction "$INSTRUCTION" --recipe "$RECIPE" --model "$MODEL"
```

The SDK accepts `SessionConfig(robot=robot, backend=backend, env_url=url, instruction=instruction)`.
A robot run with a different instruction from the prepared task preserves the scene verdict as evidence.
Its task outcome is unverified unless a matching evaluation is available.

### Zerith H1 in MuJoCo

The `zerith_h1` robot has a `mujoco` backend built from the H1 **Pro** model.
On the Linux simulation host, install EvoAB and MuJoCo and check out the pinned
[PhyAgentOS model and meshes](https://github.com/PhyAgentOS/adapter-robot-zerith-h1-pro/tree/caa04ebd32a4cfb8460a1426bf34d6ce08e8a78a/assets/mjcf).
The adapter adds a mobile chassis with tire and caster contacts, collision
proxies, and a table with a graspable block. No vendor hardware SDK is required.

```bash
python -m pip install -e . mujoco==3.11.0
git clone --filter=blob:none --no-checkout https://github.com/PhyAgentOS/adapter-robot-zerith-h1-pro.git ../zerith-h1-model
git -C ../zerith-h1-model sparse-checkout set --no-cone '/assets/mjcf/' '/assets/urdf/Zerith_H1_PRO.urdf'
git -C ../zerith-h1-model checkout --detach caa04ebd32a4cfb8460a1426bf34d6ce08e8a78a
MUJOCO_GL=egl python -m evoab.embody.zerith_h1.mujoco_sim \
  --native-root ../zerith-h1-model --task pick_block --run-id h1-01 \
  --output-dir ./runs/h1-01 --port 18792 --depth
```

Connect using `--robot zerith_h1 --backend mujoco --env-url http://127.0.0.1:18792`
(add that URL to `EVOAB_STUDIO_ROBOT_URLS` when using Studio). An arm move uses
the existing world-frame `targets`. To turn or drive, pass e.g.
`{"base":{"turn_rad":0.2,"forward_m":0.08}}` to `move`; positive turns are
counterclockwise and travel follows the new heading. Each call accepts up to
1.5 m of signed travel and half a turn in either direction. A torso target such
as `{"torso":{"lift_m":0.30,"pitch_rad":0.04,"yaw_rad":0.06}}` specifies absolute
joint positions. The model permits 0 to 0.8 m of lift, −0.05236 to 1.309 rad of
pitch and ±1.0472 rad of yaw. Omitted torso axes hold their measured position
within these limits. If a joint settles just past a soft limit, its hold target
is the nearest limit. Both preflight and execution check the path from the
actual measured position. Each call addresses one group. Both arms can
cooperate within the arm group.

`check_move_feasibility` accepts the same targets, samples the swept robot
collision proxies and identifies a colliding pair or violated limit. For a base
collision it reports the turn or drive phase and the fraction reached. A check leaves the
live episode untouched. `get_robot_status` reads the drive axle centre and
heading in the world frame, torso joints, and world-frame hand poses. Moving
cameras publish extrinsics at capture time. The `pick_block` task succeeds
when a gripper holds the red block at least 5 cm above its starting position.

### Galaxea R1 Lite in MuJoCo

The [R1 Lite MuJoCo adapter](../evoab/embody/r1_lite/mujoco_sim.py) serves a
prepared episode for the robot’s `mujoco` backend. It uses Galaxea's R1 Lite
URDF and meshes and fixes the base and torso. The simulator publishes three RGB
views: `scene` from the left head camera and `left_wrist` and `right_wrist` from
the D405 mounts. The cameras use the nominal head and wrist fields of view
([Galaxea hardware specifications](https://docs.galaxea-ai.com/Guide/R1Lite/R1Lite_Hardware_Introduction/)).
An unfiltered capture returns all three. A move returns the head view and the
participating arm's wrist view. Both backends report each arm's six joint
angles, end-effector pose in its declared control frame, and measured opening.
It models the end-effector at each gripper link. Real pose coordinates come
from the SDK in the frame verified for that installation. Both accept native
pose, hold and gripper commands. Neither publishes depth, camera calibration
or object poses. The episode runs until explicit finish or its step limit.
At finish, the `stack_blocks` evaluator checks whether the released red block
has rested on the blue block for the last ten control steps. A different robot
instruction keeps that score in `scene_outcome` and leaves `task_success` unverified.

Both backends support the same optional read-only `check_move_feasibility`.
Enable it in MuJoCo with `--pose-path-ik` when testing a hardware setup with
`[kinematics]` configured as described below. Leave it off when the hardware
bridge has no verified model. Pass the same hardware TOML with
`--hardware-config FILE` to apply its kinematic guards and controller joint
limits to the simulator's robot model. The check uses measured arm joints
and the nominal `move` waypoints.

On the remote Linux simulation runner, install Python 3.11 or newer and an
offscreen OpenGL provider. For example, use `libosmesa6` on Debian or Ubuntu.
From the EvoAB checkout, run the following in a dedicated Python environment.

```bash
python -m pip install -e '.[agent]' mujoco==3.3.7
git clone --filter=blob:none --sparse https://github.com/OpenGalaxea/GalaxeaManipSim.git ../GalaxeaManipSim
git -C ../GalaxeaManipSim sparse-checkout set galaxea_sim/assets/r1_lite
git -C ../GalaxeaManipSim checkout --detach abe7f5161eeaa150e6eaffdf443af5df7f23f356
MUJOCO_GL=osmesa python -m evoab.embody.r1_lite.mujoco_sim \
  --native-root ../GalaxeaManipSim --task stack_blocks --seed 0 \
  --run-id r1-lite-seed-0 --output-dir /tmp/r1-lite-seed-0 --port 18790
```

From a second terminal on the runner, connect EvoAB to the prepared episode.
Use a fresh episode ID and output directory for each run.

```bash
evoab run --robot r1_lite --backend mujoco --env-url http://127.0.0.1:18790 \
  --run-id r1-lite-seed-0 --task stack_blocks --recipe tools --model MODEL_PRESET
```

For acceptance, restart a fresh episode with the same seed and compare its
initial joint state and scene image. Use the environment client to send one
native pose step from a measured pose, for example a 1 cm translation with the
same orientation. Hold the other arm. Keep the step within 0.025 m and 0.15 rad,
check its receipt and compare the measured pose before and after the step.
Then complete a stacking episode and verify the service archives
the RGB observations and reports native `task_success: true`.

### Read-only R1 Lite kinematics

The MuJoCo pose-path check includes sampled same-arm capsule clearance. The
profile covers the arm base, six rigid arm links, and gripper body. Each
arm is checked separately. Neighbouring links and the link4–link6 wrist
pair with overlapping home-pose envelopes are excluded. Inter-arm and world collisions, gripper fingers,
wrist cameras, and carried objects are outside this profile.

Use the MuJoCo backend’s `kinematics_check` task to test reachability from an all-zero joint state.
It loads the R1 Lite model with grasp sites between the fingertips, with the base and torso fixed
and both arm and gripper joint positions set to zero. The scene contains only
the robot. Each `check_move_feasibility` call starts from that zero state and reports
whether the nominal pose waypoints have an IK solution. The service offers
state and RGB observations and accepts no motion commands.

Use the Python environment and pinned Galaxea assets from the preceding simulation setup. Start a
separate service and connect to it as an R1 Lite robot target.

```bash
MUJOCO_GL=osmesa python -m evoab.embody.r1_lite.mujoco_sim \
  --native-root ../GalaxeaManipSim --task kinematics_check \
  --run-id r1-lite-ik --output-dir /tmp/r1-lite-ik --port 18791
```

Leave the service running and start the client in a second terminal.

```bash
evoab run --robot r1_lite --backend mujoco --env-url http://127.0.0.1:18791 \
  --run-id r1-lite-ik --task kinematics_check --recipe tools --model MODEL_PRESET
```

Give the session a pose target in world coordinates. Each check keeps the
robot in the zero state for the next query.

### Galaxea R1 Lite hardware

The [R1 Lite hardware adapter](../evoab/embody/r1_lite/adapter.py) uses Galaxea's
ROS 2 Humble pose controller, arm and gripper feedback, and compressed RGB
cameras. In a prepared episode, the EvoAB `move` tool controls arm poses (and
holds in place when `targets` is omitted), while `set_gripper` opens, closes, or
sets target openings while holding arm poses. It uses the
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
verified separately. Override `scene_topic` if the compressed head RGB topic
differs on the installed SDK. For installed wrist cameras, add their RGB topics
under `[wrist_topics]`. Omit sides without a camera. Run the read-only probe
to check that the configured views and the robot state arrive together.

```toml
[wrist_topics]
left = "/hdas/camera_wrist_left/color/image_raw/compressed"
right = "/hdas/camera_wrist_right/color/image_raw/compressed"
```

To enable per-step IK and expose `check_move_feasibility` on hardware, add the
installed robot's calibrated, expanded URDF to the hardware configuration.
EvoAB reads the arm geometry and joint limits directly from the URDF and
checks waypoints using NumPy, which is included in the base installation.
The path is relative to the TOML file unless absolute.

```toml
[kinematics]
urdf = "r1-installed.urdf"
base_link = "sdk_reference_link"
tip_links = { left = "left_sdk_tip", right = "right_sdk_tip" }

[kinematics.guards]
max_joint_delta_rad = 0.35
min_jacobian_ratio = 0.01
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

The values above are the default software thresholds. Set controller position
limits under `[kinematics.guards.controller_joint_limits_rad]`, keyed by SDK
joint name with a `[lower, upper]` array in radians for each override. EvoAB
intersects these ranges with the URDF and rejects probes or launches with
unknown joints or empty intersections. A measured joint outside its configured
controller range blocks the step.

The read-only tool accepts the same arguments as `move` and reports the first
failing arm and zero-based waypoint. Each moving waypoint must have an IK
solution within the effective limits and within `max_joint_delta_rad` of its
seed on every joint. The solver checks the smallest-to-largest singular-value
ratio of its Jacobian at the start and solution, with angular rows scaled by
0.2 m/rad. A ratio below `min_jacobian_ratio`, or a change of determinant
sign between the two configurations, rejects the transition. A stationary
hold can retain its pose at a singularity.

With calibrated kinematics, hardware `move` also checks each individual step
from fresh measured joints before publishing either arm or gripper target.
A refusal returns `accepted=false` and `execution_outcome="none"` for that
step. Earlier accepted steps may already have moved the robot. The actor can
request a whole-path preview separately. Galaxea still chooses the executed
joint trajectory for each accepted pose.

On hardware with the stock R1 Lite link geometry, set
`capsule_self_collision = true` in `[kinematics]` to enable the same capsule
profile for `check_move_feasibility`. The calibrated URDF must provide the
arm base, six moving links, and gripper body frames on each chain. A sampled
overlap is reported with `self_collision`, the link pair, signed clearance,
and the fraction of the failed waypoint segment. The hardware execution
check continues to use its existing kinematic guards.


```bash
python -m evoab.embody.r1_lite.server --hardware-config r1-lite.toml --probe
```

After verifying the measured pose, gripper and RGB feedback and the work
area, an operator can start a supervised episode.

```bash
python -m evoab.embody.r1_lite.server --hardware-config r1-lite.toml --enable-motion \
  --instruction "Your tabletop task" --run-id r1-episode-1 --output-dir runs/r1-episode-1
```

Leave the service running and start the client in a second terminal.

```bash
evoab run --robot r1_lite --backend hardware --env-url http://127.0.0.1:18790 \
  --run-id r1-episode-1 --recipe tools --model MODEL_PRESET
```

A successful step receipt confirms publication and fresh measured feedback.
Higher-level motion tools check pose arrival against that feedback. If
publication might have occurred and feedback fails, the service reports
uncertain execution and blocks subsequent motion for the episode. Resolve
that state at the robot before starting a new episode. SDK topics do not give
this adapter per-command acknowledgements or a confirmed stop. The adapter
leaves native task success unknown until an evaluator is provided.

## Motion tool

`move(targets=None, max_steps=None, tolerance=None)` uses one caller-controlled
`max_steps` budget for arm pose goals, gripper-only commands and waiting. It accepts
integers from 1 to 40. Omitting the budget retains the defaults: 24 for a pose
goal, 6 for a gripper-only command and 1 for waiting. No action has a fixed,
unconditional budget.

```python
robot.move(targets=[{"arm": "right", "pose": [0.3, 0.0, 0.9, 0.0, 1.57, 0.0]}],
           max_steps=24, tolerance={"position_m": 0.005, "orientation_rad": 0.05})
robot.move(targets=[{"arm": "right", "gripper": "close"}], max_steps=16)
robot.move(max_steps=10)  # Hold measured poses and retain gripper commands.
```

Arm names and pose frames come from the connected environment. `tolerance` is
optional and applies only to pose goals. Its independent `position_m` and
`orientation_rad` members override the embodiment's arrival defaults; omitted
members keep their defaults. Interpolation distance belongs to the embodiment's
`motion_parameters`, independent of these accuracy requests. Native IK and motion
constraints remain enforced. `check_move_feasibility` accepts the same protocol.

The execution policies are goal-driven with a step-budget fallback: stepped pose
moves finish early on `pose_reached` (or `stalled`/`diverging`), and stepped
`set_gripper` actions (default `max_steps=24`) finish early on `opening_reached`
or `opening_stalled` and otherwise return `max_steps`; pure `move()` holds run
their requested step budget (`requested_step_budget`). Whole-path backends
execute one bounded command and check arrival afterwards. Refusals, cancellation
and episode termination can stop an action earlier. Full feedback records
`requested_max_steps`; compact results omit repeated inputs. Read
`steps_executed`, `executed_native_steps`, `stop_reason` and per-arm
`opening_reached`/opening error. A completed budget or `opening_stalled` does not
guarantee object attachment. A `close` command remains active afterwards,
including when an object prevents full closure.

For mobile embodiments, capability-gated `base` or `torso` targets retain their
own schemas and cannot be combined with arm options in the same call.

## Methods and recipes

An agent acts in three ways: it calls **tools**, writes **code** (programs that
call the same tools through `run_program`), or emits **action** chunks. A role's
`act` enables any combination. The built-in methods `tools`, `code` and `action`
(`evoab/methods/<id>/`, each a commented `method.yaml` plus `CARD.md`) are the
three alone; everything else is a recipe over them, such as those in
[`examples/recipes/`](../examples/recipes/).

| `act` | The agent session |
|---|---|
| `[tools]` | Calls tools and reads each result |
| `[code]` | Runs programs with `run_program`; robot tools are called from programs |
| `[action]` | No session: each inference is one stateless request that must return an action chunk (Astranomy's Direct form) |
| `[tools, code]` | Calls tools directly or runs programs that call them |
| `[tools, action]`, `[code, action]`, `[tools, code, action]` | The chunk tool (`emit_eef_actions` and similar) is one more call; its result has the measured state and current images |

A recipe has **inputs**, one or more **roles** and the **loop** connecting them.

```yaml
id: tools_and_policy
label: Tools and a VLA policy
policy: {review: false}                # chunk review for the connected actor
inputs: {depth: false}                 # optional; null keeps the environment's default
roles:
  main:
    act: [tools]
    max_turns: 0
loop: {entry: main}
execution: {return_mode: immediate}
```

| Part | Settings |
|---|---|
| `inputs` | `depth` when EvoAB starts the environment, and an optional `tools_file` of Python functions |
| Role `act` | Any of `tools`, `code`, `action`; `action` settings (`representation`: `abs_eef`, `delta_eef`, `joint_abs`; `horizon`, `step_limits`, and `history` when acting only through action) |
| Role `delegates` | Names of the other roles this role can call |
| `policy` | Binding and chunk-review settings for a connected action-model service (`binding`, `review`) |
| Role `prompt`, `max_turns`, `brain` | Method instructions, turn budget, an optional model preset or effort for this role |
| `loop` | Entry role; `episodes.repeat`, `carry: [programs]`, `keep: success\|always` |
| `execution` | Return mode, resource scheduling, replanning ([architecture](architecture.md#scheduling)) |

Every tool or code role receives all operations supported by the connected episode.
Episodes advertising `published_observations` also provide snapshot and visual insight tools.
The run's `tools.json` lists the entry role's registered episode tools. Optional services
supply additional operations: `--sam3-url` provides segmentation for `locate`, and an
actor URL and checkpoint provide `actor_act` on integrations with a policy binding.
**Pixel localization.** Pass `locate` the immutable `snapshot_id` and camera
from the image you inspected. Every selected pixel is a named object:
`{"x_px": 275, "y_px": 230}` means column 275 and row 230. The origin is the
top-left pixel `(0, 0)`; x increases rightward and y downward. Use integer pixels
in the supplied image, never normalized 0–1 or 0–1000 coordinates. Returned
`image_size` gives `width_px` and `height_px`; coordinates must be strictly below
those bounds. For example:

```python
robot.locate(method="pixels", snapshot_id=snapshot_id, camera="head",
             target="middle block", points=[{"x_px": 275, "y_px": 230}])
```

`pixels` accepts 1–4 surface samples per target. Segment `point` and each
triangulation `observations[].pixel` use the same named format. Returned
`input_pixels` includes every sample; `geometry.valid` indicates which had valid
depth, and `geometry.pixels` pairs with `geometry.points_xyz` for valid samples
only. Overlay captions identify the target, camera and snapshot. Inspect the
markers: valid depth does not establish object identity or an object's center.
The implementation indexes depth as `depth[y_px, x_px]` without guessing or
swapping coordinates. The native snapshot JSON retains its array-oriented
`image_size=[height, width]`; model-facing results use the named dimensions above.

Use dotted paths with `--set` to override a recipe value for one run.

```bash
--set 'roles.main.act=[tools,action]'
--set 'roles.main.action.horizon=[16,32]'
--set inputs.depth=false
```

**Your own tools.** A Python function marked `@tool` is an agent tool: the
docstring is the description the model sees, type hints are the arguments, and
the first parameter, `robot`, calls the episode's other tools. Supply the file once
in `inputs.tools_file` to register all its functions for tool and code roles.

```python
from evoab import tool
from evoab.tools.gripper.pose import quaternion_to_rpy

@tool
def lift_by(robot, arm: str, height_m: float = 0.05) -> str:
    """Raise one arm's grasp site straight up by height_m metres, keeping its orientation."""
    pose = robot.view_env_state()["state"]["arms"][arm]["control_pose"]   # position + wxyz quaternion
    x, y, z = pose["position"]
    robot.move(targets=[{"arm": arm, "pose": [x, y, z + height_m, *quaternion_to_rpy(pose["quaternion"])]}])
    return "lifted"
```

```yaml
inputs: {tools_file: my_tools.py}
```

A tool returns text, a dict, a PIL image or `(text, [images])`; a failing inner
call reaches the model as this tool's error. See `examples/tools/lift.py`.

A role with `delegates: [helper]` can call `delegate_helper(instruction)`. The helper runs
with its own brain, ways of acting and tools against the same episode and returns a
report. Offline validation checks recipe fields, delegation targets and custom tool signatures.

```bash
evoab methods list --benchmark calvin         # ids and where each method.yaml lives
evoab methods components --benchmark calvin
evoab methods validate ./my_method.yaml --benchmark calvin
```

**Add a method**: copy the closest `method.yaml` or example recipe, choose `act`,
put instructions in `prompt.append`, record the paper in
`references`, validate against every target benchmark, run one episode and
check `recipe.json` and `effective_prompt.md`. Run it with `--recipe ./my_method.yaml`
or add a root with `EVOAB_METHODS_DIR`. If it needs something missing, add a component
([architecture](architecture.md#extend-evoab)), never special-case the method.

For a prepared episode that supports live robot state, the `scene` capability
exposes `get_robot_status`. It reads named joint angles in radians, end-effector
poses with their control frames, normalized gripper openings, and a measurement
timestamp. It captures no images and advances no action steps. LIBERO,
LIBERO-PRO, CALVIN, and R1 Lite support the tool. Hardware feedback that fails
the configured freshness checks returns an error. Use `view_env_state` to read
a saved record. Generic Gym manifests currently expose recorded observations.

Arm pose control and gripper actuation are separate tools: `move` accepts only
arm pose targets (or no `targets` to hold all arms in place) and always retains
existing gripper commands, while `set_gripper` changes gripper state while
holding all arms at their measured poses. For example,
`set_gripper({"targets":[{"arm":"left","gripper":"open"}],"max_steps":24})` opens
the left gripper while holding both arms. The controller resolves held poses at
dispatch on the R1 Lite hardware service. Existing recipes and SDK calls should
migrate gripper arguments out of `move` into `set_gripper`.

## Results

Runs default to `$EVOAB_RUNS_ROOT` or `~/evoab-runs`. Studio, the CLI and
the verifier use this root. If you choose another root with `--output-dir`,
start the verifier with the same `--runs-root` or set `EVOAB_RUNS_ROOT` for
both processes. Episodes that carry experience reserve their experience
directory until they finish. Choose separate `--experience-dir` paths when
running them in parallel.

The append-only
`trajectory.jsonl` holds run events, the native outcome, execution timing, and the verification verdict.
Read token counts from the run's `llm_calls.jsonl`. Each provider attempt
writes one row, including retries, compaction, Direct action inference,
delegated roles, chunk review, observation prompts and later verifier calls.
If an OpenAI-compatible endpoint rejects Responses and the client falls back to
Chat Completions, the rejected request and successful request each have their own timing.
The global nanobot usage store continues to record the final result of the negotiated call.
`RunResult.usage`, the CLI and Studio derive current totals from these rows.
OpenAI-compatible Chat Completions and Responses retain explicitly reported reasoning tokens,
including streamed responses. Other transports use the breakdown exposed by their adapter. An unexplained difference
between the total and the reported parts remains unclassified. Studio groups
usage by the model that handled each attempt, including delegated work.
The ledger's `preset` and the SDK's `usage_by_role_preset` identify the preset
selected for the role. When a fallback serves a request, its tokens stay in
that entry-preset group. The ledger's `provider` and `model`, and Studio's
per-model breakdown, identify the provider and model that actually served it.
Model timings sum physical attempt durations for each model, role, or phase.
Across overlapping calls, the overall `llm_s` counts wall time once. The
`other_s` field is active episode time outside measured model, tool and
available telemetry intervals.
Group by `role` or `phase` to separate execution costs from verification.
Accounting assumes a trusted run directory. Processes with write access can change these files.
New call ledgers are owner-writable. Run the verifier as the episode's service account
or grant it read and write access to both the ledger and trajectory. If the ledger
does not exist yet, the verifier also needs permission to create it in the run
directory, or the episode owner can create it first and grant that access.
A verifier whose ledger write fails attempts to record a receipt ID in the sealed trajectory.
Its verdict also identifies writes still pending at completion.
The totals stay marked incomplete until the corresponding calls become readable.
If neither file can accept a write and the verifier process exits, the archive cannot
report that lost attempt. An ordinary model call still pending in memory when
the runner exits can also be absent without a receipt. Finish pending verifications before rolling back to a
version that does not recognize post-seal accounting receipts.
Each `agent/rounds.jsonl` entry records iteration, model, tool and queue
timings. If a scheduler event is missing, the corresponding per-tool duration
is unknown (`null`). Overall tool and queue totals cover the measured intervals.
`tool_timing_complete` reports whether both were available for every recorded tool.
Repeated recipes write a sequence summary of the outcomes, usage
and timing observed at completion. Each sequence keeps its own copy under
`.sequences/` in the runs directory. The root-level `sequence_summary.json`
contains the most recently completed sequence.
Each new record begins with a readable
English `label`, such as `Tool · move · Receipt` or `Verification Result`.
The `type` field identifies the event schema. For `AgentActivity`, the original
activity title is stored as `activity_label` in new records. Older runs may
store it in `label`. The directory also contains `recipe.json`,
`effective_prompt.md` and `tools.json` (the agent's prompt and tools), content-addressed `images/` and
`artifacts/` when the harness persists artifacts (managed simulation camera samples live under
`environment/images/` and `environment/artifacts/`), `roles/NNN_<role>/` for delegations and `direct/` for action-chunk
requests. `evoab replay "${EVOAB_RUNS_ROOT:-$HOME/evoab-runs}"` replays saved runs in the browser without a model.

To exercise the verifier transport, start the stub in a separate terminal with
a shared directory containing the session files and environment image archive.

```bash
python -m evoab.servers.verifier.server --port 18780
```

Add `--verifier-url http://127.0.0.1:18780` to `evoab run`, or set
`SessionConfig.verifier_url` in the Python SDK. This option uses the EvoAB
Session lifecycle. Use the same absolute filesystem paths on the service hosts.
Restart the benchmark container after updating the mounted EvoAB checkout so
its environment service publishes recorded image paths. For a wheel-based
runtime, rebuild with the updated wheel. Each `observation_sampled` row in `trajectory.jsonl` identifies its
native step, capture time, snapshot manifest and per-camera PNG paths.

The stub exercises queueing, file access, durable append and completion
acknowledgement. Its `verification.backend` is `stub` and its placeholder
verdict is `insufficient_evidence`. The native evaluator supplies the task
score. `--verifier-timeout-s` defaults to 30 seconds. When completion cannot
be confirmed, the run reports a nonzero exit code. Inspect `trajectory.jsonl` for
the latest persisted verification status. A queued job can finish after the
request times out.

For visual verification, configure a preset for a hosted model API that accepts
text and image inputs. The worker uses the provider URL, model ID and credentials
from EvoAB's model configuration. Install the agent extra in the worker's
environment. For a preset named `verifier-api`, start the worker as follows.
See [Models](#models) for provider and preset setup.

```bash
python -m evoab.servers.verifier.server --model-preset verifier-api
```

The worker sends the API the task, native outcome summary, up to 32 execution
events, and every PNG from every recorded camera group in native-step order.
The approximately 400 ms cadence comes from the simulation environment. For
long episodes the worker carries cited observations from one request into the
next. The final request produces the verdict. By default each request carries
up to four groups and twelve images. Adjust the per-request limits with
`--max-camera-groups` and `--images-per-request`. The worker splits large
groups across requests so every view is included.
It appends the verdict and cited event references to `trajectory.jsonl`.
The model can return an empty list of event citations. The worker still records
the diagnosis with a reference to the native verdict and acknowledges completion.
A boolean native verdict determines the score. When `task_success` is null or
absent, the worker skips model analysis and records `backend: skipped` and
`result: insufficient_evidence` in the completed verification.
Set the Session's `--verifier-timeout-s` to cover queueing and the API response time.

## Python SDK

```python
from evoab import AgentConfig, SessionConfig, run

result = run(SessionConfig(
    benchmark="calvin", env_url="http://127.0.0.1:18760",
    recipe="code", recipe_overrides={"roles.main.act": ["tools", "code"]},
    agent=AgentConfig(model="my-model"),
))
print(result.task_success, result.usage, result.timing)
```

`Session(SessionConfig(...))` gives direct access to the episode's tools;
`pull_image(ImageConfig(benchmark=...))` and `deploy(DeploymentConfig(...))` pull a benchmark image and start its container. Examples are in
[`examples/sdk/`](../examples/sdk/).
