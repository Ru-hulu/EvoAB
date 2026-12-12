# Architecture

How EvoAB is built, and where each kind of extension goes. Development rules for
contributors are in [AGENTS.md](../AGENTS.md); running EvoAB is covered in the
[guide](guide.md).

## Idea

Robot-use agents keep a frozen general-purpose model and interact with the
robot through a lean tool-calling harness over a unified simulation/hardware
environment protocol:

- **Observation & context:** Each tool-calling turn automatically attaches
  fresh calibrated camera observations (`current_observation`, cached per
  `state_version`) together with a maintained `robot_state` (`initial_pose` and
  `now_pose`) and accumulated `located_objects`.
- **Actions & skills as tools:** Arm motion (`move`), stationary gripper
  actuation (`set_gripper`), calibrated pixel-depth localization (`locate` with
  single-target and batch `method="pixels"`), and episode completion (`finish`).
- **Unified simulation evaluation interfaces:** Benchmarks (`libero`,
  `libero_pro`, `calvin`, `custom`) and robot backends (`embody/`) speak one
  HTTP v4 episode protocol (`envs/protocol/`) with immutable snapshots,
  stepwise receipts, and official `native_outcome` evaluation.

## Layers

The layers follow the System 2 / 1 / 0 split of agentic robotics: the agent
(model plus harness) reasons, tools are its skills, and the environment is the
body.

```
evoab/
├── cli.py config.py session.py __init__.py   entry: CLI, settings, one run, SDK exports
├── agent/       System 2: the built-in native OpenAI tool-calling agent
│   ├── loop.py      the model loop over robot tools
│   ├── client.py    thin OpenAI-compatible SDK client
│   └── context/     prompt assembly and per-turn state/observation context
├── tools/       System 1: model-visible tools (gripper, scene, episode)
├── runtime/     synchronous ToolExecutor and episode stop control
├── envs/        Simulation benchmarks and shared episode integration
│   ├── protocol/    the environment HTTP v4 protocol (snapshots, receipts)
│   └── docker/      benchmark images (pull) and containers (start)
├── embody/      robot targets, uniform System 0 runtime (`runtime/`), sim/hardware drivers and kinematics
├── servers/     shared HTTP hosting utilities for environment and robot services
├── records/     artifacts, logging and direct JSONL events (`trajectory.jsonl`)
├── apps/        workbench CLI (`images`, `benchmarks`, `robots`)
└── resources/   prompts the robot agent reads at run time
```

`session.py` assembles one run: it prepares the episode, binds the connected
environment's tool modules, builds the prompt, runs `NativeAgent` and
finalizes. `resources/` holds the prompts the robot agent reads at run time.

## One run

1. Configuration validates CLI flags / `SessionConfig` (`--model`, `--base-url`,
   `--max-turns`, `--depth`, `--prompt-append`). Errors stop the run here,
   before any service starts.
2. The environment is started in its Docker container or, on the developer
   path, connected (`--env-url`), and its description supplies arms, cameras,
   calibration, limits and instruction.
3. The session binds the episode's tool modules (`scene`, `gripper`, `episode`)
   onto the executor.
4. `NativeAgent` runs the tool-calling loop with per-turn camera observations
   and maintained state until `finish`, native termination, turn budget, or
   cancellation.
5. The run drains outstanding work, finalizes the episode, records the official
   outcome (never shown to the agent) and writes `trajectory.jsonl` in the run
   directory.

## Components

The bound episode supplies the callable schemas:

- **Capabilities** (tool modules published by integrations):

  | Provider | Tools | Availability or inputs |
  |---|---|---|
  | `gripper` | `move`, `set_gripper`, `check_move_feasibility` where supported | Arm pose goals/holds (`move`), stationary gripper actuation (`set_gripper`), and kinematic checks |
  | `scene` | `view_env_state`, `capture_scene`, `locate`, `get_robot_status` | Cameras, depth calibration and live state |
  | `episode` | `finish` | |

- **Action representations** (`act: [... action]`): `abs_eef`, `delta_eef` (through
  the environment's IK), `joint_abs`.
- **Context.** Each model request uses a bounded single-turn sliding window
  paired with a compact append-only turn history:
  the immutable static prefix (`system` + initial `user` task), an append-only
  `Turn history` user message recording each completed turn's concise
  `T{i} Intent` and `T{i} Result` reflections (each <= 100 words parsed from
  assistant text, keeping the entire growing prefix cache-friendly), only the
  latest `assistant` tool-call batch with its text `tool` receipts, and one
  trailing ephemeral `user` message carrying all per-turn dynamic content:
  maintained `robot_state` (immutable Step-0 `initial_pose` + monotonically
  updated `now_pose`), compact `located_objects` (keyed by canonical target
  name), any pending overlay images from the immediately preceding tool turn,
  and compact `current_observation` metadata (`snapshot_id`, `state_version`,
  `step`, per-camera `image_size`) with fresh RGB frames from all episode
  cameras (cached per `state_version`). `locate` defaults `snapshot_id` to the
  current turn's presented snapshot and supports batching multiple
  `{target, points}` entries in a single `method="pixels"` call. `robot_state`
  and `located_objects` are computed monotonically across the full internal
  transcript so historical lookups, unversioned updates, or failed calls never
  roll state back even across compacted turns.
- **Loops**: single episode, or an episode sequence that carries programs.

The scene provider uses calibrated depth back-projection (`method="pixels"`)
for 3D object localization over frozen snapshots.

## Episodes and the environment protocol

Environments are HTTP services (`envs/protocol/`, protocol v4). The
environment owns native state, immutable snapshots, one primitive step at a time
and execution receipts. Tools compose those steps into higher-level actions and
check stopping conditions; the service exposes one primitive step per request.

- **Snapshots** bind images, calibration and robot state; `locate` reads a
  snapshot, so it can run while the arm moves. `POST /steps` returns motion
  receipts without waiting for camera capture or image encoding: sampled step
  snapshots are published by a bounded background worker with their step's
  `state_version` and `native_steps`, and backends with pre-encoded streams
  (such as ROS 2 `CompressedImage`) publish their native compressed bytes
  without PNG re-encoding. `POST /captures` captures on demand for tool results,
  and `POST /finish` flushes pending snapshots before closing.
- **Live state** is an optional adapter operation advertised as
  `live_robot_state`. `GET /state` serializes the measurement with the episode's
  execution lock. It leaves the snapshot store, action sequence and receipts intact.
- **Pose path IK** is an optional adapter operation advertised as `pose_path_ik`.
  The shared gripper tool generates nominal waypoints with the same interpolation,
  embodiment motion parameters and tolerances as stepwise `move`. `POST /pose-path-checks` binds those
  waypoints to the measured start state and solves them under the execution
  lock without advancing the environment or allocating an action receipt.
  The service checks the start version, and the hardware adapter re-reads
  the SDK to detect pose or joint drift between measurement and solving.
- **Pose holds** use an explicit per-arm intent on the pose-step protocol.
  The service resolves it from measured state, and the R1 Lite hardware
  adapter resolves it from the same feedback used to check motion bounds
  immediately before publishing the command.
- **Receipts** settle every command. A lost acknowledgement is reconciled, never
  replayed. Model-request retries never authorize physical retries.
- **Metadata** in the environment description adjusts shared tools without new
  schemas: `finish_statuses` (default `["success"]`; also `failure`, `give_up`),
  `motion_parameters` (`max_step_m`, `position_tolerance_m`, `orientation_tolerance_rad`),
  `physical_hardware`, `motion_execution` (`stepwise` or
  `wholepath`), `normalized_opening_tolerance`.
- **Outcomes**: tool success, agent completion and task success are separate.
  `finish` returns an acknowledgement; the official outcome is recorded for
  evaluation only.

## Episode lifecycle and execution

A session owns one `EpisodeControl` stop condition. A confirmed finish, terminal
state receipt, exhausted native step budget, cancellation or session deadline
ends planning. Pending model calls and their retries can be cancelled. Each
primitive checks the stop condition before dispatch and keeps its request
identity through acknowledgement or reconciliation; an unresolved receipt leaves
the outcome unknown. The environment supplies the official task result during
finalization.

The environment service owns the sampled-image index (`GET /samples?start=N`).
During finalization, the Session records `native_outcome`, drains artifact
writes, writes `run_summary` and `SessionClosed`, and seals `trajectory.jsonl`.
`ToolExecutor` executes each tool call synchronously under a single execution
lock and emits structured `ToolCall` / `ToolResult` events. Tools report what an
action did in `ToolOutput.action` (`executed` none/some/unknown, `stopped`,
`operator_required`).

## Extend EvoAB

| To add | Do this |
|---|---|
| **A method** | A recipe file; a directory in `evoab/methods/` only for a new way of acting's reference method. Paper reproductions are recipes over the three ways and connected tools ([guide](guide.md#methods-and-recipes)). Never branch on a method id in code. |
| **A tool for your own methods** | A `@tool` function in a file supplied through `inputs.tools_file` ([guide](guide.md#methods-and-recipes)); no EvoAB code changes. |
| **A capability** | A `ToolModule` (provider factory `create(session)`, scheduling policies and label) whose schemas and handlers live in `tools/<family>/`; integrations that support it publish it in `tool_modules`. |
| **An action representation** | A `Representation` in `agent/act/action/actions.py`. There is no fourth way of acting. |
| **A robot** | Declare the backends in `embody/<robot>/` and register them in `embody/`. Each backend supplies an integration spec and an expected episode identity. The CLI, SDK and Studio use the same catalog. Native dependencies load on the service host. |
| **A benchmark** | An integration package with `get_integration_spec()`: native execution, observations and outcome in the adapter, an accurate description (arms, frames, units, limits, cameras, calibration), the tool modules it supports, a deployment module with a `container.toml` naming a published simulator image pinned by digest (EvoAB supports only benchmarks that publish one; see `envs/docker/container.py`), optional `suites` on its spec when task IDs are `SUITE/TASK` (one `Suite(name, summary)` each; `evoab benchmarks tasks` groups the image's tasks by them), and a section in [benchmarks](benchmarks.md). Environments run only in containers. It must not define its own model tools. |
| **An action model** | An `ActorBackend` registered in `servers/actor/registry.py`; environment-specific conversion stays in the integration's binding. |
| **A model vendor** | Add a provider and preset with `evoab models` (or Studio, 设置 → 模型); no code changes. |

### Adapting a robot simulation

1. Pin the model revision and identify the controllable groups, units, frames,
   joint order and permitted combinations.
2. Verify actuators, joint limits, collision shapes and contacts in the native
   simulator. For a mobile base, measure chassis travel and settling.
3. Register a peer robot backend in `embody/` and expose its prepared episode
   through the existing environment service. Advertise only supported capabilities.
4. Bind the shared motion and observation tools to native execution, measured
   state, calibrated cameras and definitive or partial execution receipts.
5. Bind read-only path checks to the same model and starting state as execution.
   Exercise unreachable targets, intermediate collisions and stale state versions.
6. Drive a successful task and a refused motion through the public tool path on
   the simulation host. Record the model revision, measured results and regression
   results for existing integrations.

Mobile robots may declare `base_motion` and/or `torso_motion` to extend
`move`, its read-only check, and measured status. The tool selects one group;
the typed command carries the state version observed by the caller. The service
rejects a stale move before execution. A read-only check takes its own fresh
measurement and leaves the caller's action version unchanged. Native wheel or
joint control, collision geometry and feedback tracking belong to the backend.

### Read-only move feasibility

The gripper tools expose `check_move_feasibility` when the selected episode
provides live state and pose-path IK. The tool builds nominal waypoints for
that episode and delegates the check to its backend. A new embodiment adds
`measure_state()` and `check_pose_path()` to its adapter, with no tool schema
change. The path check starts from measured joints, runs under the motion
lock, and returns the first failed waypoint without sending motion commands.
For offline callers, use
`evoab.embody.feasibility.check_pose_path(model, joints, waypoints)` with a
configured `OpenArmKinematics(side)` or the R1 Lite model returned by
`load_hardware_kinematics(...)` from their respective kinematics modules.
For the fixed-base R1 Lite simulation profile, use
`load_stock_kinematics` with the pinned stock URDF and the configured grasp
offset. The MuJoCo preflight uses this loader as well. It reads measured
joints from the episode and takes its kinematic chain and capsule frames
from the same URDF as offline callers.
Supply joint angles in radians in the configured joint order and complete
waypoints keyed by arm. Targets are expressed in the model's base frame
(`arm_origin` for OpenArm, configured URDF base link for R1 Lite), with metre
positions and WXYZ quaternions. OpenArm requires RuboClaw's native IK/FK
package on the Python import path. The result reports feasibility, the
solved waypoint count and the first failure. No episode or simulator is
needed. Online, the adapter checks the freshness of the starting state
before solving.

### Uniform embodiment runtime

`evoab/embody/runtime/` provides the shared Plane C boundary isolating EvoAB's agent and tools (Systems 2 and 1, over HTTP protocol v4) from real-time and simulated control loops (System 0):

- `RobotEpisodeAdapter` owns lifecycle state, feedback freshness, controller health checks, workspace and per-step bounds, `HoldTarget` resolution (`held_poses_at_dispatch`), IK/self-collision preflight, optional whole-path motion planning (`MotionPlanner.plan_path`), fault latching (`requires_operator_recovery`), and safe teardown (`hold_or_stop()`).
- Each robot backend plugs in only its System 0 drivers: a `MotionDriver` (IPC to Dora, ROS 2, CAN, Gazebo, or an in-process MuJoCo loop), an optional `KinematicsModel` (FK, IK, and capsule self-collision), an optional `MotionPlanner` (such as the lazy-loaded GPU `CuRoboMotionPlanner` for cuRobo 2.0 multi-seed IK and collision-free `wholepath` trajectories with static table/world obstacles; OpenArm 2.0 sphere templates live in `evoab/embody/openarm/curobo/` and are generated from `self_collision.py`), an optional decoupled `CameraDriver` (executed off the motion thread via `OwnedAdapter.capture_cameras`), and an optional `TaskEvaluator` (for simulation oracles; omitted on physical robots).
- Robots that do not configure a `MotionPlanner` keep their existing `stepwise` or passthrough `wholepath` execution unchanged, and single-goal `move` / `set_gripper` tool schemas stay identical across all embodiments.
- `run_episode_server()` and `build_hardware_integration_spec()` provide the uniform `--probe` / `--enable-motion` CLI and `PreparedEpisodeSession` registration (`allow_automatic_retry = False`) shared by physical backends such as `r1_lite` and `openarm`.

## Validation

```bash
python scripts/validation/tool_composition.py           # tool schemas, visibility, prompts
python scripts/validation/move_protocol.py              # unified budgets, tolerances and motion outcomes
python scripts/validation/uniform_robot_runtime.py      # uniform RobotEpisodeAdapter, OpenArm Dora driver, R1 Lite migration, sim parity
python scripts/validation/curobo_motion_planner.py      # optional MotionPlanner/cuRobo slot, wholepath Dora execution, zero-GPU safety
python scripts/validation/body_motion.py                # body tools and receipts; set H1_NATIVE_ROOT for MuJoCo limit checks
python scripts/validation/episode_stop.py               # terminal rounds, stop control, receipt reconciliation
python scripts/validation/tool_context.py               # model request window, retries and maintained state
python scripts/validation/build_network_and_artifacts.py
```

For a behavior-preserving change to shared tools or prompts, compare
`tool_composition.py --compare SNAPSHOT` against a snapshot taken before the change.
CPU checks are not evidence of simulator or hardware success; state hardware
validation separately.

## Packaging

Two distributions share one version: `evoab` (CLI, SDK, Studio) and
`evoab-runtime` (baked into a service image only with `evoab images pull --wheel`;
otherwise images carry EvoAB's dependencies and every container mounts the host's
`evoab` package read-only, see `envs/docker/container.py`). Build both with
`python scripts/release/prepare.py --output-dir DIR` and check them with
`scripts/validation/release_contents.py` and `scripts/validation/sdk_release.py`;
`evoab images pull --wheel` accepts only the matching runtime wheel.
