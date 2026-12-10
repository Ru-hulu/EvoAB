# Architecture

How EvoAB is built, and where each kind of extension goes. Development rules for
contributors are in [AGENTS.md](../AGENTS.md); running EvoAB is covered in the
[guide](guide.md).

## Idea

Robot-use agents keep a frozen general-purpose model and differ in the harness
around it. EvoAB makes the harness out of shared components and expresses every
method as a **recipe** over them:

| Axis | Choices | Examples |
|---|---|---|
| What the model sees | Multi-view RGB, proprioception, calibration; optional depth and perception | `inputs.depth: false`, SAM3 segmentation |
| How it acts | Any combination of tool calls, code and action chunks; end-effector targets with host-side IK, or joints | `act: [tools]`, `act: [code]` (Code as Policies), `act: [action]` (Astranomy Direct), `act: [tools, code, action]` |
| Policies | A VLA/WAM or other policy as one callable tool, or none | Connected actor service (`actor_act`) |
| Roles | One agent, or roles that delegate to each other | Role `delegates` |
| Experience | Programs carried across episodes | `loop.episodes.carry: [programs]` (RAX) |
| Context | Fixed prompt and latest tool turn, or a stateless window of frames | per role |

If a paper does not fit, the missing component is added to EvoAB rather than
special-cased in the method.

Two rules hold everywhere:

1. **An agent acts in exactly three ways, in any combination** (a role's `act`):
   `tools` (it calls tools), `code` (its programs call the same tools through
   `run_program`), and `action` (the model itself emits action chunks). Acting
   only through `action` is the stateless Direct loop; next to `tools` or `code`,
   the chunk is one more call in the agent's session. There is no fourth way.
2. **Everything else is a tool.** Motion (`move`), gripper control (`set_gripper`), perception
   (`locate`) and **policies** are tools reached through `tools` or `code`; motion
   tools are not "direct control". A policy (a VLA, a world-action
   model, a scripted or learned controller) maps observations and an instruction
   to actions behind one actor-service interface (`servers/actor/`), and agents
   call it as a tool. Adding a policy to an environment means a binding and a
   checkpoint, never environment-specific tool code. Users can add their own tools
   the same way.

The recipe specifies inputs, ways of acting, budgets and the loop. Each role's
ways of acting determine its context. The connected environment supplies the tools.
The command line selects the run (task,
services, model, outputs). New capabilities land in the CLI, recipes and SDK
first; Studio follows later.

## Layers

The layers follow the System 2 / 1 / 0 split of agentic robotics: the agent
(model plus harness) reasons, tools and policies are its skills, and the
environment is the body.

```
evoab/
├── cli.py config.py session.py __init__.py   entry: CLI, settings, one run, SDK exports
├── recipe/      recipe schema, compiler, method library, graphs
├── methods/     tools, code, action: one method.yaml + CARD.md each
├── agent/       System 2: the built-in agent
│   ├── loop.py      the model loop over a role's calls
│   ├── act/         the three ways of acting: code/ (run_program, bridge), action/ (chunks, Direct loop)
│   ├── context/     prompt assembly
│   ├── models/      model presets and their client
│   ├── memory/      programs carried across episodes
│   └── team/        roles and delegate_<role>
├── tools/       System 1: model-visible tools (gripper, scene, episode, hybrid policy, @tool)
├── runtime/     scheduling, resource exclusion, background jobs, replanning
├── envs/        Simulation benchmarks and shared episode integration
│   ├── protocol/    the environment HTTP protocol (snapshots, receipts)
│   ├── observation/ observation pipeline and ToolPackage proxy
│   └── docker/      benchmark images (pull) and containers (start)
├── embody/      robot targets, uniform System 0 runtime (`runtime/`), sim/hardware drivers and vendor SDK bindings
├── servers/     user-run services: actor (VLA/WAM), perception (SAM3), session verifier
├── records/     artifacts, telemetry and events of a run
├── apps/        console, Studio, replay and the runs/benchmarks commands (workbench/)
└── resources/   prompts the robot agent reads at run time
```

`session.py` assembles one run: it compiles the recipe, prepares the episode,
builds each role's tools and prompt, runs the entry role and finalizes.
`resources/` holds the prompts the robot agent reads at run time;
editing them changes method behavior.

## One run

1. Configuration loads the method, applies `--set` overrides and compiles the roles,
   delegation graph and action settings (`recipe/compiler.py`).
   Errors stop the run here, before any service starts.
2. The environment is started in its Docker container or, on the developer
   path, connected (`--env-url`), and its description supplies arms, cameras,
   calibration, limits and instruction.
3. All tool and code roles share the episode tools and executor. Their delegation
   targets and action-chunk interface follow the role graph and ways of acting.
   `delegate_<role>` tools run another role against the same episode.
4. The entry role runs: an agent session over its calls (tools, `run_program`
   for `code`, the chunk tool for `action`), or, when it acts only through
   `action`, the stateless Direct loop.
5. The run drains outstanding work, finalizes the episode, records the official
   outcome (never shown to the agent) and writes the run directory.

## Components

`evoab methods components --benchmark X` prints the integration's provider catalog. The bound episode supplies the callable schemas:

- **Ways of acting** (`act`): `tools`, `code`, `action`, in any combination ([guide](guide.md#methods-and-recipes)).
- **Capabilities** (tool modules published by integrations):

  | Provider | Tools | Availability or inputs |
  |---|---|---|
  | `gripper` | `move`, `set_gripper`, `check_move_feasibility` where supported | Arm pose goals/holds (`move`), stationary gripper actuation (`set_gripper`), and kinematic checks |
  | `scene` | `view_env_state`, `capture_scene`, `locate`, `get_robot_status` | Cameras, calibration, optional SAM3 URL and live state |
  | `episode` | `finish` | |
  | `hybrid` | `actor_act`: run a policy (VLA/WAM or Direct) from the actor service | Actor URL, checkpoint and integration binding |
  | `user_tools` | your `@tool` functions (every environment) | `inputs.tools_file` |
  | `delegate` | `delegate_<role>` (harness) | Role `delegates` |
  | `observation` | Shared snapshot and visual insight tools | `published_observations` from the episode |

- **Action representations** (`act: [... action]`): `abs_eef`, `delta_eef` (through
  the environment's IK), `joint_abs`.
- **Context.** Each tool-calling role sends an independent model request with its
  original instructions and task (including any initial reference images), a
  maintained state block (required `robot_state` containing immutable Step-0
  `initial_pose` and monotonically updated `now_pose`, plus optional per-object
  `located_objects` keyed by `locate`'s `target` once localization succeeds),
  the latest assistant tool-call batch with every matching receipt and overlay,
  and a `current_observation` block automatically attaching fresh calibrated RGB
  images from all episode cameras together with their immutable `snapshot_id`
  (cached by `state_version` so unchanged scenes cost zero extra renders).
  `locate` defaults `snapshot_id` to the current turn's presented snapshot and
  supports batching multiple `{target, points}` entries in a single
  `method="pixels"` call with one combined overlay. `robot_state` is seeded from
  Turn 1 for both entry and delegated roles so arm-reset tasks never need to
  re-query `view_env_state(step=0)`, adapts to the connected embodiment (`arms`,
  optional `base` and `torso`), and updates `now_pose` and `located_objects`
  monotonically by `(state_version, measured_at)` so historical lookups,
  unversioned updates, or failed calls never roll them back. Corrections during
  response recovery stay with the current turn. Request parameters and
  registered tool schemas accompany each normal request. The recorder consumes
  the full episode transcript. A role acting only through `action` sees its
  configured stateless window of frames.
- **Loops**: single episode, or an episode sequence that carries programs.

The scene provider uses a supplied `--sam3-url` for segmentation and depth or
calibrated multi-view triangulation for 3D. The Observation ToolPackage
(`envs/observation/toolpackage/`, `--obs-pipeline` or `evoab ob-proxy`) runs SAM3,
FoundationPose and mask-IoU NMS as a proxy in front of the environment and adds
annotated images and detections without changing image size; making it a recipe
capability is tracked in [#12](https://github.com/Elvin-yk/EvoAB/issues/12).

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

## Session verification

All roles in a session share one stop condition. A confirmed finish, terminal
state receipt, exhausted native step budget, cancellation or session deadline
ends planning. The final agent message uses the submitted summary or the stop
reason. Pending model calls and their retries can be cancelled. Queued tools
and each new primitive check the same condition before dispatch. A primitive
already sent keeps its request identity through acknowledgement or reconciliation.
An unresolved receipt leaves the outcome unknown. The environment supplies the
official task result during finalization.

The environment service owns the sampled-image index. Its `GET /samples?start=N`
endpoint returns references to durable manifests and PNGs. The Session emits
one `observation_sampled` event per camera group, including groups collected
inside a multi-step command.

The Session records the environment's original verdict as a `native_outcome`
event when it receives the finish response. It drains outstanding work and
artifact writes, records `run_summary` and `SessionClosed`, and flushes and
closes `trajectory.jsonl`. A session with sufficient evidence records a
pending verification ID in the summary and posts `request_id` and
`trajectory_path` to `/verification/jobs` after the file is closed.
The verifier reads the execution records up to the seal, appends
`verification_completed`, and acknowledges after persisting it. The trajectory
is the source of the result and native outcome for new runs. Studio, replay,
and the Python SDK can still read archives that used separate JSON files.
Repeated requests with the same ID acknowledge the existing verdict.
The stub records the four output fields and labels its response with its backend.

The model receives the task and acceptance criteria, when available, plus the
native outcome fields `task_success`, `score`, and `stop_reason`. The worker
selects up to 32 `ToolCall`, `ToolResult`, `ToolExecution`, and `ErrorEvent`
records across the episode up to `SessionClosed`. This includes `finish`
records as candidates. The worker sends the sampled camera PNGs from shared
storage in batches with their event sequence, native step, and camera labels.
Each subsequent request also receives cited observations from the preceding
review. The worker writes the verdict after the last batch succeeds. It accepts
a JSON verdict only when its event citations resolve to records presented to
the model and its result agrees with `native_outcome.task_success`.
Model and response errors leave the request pending for retry.
The client uses a bounded wait and leaves trajectory append ownership with the worker
after submission.

## Scheduling

The trajectory records the first tool queue snapshot and each subsequent change
to the active queues. Snapshot timestamps and event IDs are excluded from this
comparison. Persisted events retain their original event IDs, so the trajectory
may contain gaps in `event_seq`.

Resource policies determine whether tool executions share an exclusive queue
or run in parallel. Physical actions, `capture_scene` and `finish` share the
`episode` resource. Model-facing calls return completed results. SDK callers can
explicitly submit asynchronous work and retrieve its result through the job API.

| Setting | Values |
|---|---|
| `execution.return_mode` | Session calls use `immediate`; legacy `background` recipes use the same completed-result behavior |
| `execution.resource_scheduling` | `per-resource`, `global-serial` |
| `execution.mode` | `parallel`, or `replanning`: after a failed world-changing action, queued actions are cancelled and new ones are refused until the result is read, the stop is confirmed and a fresh `capture_scene` is taken |

Tools report what an action did in `ToolOutput.action` (`executed` none/some/unknown,
`stopped`, `operator_required`); the executor never reads tool-specific fields.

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

- `RobotEpisodeAdapter` owns lifecycle state, feedback freshness, controller health checks, workspace and per-step bounds, `HoldTarget` resolution (`held_poses_at_dispatch`), IK/self-collision preflight, fault latching (`requires_operator_recovery`), and safe teardown (`hold_or_stop()`).
- Each robot backend plugs in only its System 0 drivers: a `MotionDriver` (IPC to Dora, ROS 2, CAN, Gazebo, or an in-process MuJoCo loop), an optional `KinematicsModel` (FK, IK, and capsule self-collision), an optional decoupled `CameraDriver` (executed off the motion thread via `OwnedAdapter.capture_cameras`), and an optional `TaskEvaluator` (for simulation oracles; omitted on physical robots).
- `run_episode_server()` and `build_hardware_integration_spec()` provide the uniform `--probe` / `--enable-motion` CLI and `PreparedEpisodeSession` registration (`allow_automatic_retry = False`) shared by physical backends such as `r1_lite` and `openarm`.

## Validation

```bash
python scripts/validation/recipe_composition.py     # recipes, roles, experience, run_program
python scripts/validation/tool_composition.py       # tool schemas, visibility, prompts, act combinations
python scripts/validation/move_protocol.py           # unified budgets, tolerances and unchanged motion outcomes
python scripts/validation/uniform_robot_runtime.py  # uniform RobotEpisodeAdapter, OpenArm Dora driver, R1 Lite migration, sim parity
python scripts/validation/body_motion.py            # body tools and receipts; set H1_NATIVE_ROOT for MuJoCo limit checks
python scripts/validation/episode_stop.py           # terminal rounds, queued commands, receipt reconciliation
python scripts/validation/tool_context.py           # model request window, retries and episode replay
python scripts/validation/calvin_actor.py           # CALVIN Hybrid execution against fixture services
python scripts/validation/libero_actor.py           # LIBERO policy observation and native action binding
python scripts/validation/observation_toolpackage.py
evoab methods validate METHOD --benchmark X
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
