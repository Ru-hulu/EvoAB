# Benchmarks and robots

How to prepare each environment. Running methods on a prepared environment is in
the [guide](guide.md#run-from-the-command-line); adding a new environment is in
[architecture](architecture.md#extend-evoab).

| Integration | Kind | Prepare with | Control | Notes |
|---|---|---|---|---|
| `robodojo` | Dual-arm ARX X5, Isaac Sim 5.1 | Container or native | Direct, Hybrid (Pi0.5) | 42 tasks, 5 capability dimensions |
| `metaworld` | MetaWorld MT50, MuJoCo | Native (`evoab setup`) | Direct | CPU only; fastest smoke test |
| `libero` | Original LIBERO | Container or native | Direct and Hybrid (Object) | Spatial, Object, Goal, Long, 90 |
| `libero_plus` | LIBERO-Plus perturbations | Container or native | Direct and Hybrid (Object) | |
| `libero_pro` | LIBERO-PRO suites | Container or native | Direct and Hybrid (Object) | `_env`, `_object`, `_swap`, `_task`, `_lan` variants |
| `robotwin` | RoboTwin 2.0 aloha-agilex | Container or native | Direct | `demo_clean`, `demo_randomized` |
| `rmbench` | Memory-dependent dual-arm | Native | Direct | |
| `calvin` | CALVIN Panda | Container or native | Direct | One task per episode |
| `robolab` | RoboLab DROID, Isaac Sim | Native service | Direct, Hybrid | No automatic setup |
| `dexjoco` | Panda/Allegro, MuJoCo | Native + actor | Hybrid only | `pick_bucket` |
| `behavior` | R1Pro mobile manipulation | Adopt native | Hybrid only | Experimental |
| `isaaclab_arena` | G1 humanoid | Adopt native | Hybrid only | Experimental |
| `navila` | Go2 navigation | Native + actor bridge | Hybrid only | Experimental |
| `arx_one`, `piper_x` | Real dual-arm robots | Operator setup | Direct | See [real robots](#real-robots) |

## Preparing a runtime

The CLI never imports simulators. Each environment runs as its own service, in
its own interpreter or container, prepared once and reused.

**Container (recommended).** Studio: 设置 → 评测集 → 部署, or:

```bash
evoab benchmarks check                       # Docker, GPU containers, disk, model presets
evoab benchmarks prepare robodojo --container
evoab run --integration robodojo --deploy local --container --task stack_bowls …
```

Public upstream images are pulled by digest; others are built locally from a
pinned recipe. Nothing is hosted by EvoAB. Builds pick package and model mirrors
automatically when Hugging Face is unreachable; set `PIP_INDEX_URL`,
`HF_ENDPOINT` and similar variables to override, or
`EVOAB_CONTAINER_BUILD_PROXY=1` to forward the host proxy. An image archive made
with `docker save` can be imported from Studio instead of building. 卸载 removes
a Docker deployment.

**Native.** `evoab setup --integration X` creates an isolated runtime under
`~/.cache/evoab` (or `--cache-dir`) with the pinned source, assets and a
matching `evoab-runtime`. `--python` selects the base interpreter; RoboDojo
requires Python 3.11.

**Adopt an existing installation** without modifying it:

```bash
evoab setup --integration robodojo --runtime-python /path/to/venv/bin/python --native-root /path/to/RoboDojo
```

**Services** for `--env-url` runs, Hybrid actors and perception:

```bash
evoab deploy env --integration robodojo --task stack_bowls --gpu 0   # :18760
evoab setup --service actor --profile robodojo_pi05 && evoab deploy actor --profile robodojo_pi05 --gpu 1   # :18761
evoab setup --service sam3 && evoab deploy sam3 --gpu 2              # :18762
```

Hybrid runs pass `--action-model-url` and `--action-model-checkpoint-sha256`;
SAM3 runs pass `--sam3-url`, otherwise `--no-sam3`. Each environment service
serves one prepared episode. Services bind localhost and have no internet-facing
authentication: run them on trusted machines.

## RoboDojo

Dual-arm ARX X5 in Isaac Sim 5.1 from the pinned official checkout
([provenance](../evoab/integrations/robodojo/SOURCE.md)). The container build
needs the NVIDIA Isaac Sim EULA accepted (`--accept-license 'NVIDIA Isaac Sim EULA'`)
and about 38.5 GiB of assets.

- **Tasks.** 42 tasks in five dimensions: generalization 12, memory 6,
  precision 8, long-horizon 8, open 8. Each generalization task also has a
  `<task>_random` config with a changed initial arrangement, so 54 configs run
  (`evoab/integrations/robodojo/tasks.py`).
- **Seeds and layouts.** An episode is one frozen layout
  `Assets/Eval_Layout/RoboDojo/arx_x5/<seed>/<task>_<layout>.json`. `--seed`
  (0, 1, 2) picks the official evaluation set and `--layout-id` the scene in it;
  the official evaluation runs 25 layouts per generalization config and 50 per
  other task in each seed. Both default to 0 and are recorded in the run.
  `--layout FILE` selects any layout file directly.
- **Observations.** Depth is captured by default. The RUA paper's RGB-only
  setting is `--no-depth` on the environment (`run --deploy local`, `deploy env`);
  calibration stays, and `locate` triangulates from two calibrated views.
- **Task supplements.** `--include-extra-task-requirements` appends short task
  clarifications; off by default, as in the official Agent Track rules.
- **Hybrid.** Pi0.5 through the `robodojo_pi05` actor profile; the VLA reviewer
  is on by default (`--no-vla-review` to disable).

## MetaWorld

MetaWorld MT50 (`metaworld==3.1.1`) through the shared Direct tools. Prepare with
`evoab setup --integration metaworld`; tasks are named like `reach-v3`. It needs
no GPU or Docker, so it is the quickest check that a method runs end to end.

## LIBERO, LIBERO-Plus, LIBERO-PRO

Three separate runtimes; never install stock LIBERO and its forks in one interpreter.

- **LIBERO**: public image; suites Spatial, Object, Goal, Long (`libero_10`) and
  `libero_90`, with official starting states selected by `--init-state-index`.
- **LIBERO-Plus**: local container build, or adopt a native checkout of the pinned
  [LIBERO-plus](https://github.com/sylvestf/LIBERO-plus) with
  `--runtime-env MUJOCO_GL=egl`. Setup verifies the revision, unmodified files and
  `robosuite==1.4.0`. Studio groups tasks by suite and perturbation.
- **LIBERO-PRO**: public image, or the pinned
  [LIBERO-PRO](https://github.com/Zxy-MLlab/LIBERO-PRO) natively. The four base
  suites and their `_env`, `_object`, `_swap`, `_task`, `_lan` variants are
  admitted; initial states must exist for the exact task.

```bash
evoab run --integration libero_pro --deploy local --container --runtime-profile libero_object \
  --task pick_up_the_cream_cheese_and_place_it_in_the_basket --recipe direct_policy --model my-model --no-sam3
```

Rerunning setup rescans an installation and replaces its task catalog.

### LIBERO Object with FLOWER

The original LIBERO Object suite supports the shared Hybrid `actor_act` tool
with [FLOWER LIBERO Object](https://huggingface.co/mbreuss/flower_libero_object).
Use the checkpoint snapshot `6353955e81eec05bdb084572ad204898cecd1950`
and FLOWER source at `acb32ee85719e51aa94139b184c64b1b29f11d33`.
Start the actor service with a TOML configuration:

```toml
backend = "flower"
native_root = "/path/to/flower_vla_calvin"
checkpoint = "/path/to/flower_libero_object/model.safetensors"
checkpoint_sha256 = "<SHA-256 of model.safetensors>"
config_sha256 = "<SHA-256 of config.yaml beside the checkpoint>"
florence_root = "/path/to/Florence-2-large"
device = "cpu"
policy_rng_seed = 0
```

Run `python -m evoab.services.actor.server --config flower.toml` in the
FLOWER environment with the EvoAB HTTP dependencies installed. Set
`device = "cuda"` if CUDA is available.

Run the original LIBERO service with `--suite libero_object --flower
--settle-steps 5` to use its native OpenGL camera observations at 224×224.
Published RGB stays upright for Direct tools. The policy binding restores the
OpenGL pixel order expected by FLOWER. Policy deltas and Direct pose commands
go through the same Panda OSC controller and native task success check.

`scripts/evaluation/libero.py screen` takes the pinned native checkout, a
native service Python with `robosuite==1.4.0`, and the checkpoint SHA-256.
It checks the ten official Object tasks, trying additional official
initial-state indices for tasks that fail. Use `--target-passes 1` for
preflight. Run `replay` with the resulting ten-case manifest and an Agent
model preset. Replay verifies reset identity and records the native verdicts
and failed mixed episode traces. Follow the native LIBERO deployment's EGL
and trusted official initial-state file settings when launching the runner.

For LIBERO-Plus Object, use the same actor service and select the
`libero_plus` integration. Native Plus Hybrid episodes use 256×256 RGB
so the upstream perturbations retain their intended pixel scale. FLOWER
applies its own resize after receiving the observation. Launch the Plus
server with `--suite libero_object --flower` and use
`scripts/evaluation/libero.py --integration libero_plus` for screening
and replay. Screening selects official language perturbations from distinct
underlying Object tasks. It records the native task name, language
instruction, seed, state index, state hash and both image hashes. All
evaluation modes use the Plus server's native success check.

LIBERO-PRO uses the same FLOWER actor for the released Object perturbation
suites `libero_object_lan`, `libero_object_swap`,
`libero_object_object`, and `libero_object_task`. The native service
uses the language instruction parsed by the simulator from the perturbed BDDL,
since some perturbations retain the original filename while changing the task.
Start it with `--flower`, or select one of these suites with an action model
URL in a managed run. Use `scripts/evaluation/libero.py --integration libero_pro`
to screen and replay. Screening tries language variants first and selects
distinct underlying tasks. Replay verifies the BDDL hash, instruction,
initial-state hash, and images against screening.

## RoboTwin 2.0 and RMBench

**RoboTwin** (`aloha-agilex`, `demo_clean` / `demo_randomized`): local container
build with the pinned revision, PyTorch 2.8 / CUDA 12.8, SAPIEN 3.0.0b1, mplib
0.2.1 and CuRobo 0.7.8 compiled for SM 8.0–12.0. Natively, run
`python -m evoab.integrations.robotwin.server --native-root … --task … --seed …`
from a runtime with the official assets. The upstream expert admits each seed
first; a rejected seed is a setup exclusion, not an agent failure.

**RMBench** (memory-dependent tasks): native only, from the pinned
[RMBench](https://github.com/RoboTwin-Platform/RMBench) checkout with its own
Hugging Face assets; start `python -m evoab.integrations.rmbench.server …` and
connect with `--env-url`.

## CALVIN

Public image with the pinned `calvin` and `calvin_env` revisions; Studio runs
scene D with the native scene reset and 360 steps, one task per episode. Natively,
`python -m evoab.integrations.calvin.server --native-root … --benchmark-root …
--scene D --scene-reset --task open_drawer`.

## RoboLab

Single-DROID RoboLab 0.3.1 on Isaac Sim 5.1 / Isaac Lab 2.3.2 (Direct and Hybrid
joint policies). There is no automatic setup: prepare RoboLab with its assets
(materialize Git LFS), install `.[robolab]` into the simulator's Python, start
`scripts/deploy/services/robolab/start_environment.sh --task … --seed …
--output-dir NEW_DIR`, and connect with `--env-url`. Each service owns one episode.

## Hybrid-only environments

These expose scene, skill, `actor_act` and finish tools, no Direct motion, and
default to `agent_policy`.

- **DexJoCo**: MuJoCo Panda/Allegro, `pick_bucket` with the public DexJoCo-Pi05
  weights. `evoab setup --integration dexjoco` and
  `evoab setup --service actor --profile dexjoco_pick_bucket`.
- **BEHAVIOR** (experimental): R1Pro on BEHAVIOR-1K v3.9.4 / Isaac Sim 5.1;
  adopt a prepared installation, `turning_on_radio` with the official Pi0.5 example.
- **IsaacLab Arena** (experimental): G1 `galileo_g1_locomanip_pick_and_place` with
  a GR00T N1.6 actor (`arena_g1_gr00t`); simulator and actor use separate runtimes.
- **NaVILA** (experimental): Go2 navigation on NaVILA-Bench; episodes are
  `episode:<index>`; profiles `isaac41` (default) and `isaac51`.

Each integration's `SOURCE.md` pins the sources, assets and weights it was
validated with.

## External evaluators

Some methods run another project's complete agent against an EvoAB episode; the
recipe cannot change their roles or tools.

- **`rua_upstream`**: the original uni-robot-agent 0.2.0 on RoboDojo. Put the
  upstream source in `rua/source/`, create `rua/venv` and
  `pip install -e rua/source` into it (or set `EVOAB_RUA_PYTHON`). Studio checks
  the model preset before launching. The paper setting runs natively as `rua`.
- **`q0_preview_upstream`**: Qoo Tech's Q0-Preview on RoboDojo. Setup, credentials
  and validation evidence are in its
  [card](../evoab/methods/q0_preview_upstream/CARD.md).

## Real robots

Starting a robot controller is a physical action: clear the workspace first.
Real robots run as an environment service in front of a device process that
owns the hardware; the agent reaches them through the same tools as simulation.

- **ARX ONE** (two ARX X5 arms, three RealSense D405): operator commands, layout
  and the new-machine deployment (third-party binaries, site configuration,
  calibration) are in its [README](../evoab/integrations/arx_one/README.md) and
  [deployment manual](../evoab/integrations/arx_one/DEPLOYMENT.md).
- **Piper-X** (CAN arms, RealSense): see its [README](../evoab/integrations/piper_x/README.md).

A shared IK interface for adding arms is tracked in
[#18](https://github.com/Elvin-yk/EvoAB/issues/18).
