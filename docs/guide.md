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
tmux new-session -d -s evoab-studio "evoab studio --runs-root ~/evoab-runs --port 8770"
```

Open `http://<host>:8770`. The header shows the commit Studio runs and turns
amber when that build has local changes or was updated while the page was open.
**发起任务** picks benchmark, task, method and model; **运行记录** replays runs step by step with token
cost; **设置** manages models and benchmark runtimes. Every Studio action is also
a command (`evoab runs launch|list|trace|stop`, `evoab benchmarks list|tasks`,
add `--json`); the HTTP API is at `/openapi.json`. Studio is frozen while new
capabilities land in the CLI, recipes and SDK first.

## Run from the command line

One `evoab run` is one episode. The split is strict:

- **The recipe says how the agent works**: what it is given (`inputs`), how it
  acts (`act`: tools, code, action), which tools and options it has, its context, budget
  and loop. Change it in the YAML or for one run with `--set PATH=VALUE`.
- **The command line says which run**: benchmark, task and scene, where the
  environment and services run, which model, and where output goes.

EvoAB starts the benchmark's container for the episode and stops it afterwards;
you never start environments or pass their addresses yourself.

```bash
evoab run --benchmark calvin --task open_drawer \
  --recipe tools --model my-model --output-dir ./runs --monitor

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
| `--episode-timeout-s`, `--output-dir`, `--experience-dir`, `--monitor` | Wall-clock budget, outputs, live console |
| `--debug` | Verbose logs and raw model requests in the run record; never changes what the agent sees or does |
| `--validate-config`, `--print-config` | Check or print the resolved configuration offline |

`evoab run --benchmark X --help` lists everything.

**Outcomes.** Tool success, agent completion and task success are separate. The
agent ends with `finish`, which returns an acknowledgement; the environment
decides success and the agent never sees the verdict.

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
| `[code]` | Runs programs with `run_program`; only skill reading stays a direct call |
| `[action]` | No session: each inference is one stateless request that must return an action chunk (Astranomy's Direct form) |
| `[tools, code]` | Calls tools directly or runs programs that call them |
| `[tools, action]`, `[code, action]`, `[tools, code, action]` | The chunk tool (`emit_eef_actions` and similar) is one more call; its result has the measured state and current images |

A recipe has **inputs**, one or more **roles** and the **loop** connecting them.

```yaml
id: tools_and_policy
label: Tools and a VLA policy
inputs: {depth: false}                 # optional; null keeps the environment's default
roles:
  main:
    act: [tools]
    capabilities:
      - skills
      - {id: scene, tools: [view_env_state, capture_scene], options: {segmentation: false}}
      - {id: hybrid, tools: [actor_act], options: {review: false}}
      - episode
    max_turns: 0
loop: {entry: main}
execution: {return_mode: immediate}
```

| Part | Settings |
|---|---|
| `inputs` | `depth` (applied when EvoAB starts the environment) |
| Role `act` | Any of `tools`, `code`, `action`; `action` settings (`representation`: `abs_eef`, `delta_eef`, `joint_abs`; `horizon`, `step_limits`, and `history` when acting only through action) |
| Role `capabilities` | Tool modules, optionally narrowed (`tools`) and configured (`options`); `{id: X, optional: true}` is skipped where missing. `scene` has `segmentation` (SAM3 for `locate`); `hybrid`, the policy tool, has `binding` and `review` |
| Role `prompt`, `max_turns`, `brain` | Method instructions, turn budget, an optional model preset or effort for this role |
| `loop` | Entry role; `episodes.repeat`, `carry: [skills]` or `[programs]`, `keep: success\|always` |
| `execution` | Return mode, resource scheduling, replanning ([architecture](architecture.md#scheduling)) |

Every built-in `method.yaml` writes out its settings with a comment on each, so
reading the file is the documentation. Change a value in a copy of the file, or
for one run with `--set` and the value's dotted path; capabilities are addressed
by id and values are read as YAML:

```bash
--set 'roles.main.act=[tools,action]'
--set 'roles.main.action.horizon=[16,32]'
--set 'roles.main.capabilities.gripper.tools=[move,hold]'
--set inputs.depth=false
```

**Your own tools.** A Python function marked `@tool` is an agent tool: the
docstring is the description the model sees, type hints are the arguments, and
the first parameter, `robot`, calls the episode's other tools. Select the file
with the `user_tools` capability; it works with any environment and way of acting.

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
capabilities: [skills, scene, gripper, episode, {id: user_tools, options: {file: my_tools.py}}]
```

A tool returns text, a dict, a PIL image or `(text, [images])`; a failing inner
call reaches the model as this tool's error. See `examples/tools/lift.py`.

`delegate` exposes other roles as `delegate_<role>(instruction)`: the role runs
with its own brain, ways of acting and tools against the same episode and returns a
report. Validation is offline and strict: unknown fields, unreachable roles and
missing capabilities fail before anything starts.

```bash
evoab methods list --benchmark calvin         # ids and where each method.yaml lives
evoab methods components --benchmark calvin
evoab methods validate ./my_method.yaml --benchmark calvin
```

### Built-in method zoo

<!-- method-zoo:start -->

| Method | Paradigm | Paper / project | Status | Benchmarks run | Best result |
|---|---|---|---|---|---|
| [`action`](../evoab/methods/action/CARD.md) | `action` | [Astranomy: an empirical study of GPT-6 Astra as a native robot policy](<https://research.nvidia.com/labs/srl/projects/astranomy/>) | builtin | — | — |
| [`code`](../evoab/methods/code/CARD.md) | `code` | [Code as Policies](<https://arxiv.org/abs/2209.07753>)<br>[CaP-X: benchmarking and improving coding agents for robot manipulation](<https://arxiv.org/abs/2603.22435>) | builtin | — | — |
| [`tools`](../evoab/methods/tools/CARD.md) | `tools` | — | builtin | — | — |

<!-- method-zoo:end -->

For each method, add EvoAB measurements to the `## Results` table in its
`CARD.md`. Give each result a benchmark name and a success percentage, for
example `75%`. Leave the table empty until results are available. The summary
uses the highest recorded success percentage and names its benchmark.

Regenerate the README and guide with `python scripts/method_zoo.py`. Run
`python scripts/method_zoo.py --check` to validate the cards and check that both
tables are current.

**Add a method**: copy the closest `method.yaml` or example recipe, choose `act`
and capabilities, put instructions in `prompt.append`, record the paper in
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

The `move` tool also supports stationary arm and gripper operations. To hold all
arms, call `move` with optional `steps` and no targets. To grasp or release,
provide `targets` with the arm name and `gripper: "close"` or
`gripper: "open"`, leaving out the pose. For example,
`{"targets":[{"arm":"left","gripper":"open"}],"steps":6}` opens the left
gripper while holding both arms. The controller resolves held poses at dispatch
on the R1 Lite hardware service. Existing recipes and SDK calls should replace
standalone `grasp`, `release`, and `hold` calls with these `move` arguments.

## Results

Each run writes a directory under `--output-dir`. The append-only
`trajectory.jsonl` holds run events, the native outcome, the run summary
(including aggregated `usage` and `usage_by_source` across agent rounds, Direct
inferences, delegated roles, chunk reviews and observation auto-prompting), and
the verification verdict (with its own `usage` when model-backed verification
is enabled). Each new record begins with a readable
English `label`, such as `Tool · move · Receipt` or `Verification Result`.
The `type` field identifies the event schema. For `AgentActivity`, the original
activity title is stored as `activity_label` in new records. Older runs may
store it in `label`. The directory also contains `recipe.json`,
`effective_prompt.md` and `tools.json` (the agent's prompt and tools), content-addressed `images/` and
`artifacts/`, `roles/NNN_<role>/` for delegations and `direct/` for action-chunk
requests. `evoab replay ./runs` replays saved runs in the browser without a model.

To exercise the verifier transport, start the stub in a separate terminal with
a shared directory containing the session files and environment image archive.

```bash
python -m evoab.servers.verifier.server --runs-root ./outputs --port 18780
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
python -m evoab.servers.verifier.server --runs-root ./outputs --model-preset verifier-api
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
print(result.task_success)
```

`Session(SessionConfig(...))` gives direct access to the episode's tools;
`pull_image(ImageConfig(benchmark=...))` and `deploy(DeploymentConfig(...))` pull a benchmark image and start its container. Examples are in
[`examples/sdk/`](../examples/sdk/).
