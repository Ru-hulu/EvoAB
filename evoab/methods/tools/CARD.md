# Tools

One agent in a persistent session observes the scene, calls tools (`move` for
arm motion, `set_gripper` for gripper operations, `locate`, `capture_scene`, a policy through `actor_act`,
your `@tool` functions) and decides from their feedback. Background tool returns let
reasoning overlap motion.

| | |
|---|---|
| Acts through | `tools` (combine with `code` and `action` in `act`) |
| Tools | All operations supplied by the episode and connected services |
| Context | Original role prompt and latest tool-call batch with its receipts and observations |

## Variations in one line

- RGB-only: `--set inputs.depth=false`
- With a VLA policy as a tool: connect an actor URL and checkpoint (see `examples/recipes/policy.yaml`)
- Compact results and initial RGB: `examples/recipes/clean.yaml`
- Tools and action chunks in one session: `--set 'roles.main.act=[tools,action]'`

## Results

No benchmark numbers recorded in this card yet. Add rows as
`| benchmark | protocol | model | success | tokens/episode | cost/episode | runs |`.
