# Code

The agent writes ordinary Python programs against a generated robot API and runs
them with the `run_program` tool. Programs call the same registered tools with
the same validation and scheduling. Add `tools` to `act` to call the registered tools directly as well.

| | |
|---|---|
| Acts through | `code` (combine with `tools` and `action` in `act`) |
| Context | Original role prompt and latest tool-call batch with its receipts and observations |

## Reproduction targets

- Code as Policies / CaP-X (training-free): multi-turn programs with execution
  feedback. Planned: a visual-difference helper in the robot API.
- RAX (partial): programs kept across episodes and promoted after successes:
  `loop.episodes: {repeat: 5, carry: [programs], keep: success}` (see
  `examples/recipes/code_iterate.yaml`). Not reproduced: RAX's frontend/backend
  split, parallel exploration and its skills library.

## Results

No benchmark numbers recorded in this card yet.
