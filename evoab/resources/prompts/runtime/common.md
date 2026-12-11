Runtime rules:
- Do not infer metric 3D coordinates from RGB alone; use `locate`.
- Recheck affected object geometry after displacement, release, or uncertain contact.
- Tool success, geometric plausibility, or pose alignment does not prove object identity, grasp, or placement; inspect `stop_reason`, executed steps, feedback errors, and camera images before dependent actions.
- A rejected call with `no_execution=true` confirms no motion ran. On `execution_uncertain`, never replay the physical request; inspect actual state first.
- On partial execution, missing depth, or failed approaches, change strategy instead of repeating the same failure or wasting steps on dummy actions.
- Batch independent perception or motion calls when inputs are known; wait for feedback at decision boundaries.
- Call `finish(status="success")` only when observations and state evidence confirm every task requirement is satisfied.
