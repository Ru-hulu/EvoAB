---
name: subtask-rl-detection
description: Use a successful RoboDojo demonstration and failed runs of the same task scene to identify slow or failure-prone subtasks worth training as local policies. Produce a JSON handoff for EnvironmentSettingCode.
---

# SubtaskRLDetection

Read a successful demonstration and multiple failed `trajectory.jsonl` runs
from the same RoboDojo task scene, along with their referenced images. Include
other successful runs when available to compare segment durations.

## Identify candidate subtasks

1. Split the successful demonstration into coherent subtasks. Give each a
   clear entry state, local goal, and observable completion condition. Keep
   actions serving the same local goal together.
2. Apply the same entry and completion conditions to every run. Use timestamps
   and images to identify where failed runs stop or retry. Keep retries within
   their subtask. Compare elapsed times in successful runs to find the
   longest segments.
3. Assess whether a local policy could improve each slow or failure-prone
   subtask. Favor candidates with a reproducible entry state, a measurable
   outcome, and evidence that changing local actions can improve the result.

## Write the subtask descriptions

Save the selected candidates as a JSON array in `taskname_subtasks.json`.
Each candidate includes these fields.

- `task_scene`, `subtask_name`, and `objects` identify the RoboDojo scene,
  the subtask, and the relevant simulated objects.
- `description` states the entry state, local goal, and completion condition.
- `success_reference` records the `trajectory_file`, `start_frame`, and
  `end_frame` for the same subtask in a verified successful reference.

Pass the JSON and the referenced successful trajectory segments to
[EnvironmentSettingCode](../environment-setting-code/SKILL.md).
