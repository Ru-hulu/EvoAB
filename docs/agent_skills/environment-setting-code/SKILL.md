---
name: environment-setting-code
description: Use a RoboDojo subtask description and a successful reference trajectory segment for that subtask to define reinforcement learning stages and sample their start and terminal states in simulation. Produce taskname_subname_RLSetting.json.
---

# EnvironmentSettingCode

Use this skill in the Coding Agent that prepares RoboDojo training inputs.
Take the subtask description, a successful reference trajectory segment for
that same subtask, and the requested sample counts.

## Define the stages

- Split the successful reference into complete atomic actions. Each action
  becomes a stage with a success condition that can be checked on its own.
- Define entry, success, and failure conditions using geometry, grasp, or
  contact relationships. Set thresholds and coordinate frames from the task
  and reference.
- Prefer sparse rewards. Award +1 once when the stage succeeds and −1 once
  when it explicitly fails. Give 0 on other steps. A dense reward can use
  reduction in a measured geometric error.

## Sample states in RoboDojo

Stratify the randomization of relevant object poses within the task's allowed
ranges. Record each layout under `environment.scenes` with a `scene_id`.
In `environment.sampling`, set `scene_count` to at least 20 distinct layouts.
Under `per_scene_per_stage`, set `start_states` and `terminal_states` to at
least 50 valid points each for every layout and stage.

Write and run a RoboDojo sampling script. For each layout and stage, sample
the start and terminal sets separately. Stratify the reachable task space by
end-effector position and orientation relative to the relevant objects.
Prioritize uncovered or sparse regions. Use the stage's position and angle
tolerances to set a minimum separation between poses. Record points with
valid contacts in `start_states` when they meet the entry condition, or in
`terminal_states` when they meet the success condition. Each sample stores
numeric robot joint angles and gripper opening, plus its `scene_id`.

For a sample used to reset to a stage boundary, set `reset_ref` to the path
of its saved RoboDojo snapshot, relative to the setting JSON directory. The
snapshot must restore the object poses and grasp at that boundary. Reuse a
terminal sample as the next stage's start when it meets that stage's entry
condition in the same scene and its boundary state can be restored. Check
sample counts for each scene and stage. Report any shortfall and its main
rejection reasons, and mark the setting `draft`.

## Prepare the training adapter

Write `taskname_subname_adapter.py` beside the setting and record its relative
path in `training.adapter`. Use the [RoboDojo training binding](../../benchmarks.md#robodojo-training)
to implement the stage conditions, rewards, observations, actions and state
restoration. Check the start and terminal samples with the same conditions the
trainer will use. Save a terminal snapshot when the recorded state and layout
alone cannot reconstruct that boundary.

## Write the setting

Save the setting as `taskname_subname_RLSetting.json`.
The [RLSetting template](assets/stack_bowls_place_bowl_RLSetting.json) shows
the output structure and sample counts with synthetic data marked `draft`.
Its `reset_ref` and `training.adapter` values are `null`. Use a JSON parser to
inspect its metadata and a few sample points.

- `task`, `subtask`, and `status` identify the task and readiness.
- `environment` holds the RoboDojo scene, sampling counts, and object layouts.
- Top-level `state_format` defines joint order, gripper scale, pose
  components, coordinate frames, and units.
- `stages` lists actions in execution order. Each stage includes `stage_name`,
  `entry_condition`, `success_condition`, `failure_condition`, explicit
  `start_states` and `terminal_states` arrays, and a short `reward_rule`.
- `training.rounds` lists each round's `start_stage` and `end_stage`. Start
  from the final stage. Each round starts one stage earlier and trains
  through the same final success condition.

Read the JSON back and check counts, scene IDs, sample values, pose coverage,
boundary conditions, and adjacent-stage handoffs. Mark the setting `ready`
after checking it with the adapter. Mark illustrative sample data
`synthetic_example` and its setting `draft`.
