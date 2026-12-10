"""Smoothly move both OpenArm 2.0 arms to a relaxed, high-manipulability ready pose."""

from __future__ import annotations

import math
import time
from pathlib import Path

from robot_runtime.openarm_ik import fk, step

from evoab.embody.openarm.dora_driver import OpenArmDoraDriver
from evoab.embody.openarm.hardware_server import load_hardware_config
from evoab.embody.runtime.contracts import ArmStepTarget, DriverStepCommand

READY_JOINTS = {
    "left": [0.10, -0.20, 0.25, 0.95, -0.20, -0.10, 0.00],
    "right": [-0.35, 0.10, -0.10, 1.00, -1.30, 0.05, 0.25],
}


def main() -> None:
    cfg = load_hardware_config(Path("hardware_v2.local.toml"))
    driver = OpenArmDoraDriver(cfg.arms)
    try:
        s0 = driver.read_state(fresh=True)
        q0 = {side: list(s0.arms[side].joints) for side in ("left", "right")}
        steps = 15
        for k in range(1, steps + 1):
            alpha = k / steps
            arms = {}
            for side in ("left", "right"):
                q = [q0[side][i] * (1.0 - alpha) + READY_JOINTS[side][i] * alpha for i in range(7)]
                arms[side] = ArmStepTarget(pose=None, joints=q, gripper=0.0, send_gripper=False, held=False)
            rec = driver.execute_step(DriverStepCommand(arms=arms, frame_id="arm_origin"))
            if not rec.accepted:
                raise RuntimeError(f"Step {k} failed: {rec.error or rec.diagnostics}")
            time.sleep(0.05)

        s1 = driver.read_state(fresh=True)
        q_left = list(s1.arms["left"].joints)
        p_left = fk("left", q_left)
        print("Left ready FK :", [round(x, 4) for x in p_left])
        print("Right ready FK:", [round(x, 4) for x in fk("right", list(s1.arms["right"].joints))])

        # 立刻验证从 ready pose 往前伸 15 cm 的 IK 收敛情况
        tgt = [p_left[0] + 0.15, p_left[1], p_left[2], *p_left[3:]]
        q_test = q_left
        for it in range(1, 5):
            q_test = list(step("left", q_test, tgt))
            p_test = fk("left", q_test)
            pos_err = math.dist(p_test[:3], tgt[:3]) * 1000.0
            dot = abs(sum(a * b for a, b in zip(p_test[3:], tgt[3:])))
            rot_err = 2 * math.acos(min(1.0, dot))
            print(f"  +15cm IK iter {it}: pos_err={pos_err:5.1f} mm, rot_err={rot_err:.3f} rad")
    finally:
        driver.close()


if __name__ == "__main__":
    main()
