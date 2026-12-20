#!/usr/bin/env python3
"""QP 微分 IK 的无头演示：把左 TCP 目标向外移动，运行 IK 并打印结果。

运行方式（isaaclab 环境，含 Pinocchio/OSQP）：

    PYTHONPATH=/home/yun/Project/Robot/luna_wbc \\
    /home/yun/Anaconda3/bin/conda run -n isaaclab python scripts/demo_ik.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pinocchio as pin

from wbc.controller import PinocchioRobot
from wbc.ik import WholeBodyIK


ROOT = Path(__file__).resolve().parent.parent
URDF = ROOT / "models" / "source" / "gento_luna.urdf"


def main() -> None:
    robot = PinocchioRobot(URDF)
    ik = WholeBodyIK(robot)
    model, data = robot.model, robot.data

    # 初始构型与当前左右 TCP 位姿。
    q = np.zeros(robot.nv)
    robot.update(q, np.zeros(robot.nv))
    fid_l = robot.frame_ids["left_ee"]
    fid_r = robot.frame_ids["right_ee"]
    pos_l0 = data.oMf[fid_l].translation.copy()
    pos_r0 = data.oMf[fid_r].translation.copy()
    quat_l = pin.Quaternion(data.oMf[fid_l].rotation).coeffs()[[3, 0, 1, 2]]
    quat_r = pin.Quaternion(data.oMf[fid_r].rotation).coeffs()[[3, 0, 1, 2]]

    # 目标：左末端向外够取 18 cm，右末端保持原位。
    goal_l = pos_l0 + np.array([0.18, -0.12, 0.0])
    ik.update_targets_from_mocap(goal_l, quat_l, pos_r0, quat_r)

    max_solve_ms = 0.0
    for _ in range(800):  # 0.005 s * 800 = 4 s
        q, qd, info = ik.step(q)
        max_solve_ms = max(max_solve_ms, info["solve_time_ms"])

    robot.update(q, np.zeros(robot.nv))
    err_l = np.linalg.norm(goal_l - data.oMf[fid_l].translation)

    print("QP 微分 IK 演示（固定底盘 26 DoF）")
    print(f"左 TCP 位置误差        : {err_l:.4f} m")
    print(f"躯干关节角度（deg）    : {np.degrees(q[:6]).round(2)}")
    print(f"质心投影 (x, y)        : {info['com_xy'].round(4)}")
    print(f"质心边界 x             : {ik.com_bound_x}")
    print(f"质心边界 y             : {ik.com_bound_y}")
    print(f"最大关节速度（rad/s）  : {np.max(np.abs(qd)):.4f}")
    print(f"单步求解最大耗时       : {max_solve_ms:.3f} ms")


if __name__ == "__main__":
    main()
