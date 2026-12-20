"""双臂末端笛卡尔控制接口，供路径规划器接入。

路径规划通常只需要两件事：

  1. 读取左右 TCP 当前位姿（作为规划的起点）；
  2. 每个控制周期写入左右 TCP 的目标位姿（规划器自行插值/限速）。

本模块把这两件事封装成一个 ``DualArmEEInterface``：它持有左右 TCP 的目标
位姿，并在 ``apply()`` 里把目标同时推给 WBC（力矩层）和 IK（速度参考层）。
规划器不需要关心底层 QP、拖拽层或 mocap 的细节，只需每步 ``set_pose`` 然后
``apply``。接口默认关闭，不干扰现有的 mocap 拖拽交互；调用 ``enable()`` 后
才接管末端目标。

位姿约定与 MuJoCo/mocap 一致：位置为世界系米，四元数为 ``(w, x, y, z)``。
"""

from __future__ import annotations

import numpy as np
import pinocchio as pin


_SIDES = ("left", "right")


class DualArmEEInterface:
    """双臂 TCP 笛卡尔目标接口。"""

    def __init__(self, robot, controller, ik):
        self.robot = robot
        self.controller = controller
        self.ik = ik
        self.enabled = False

        # 夹爪开合缓存（归一化 0..1），0 = 全开、1 = 全闭。
        self.gripper = {"left": 0.0, "right": 0.0}

        # 目标位姿缓存：世界系位置 + (w,x,y,z) 四元数。
        self.position = {"left": np.zeros(3), "right": np.zeros(3)}
        self.quaternion = {
            "left": np.array([1.0, 0.0, 0.0, 0.0]),
            "right": np.array([1.0, 0.0, 0.0, 0.0]),
        }
        # 用当前 TCP 位姿初始化缓存，避免未 set 时跳到原点。
        for side in _SIDES:
            pos, quat = self.get_pose(side)
            self.position[side] = pos
            self.quaternion[side] = quat

    # ---- 状态查询 ----
    def get_pose(self, side: str):
        """返回指定 TCP 在世界系的当前 ``(position, quat_wxyz)``。

        读取的是 Pinocchio ``data.oMf`` 里最后一次正运动学更新后的位姿，
        调用前需要先 ``robot.update(q, v)``（main 循环每个仿真步都会做）。
        """
        self._check_side(side)
        fid = self.robot.frame_ids[f"{side}_ee"]
        oMf = self.robot.data.oMf[fid]
        pos = oMf.translation.copy()
        coeffs = pin.Quaternion(oMf.rotation).coeffs()  # (x, y, z, w)
        quat = np.array([coeffs[3], coeffs[0], coeffs[1], coeffs[2]])
        return pos, quat

    # ---- 目标设置 ----
    def set_pose(self, side: str, position, quaternion_wxyz):
        """设置单侧 TCP 的完整目标位姿（位置 + 姿态）。"""
        self._check_side(side)
        self.position[side] = self._as_vec3(position)
        self.quaternion[side] = self._as_quat(quaternion_wxyz)
        return self

    def set_position(self, side: str, position):
        """只改单侧 TCP 目标位置，保持当前目标姿态不变。"""
        self._check_side(side)
        self.position[side] = self._as_vec3(position)
        return self

    def set_orientation(self, side: str, quaternion_wxyz):
        """只改单侧 TCP 目标姿态，保持当前目标位置不变。"""
        self._check_side(side)
        self.quaternion[side] = self._as_quat(quaternion_wxyz)
        return self

    def set_both(self, left_position, left_quat_wxyz,
                 right_position, right_quat_wxyz):
        """同时设置左右 TCP 目标位姿，路径规划每步常用。"""
        self.set_pose("left", left_position, left_quat_wxyz)
        self.set_pose("right", right_position, right_quat_wxyz)
        return self

    def set_both_positions(self, left_position, right_position):
        """只改左右 TCP 目标位置，保持姿态不变。"""
        self.set_position("left", left_position)
        self.set_position("right", right_position)
        return self

    # ---- 夹爪开合 ----
    def set_gripper(self, side: str, opening: float):
        """设置单侧夹爪开合量，0 = 全开、1 = 全闭。"""
        self._check_side(side)
        self.gripper[side] = float(np.clip(opening, 0.0, 1.0))
        return self

    def set_grippers(self, left_opening: float, right_opening=None):
        """同时设置左右夹爪开合量；省略右侧时两侧一致。"""
        if right_opening is None:
            right_opening = left_opening
        self.set_gripper("left", left_opening)
        self.set_gripper("right", right_opening)
        return self

    def open_grippers(self):
        """双爪全开。"""
        return self.set_grippers(0.0)

    def close_grippers(self):
        """双爪全闭。"""
        return self.set_grippers(1.0)

    def apply_grippers(self):
        """把缓存的开合量下发给 WBC 与 IK 的姿态任务。

        与末端位姿不同，开合量不依赖 enabled 开关，键盘/规划器随时可用。
        """
        self.controller.set_gripper_targets(
            self.gripper["left"], self.gripper["right"]
        )
        self.ik.set_gripper_targets(
            self.gripper["left"], self.gripper["right"]
        )

    # ---- 开关与下发 ----
    def enable(self):
        """接管末端目标；此后 main 循环用本接口的目标取代 mocap/拖拽目标。"""
        self.enabled = True
        return self

    def disable(self):
        """交还控制权，恢复 mocap/拖拽目标。"""
        self.enabled = False
        return self

    def apply(self):
        """把缓存的目标位姿同时下发给 WBC 与 IK。

        规划器在 set_pose 之后每个控制周期调用一次即可；enabled 为 False 时
        本方法为空操作，避免误下发。
        """
        if not self.enabled:
            return
        self.controller.set_cartesian_targets(
            self.position["left"], self.quaternion["left"],
            self.position["right"], self.quaternion["right"],
        )
        self.ik.set_cartesian_targets(
            self.position["left"], self.quaternion["left"],
            self.position["right"], self.quaternion["right"],
        )
        self.apply_grippers()

    # ---- 内部工具 ----
    @staticmethod
    def _check_side(side: str) -> None:
        if side not in _SIDES:
            raise ValueError(f"side must be one of {_SIDES}, got {side!r}")

    @staticmethod
    def _as_vec3(value) -> np.ndarray:
        arr = np.asarray(value, dtype=float)
        if arr.shape != (3,):
            raise ValueError(f"position must have shape (3,), got {arr.shape}")
        return arr.copy()

    @staticmethod
    def _as_quat(value) -> np.ndarray:
        arr = np.asarray(value, dtype=float)
        if arr.shape != (4,):
            raise ValueError(f"quaternion must have shape (4,) wxyz, got {arr.shape}")
        norm = float(np.linalg.norm(arr))
        if norm < 1e-12:
            raise ValueError("quaternion must be non-zero")
        return (arr / norm).copy()
