"""Dual-arm manipulation demo: plan a simple TCP path and track it with the
whole-body MPC + IK/WBC stack, rendered in the interactive MuJoCo viewer.

带窗口运行（默认，需要 GLFW/OpenGL）::

    cd /home/yun/Project/Robot/luna_wbc
    PYTHONPATH=$PWD /home/yun/Anaconda3/envs/isaaclab/bin/python manipulation_demo.py \
        --duration 6.0

省略 ``--duration`` 时，带窗口运行会一直保持到关闭窗口为止。

无窗口运行（服务器/CI，跳过渲染）::

    PYTHONPATH=$PWD /home/yun/Anaconda3/envs/isaaclab/bin/python manipulation_demo.py \
        --duration 6.0 --headless

脚本功能：

  1. 载入 ``models/mjcf/luna_molmospaces_scene.xml`` 室内场景，并用 Pinocchio 构建同一个
     “浮动底盘 + 26 个上半身关节”复合刚体模型；
  2. 用一条很简单的路径让左右 TCP 从当前位姿向上抬起一小段并保持，姿态不变，
     夹爪保持全开；在没有鼠标点击时不会自动抓取或附着桌面上的物体；
  3. 把规划器输出的目标位姿经 ``DualArmEEInterface`` 下发给底层，底层沿用
     main.py 的三层链路 —— Whole-body MPC @ 25 Hz（监督参考）+ IK/WBC
     @ 200 Hz（速度参考 + 逆动力学力矩），力矩和底盘速度命令写回 MuJoCo。
  4. 在交互窗口中：左键点击桌上物体后先评估目标距离；若当前站位离目标
     过远，先进入 ``base_approach`` 仅移动底盘，腰和双臂保持固定，待底盘
     停稳后再执行预到达、下降、闭合右夹爪、抬升并保持。右键按住拖动可在
     桌面上移动物体，并会取消当前接近/抓取，必要时张开夹爪释放物体并让
     右臂平滑回撤；Shift+左键仍可取任意表面点的坐标。抓取相位中右臂末端
     额外绕世界竖直轴偏转 -21°，使张开的指垫能够包住方块；空闲与回撤相位
     恢复初始末端姿态。底盘接近目标时会停在桌沿前并保留安全间隙，避免与
     桌面穿模。
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import glfw
import mujoco
import numpy as np
import pinocchio as pin

from wbc.controller import (
    BASE_JOINT_NAMES,
    PinocchioRobot,
    WholeBodyQP,
    quat_wxyz_to_rotation,
)
from wbc.ee_interface import DualArmEEInterface
from wbc.ik import WholeBodyIK
from wbc.mpc import ReferenceBuffer, WholeBodyMPC


ROOT = Path(__file__).resolve().parent
MJCF = ROOT / "models" / "mjcf" / "luna_molmospaces_scene.xml"
URDF = ROOT / "models" / "source" / "gento_luna.urdf"

# 预设相机视角：1 = 全景，2 = 桌面特写，3 = 俯视。按键在带窗口运行时切换。
CAMERA_VIEWS = [
    {
        "name": "overview",
        "distance": 3.2,
        "azimuth": 135.0,
        "elevation": -18.0,
        "lookat": [0.25, 0.0, 0.85],
    },
    {
        "name": "table close-up",
        "distance": 1.15,
        "azimuth": 95.0,
        "elevation": -12.0,
        "lookat": [0.58, -0.12, 0.80],
    },
    {
        "name": "top-down",
        "distance": 1.7,
        "azimuth": 0.0,
        "elevation": -89.0,
        "lookat": [0.58, -0.12, 0.78],
    },
]

TABLE_OBJECT_NAMES = ("obj_cube_red", "obj_cube_blue", "obj_ball", "obj_cup")

# 初始站位故意退后，让机器人离桌子更远，并确保点击物体后能触发“先移动
# 底盘、再动腰和手臂”的分层流程。
INITIAL_BASE_X = -0.45
INITIAL_BASE_Y = 0.0
INITIAL_BASE_YAW = 0.0

# 底盘本体沿 +x 方向的最大几何包络（由 base_Link 网格量得），用于计算
# 底盘接近桌子时的最大允许 x 站位，避免底盘/轮子与桌沿穿模。
BASE_FRONT_EXTENT_X = 0.345
TABLE_CLEARANCE = 0.06


def apply_camera(viewer, preset):
    """把一组预设参数写到 MuJoCo 自由相机。"""
    viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    viewer.cam.distance = preset["distance"]
    viewer.cam.azimuth = preset["azimuth"]
    viewer.cam.elevation = preset["elevation"]
    viewer.cam.lookat[:] = preset["lookat"]


def apply_fixed_camera(viewer, model, name):
    """切到模型自带的固定相机（例如腰部深度相机）。"""
    cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, name)
    if cam_id < 0:
        print(f"fixed camera not found: {name}")
        return
    viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
    viewer.cam.fixedcamid = cam_id


def _joint_id(model, name):
    idx = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
    if idx < 0:
        raise RuntimeError(f"MuJoCo joint not found: {name}")
    return idx


def _actuator_id(model, name):
    idx = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
    if idx < 0:
        raise RuntimeError(f"MuJoCo actuator not found: {name}")
    return idx


def _wrap_angle(theta):
    return float((float(theta) + np.pi) % (2.0 * np.pi) - np.pi)


def _table_front_x(model, data) -> float:
    """返回桌面上表面朝向机器人的前沿 x 坐标（找不到桌子时退回 0.45 m）。"""
    geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "table_top")
    if geom_id < 0:
        return 0.45
    rot = np.asarray(data.geom_xmat[geom_id], dtype=float).reshape(3, 3)
    size = np.asarray(model.geom_size[geom_id], dtype=float)
    half_x = float(np.abs(rot[0, :]) @ np.abs(size))
    return float(data.geom_xpos[geom_id, 0] - half_x)


def _yaw_quat_wxyz(quat_wxyz, yaw_rad: float) -> np.ndarray:
    """把 wxyz 四元数绕世界系 +Z 轴旋转 ``yaw_rad``，返回归一化 wxyz。"""
    quat = np.asarray(quat_wxyz, dtype=float)
    quat = quat / np.linalg.norm(quat)
    c = float(np.cos(yaw_rad))
    s = float(np.sin(yaw_rad))
    rot_z = np.array(
        [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=float
    )
    coeffs = pin.Quaternion(
        rot_z @ quat_wxyz_to_rotation(quat)
    ).coeffs()  # (x, y, z, w)
    return np.array(
        [coeffs[3], coeffs[0], coeffs[1], coeffs[2]], dtype=float
    )


def build_mapping(model, pin_robot):
    """Pinocchio joint order -> MuJoCo qpos/dof/actuator index mapping."""
    qadr = np.zeros(pin_robot.nv, dtype=int)
    dofadr = np.zeros(pin_robot.nv, dtype=int)
    actuator = np.full(pin_robot.nv, -1, dtype=int)
    for i, name in enumerate(pin_robot.joint_names):
        jid = _joint_id(model, name)
        qadr[i] = model.jnt_qposadr[jid]
        dofadr[i] = model.jnt_dofadr[jid]
        if name not in BASE_JOINT_NAMES:
            actuator[i] = _actuator_id(model, f"motor_{name}")
    return qadr, dofadr, actuator


def mujoco_state_to_pin(data, mapping, yaw_q_idx):
    qadr, dofadr, _ = mapping
    q = data.qpos[qadr].copy()
    v = data.qvel[dofadr].copy()
    q[yaw_q_idx] = _wrap_angle(q[yaw_q_idx])
    return q, v


class TrapezoidProfile:
    """单段梯形速度剖面：加速 -> 匀速 -> 减速，路程短时退化为三角剖面。"""

    def __init__(self, distance, v_max, accel, t_start=0.0):
        self.distance = float(distance)
        self.v_max = float(v_max)
        self.accel = float(accel)
        self.t_start = float(t_start)

        if self.distance <= 1e-9 or self.v_max <= 1e-9 or self.accel <= 1e-9:
            self.t_acc = 0.0
            self.t_cruise = 0.0
            self.t_total = 0.0
            self.v_peak = 0.0
            return

        d_acc = 0.5 * self.v_max * self.v_max / self.accel
        if 2.0 * d_acc >= self.distance:
            # 三角剖面：还没到巡航速度就需要减速。
            self.v_peak = np.sqrt(self.distance * self.accel)
            self.t_acc = self.v_peak / self.accel
            self.t_cruise = 0.0
        else:
            self.v_peak = self.v_max
            self.t_acc = self.v_max / self.accel
            d_cruise = self.distance - 2.0 * d_acc
            self.t_cruise = d_cruise / self.v_max
        self.t_total = 2.0 * self.t_acc + self.t_cruise

    def s(self, t):
        """返回时刻 ``t`` 已走过的弧长（0 .. distance）。"""
        tau = t - self.t_start
        if tau <= 0.0:
            return 0.0
        if tau >= self.t_total:
            return self.distance
        if tau < self.t_acc:
            return 0.5 * self.accel * tau * tau
        d_acc = 0.5 * self.accel * self.t_acc * self.t_acc
        if tau < self.t_acc + self.t_cruise:
            return d_acc + self.v_peak * (tau - self.t_acc)
        t_dec = tau - self.t_acc - self.t_cruise
        d_cruise = self.v_peak * self.t_cruise
        return d_acc + d_cruise + self.v_peak * t_dec - 0.5 * self.accel * t_dec * t_dec


class PolylinePath:
    """多段直线路径，按累计弧长把标量 ``s`` 映射回三维位置。"""

    def __init__(self, waypoints):
        self.waypoints = [np.asarray(p, dtype=float) for p in waypoints]
        self.seg_len = []
        self.cum = [0.0]
        for a, b in zip(self.waypoints[:-1], self.waypoints[1:]):
            d = float(np.linalg.norm(b - a))
            self.seg_len.append(d)
            self.cum.append(self.cum[-1] + d)
        self.total = self.cum[-1]

    def position(self, s):
        s = min(max(float(s), 0.0), self.total)
        if self.total <= 1e-12:
            return self.waypoints[0].copy()
        for i, length in enumerate(self.seg_len):
            if s <= self.cum[i + 1]:
                local = (s - self.cum[i]) / length if length > 1e-12 else 0.0
                return self.waypoints[i] * (1.0 - local) + self.waypoints[i + 1] * local
        return self.waypoints[-1].copy()


class SimpleDualArmPlanner:
    """给左右 TCP 各建一条路径 + 梯形速度剖面，按时钟返回目标位姿。"""

    def __init__(self, left_waypoints, right_waypoints, v_max=0.15, accel=0.4):
        self.left_path = PolylinePath(left_waypoints)
        self.right_path = PolylinePath(right_waypoints)
        length = max(self.left_path.total, self.right_path.total)
        self.profile = TrapezoidProfile(length, v_max, accel, t_start=0.0)
        self.duration = self.profile.t_total

    def target(self, t):
        s = self.profile.s(t)
        return self.left_path.position(s), self.right_path.position(s)


class MotionSegment:
    """一段双臂运动：左右各一条折线路径 + 梯形速度剖面，或一段定长保持。"""

    def __init__(self, left_waypoints, right_waypoints, t_start,
                 gripper=0.0, hold=0.0, v_max=0.15, accel=0.4):
        self.left_path = PolylinePath(left_waypoints)
        self.right_path = PolylinePath(right_waypoints)
        self.t_start = float(t_start)
        self.gripper = float(gripper)
        if hold > 0.0:
            self.profile = None
            self.duration = float(hold)
        else:
            length = max(self.left_path.total, self.right_path.total)
            self.profile = TrapezoidProfile(length, v_max, accel, t_start)
            self.duration = self.profile.t_total
        self.t_end = self.t_start + self.duration

    def target(self, t):
        if self.profile is None:
            return (self.left_path.waypoints[-1].copy(),
                    self.right_path.waypoints[-1].copy())
        s = self.profile.s(t)
        return self.left_path.position(s), self.right_path.position(s)


class DualArmRaiseDemo:
    """双臂空闲轨迹：向上抬起一小段后保持，不主动附着任何桌面物体。

    夹爪保持全开。用户左键点击桌面物体后，由 ``RightArmReachController``
    接管右臂执行到达、夹取和抬升；右键拖动仍可移动物体并取消抓取。
    """

    def __init__(self, left_home, right_home, lift=0.06):
        self.left_home = np.asarray(left_home, dtype=float)
        self.right_home = np.asarray(right_home, dtype=float)
        up = np.array([0.0, 0.0, float(lift)])
        self.segment = MotionSegment(
            [self.left_home, self.left_home + up],
            [self.right_home, self.right_home + up],
            t_start=0.0,
            gripper=0.0,
            v_max=0.08,
            accel=0.2,
        )
        self.duration = self.segment.duration

    def target(self, t):
        return self.segment.target(t)

    def gripper(self, t):
        # 双爪始终保持全开。
        return 0.0, 0.0

    def final_targets(self):
        return (
            self.segment.left_path.waypoints[-1].copy(),
            self.segment.right_path.waypoints[-1].copy(),
        )


class LinearMoveSegment:
    """两个三维点之间的限速直线运动，按梯形速度剖面规划时间。"""

    def __init__(self, start, goal, t_start, v_max, accel):
        self.start = np.asarray(start, dtype=float).copy()
        self.goal = np.asarray(goal, dtype=float).copy()
        self.t_start = float(t_start)
        self.distance = float(np.linalg.norm(self.goal - self.start))
        self.profile = TrapezoidProfile(
            self.distance, v_max=float(v_max), accel=float(accel),
            t_start=self.t_start,
        )
        self.duration = self.profile.t_total

    def position(self, t):
        if self.distance <= 1e-9:
            return self.goal.copy()
        s = self.profile.s(t)
        frac = min(max(s / self.distance, 0.0), 1.0)
        return self.start + frac * (self.goal - self.start)

    def done(self, t) -> bool:
        return (float(t) - self.t_start) >= self.duration - 1e-9


def _model_body_aabb_half_extents(model, data, bodyid: int) -> np.ndarray:
    """估算自由刚体在世界系的轴对齐半尺寸。"""
    g0 = int(model.body_geomadr[bodyid])
    gn = int(model.body_geomnum[bodyid])
    if gn <= 0:
        return np.zeros(3)
    xmin = np.full(3, np.inf)
    xmax = np.full(3, -np.inf)
    for gid in range(g0, g0 + gn):
        pos = np.asarray(data.geom_xpos[gid], dtype=float)
        rot = np.asarray(data.geom_xmat[gid], dtype=float).reshape(3, 3)
        size = np.asarray(model.geom_size[gid], dtype=float)
        gtype = int(model.geom_type[gid])
        if gtype == int(mujoco.mjtGeom.mjGEOM_SPHERE):
            local = np.array([size[0], size[0], size[0]])
        elif gtype == int(mujoco.mjtGeom.mjGEOM_BOX):
            local = size
        elif gtype == int(mujoco.mjtGeom.mjGEOM_CYLINDER):
            local = np.array([size[0], size[0], size[1]])
        elif gtype == int(mujoco.mjtGeom.mjGEOM_CAPSULE):
            local = np.array([size[0], size[0], size[0] + size[1]])
        else:
            local = np.full(3, float(np.max(size)))
        half = np.abs(rot) @ local
        xmin = np.minimum(xmin, pos - half)
        xmax = np.maximum(xmax, pos + half)
    return 0.5 * (xmax - xmin)


class RightArmReachController:
    """鼠标点击目标驱动的右臂抓取状态机。

    ``idle`` 时保留原有 ``DualArmRaiseDemo`` 的参考；收到左键点击桌面物体
    请求后先判断目标距离：若右肩到目标已处于舒适操作范围，直接进入
    ``pre_reach``；否则先进入 ``base_approach``，仅移动底盘到目标前方，
    腰和双臂保持固定。底盘停稳后再按 ``pre_reach -> reach -> close ->
    lift -> hold`` 依次运动到点击目标上方、下降到夹持位、闭合右夹爪、抬升
    物体并保持。左臂在到达阶段保持当前世界系目标，底盘在腰/手臂动作阶段
    保持固定。
    """

    # TCP_Link_R 位于腕部，向下到指尖还有一段固定偏置。将腕部 TCP 放在
    # 物体中心上方，可让张开的夹爪落在物体两侧，同时避免切入桌面。
    REACH_TCP_HEIGHT = 0.145
    PRE_REACH_CLEARANCE = 0.12
    SEGMENT_WAIT_TIMEOUT = 4.0
    PRE_REACH_MAX_ERROR = 0.045
    REACH_MAX_ERROR = 0.035
    CLOSE_DURATION = 0.70
    CLOSE_HOLD = 0.25
    LIFT_HEIGHT = 0.12
    LIFT_SPEED = 0.08
    LIFT_ACCEL = 0.25
    # 默认腕姿下，0.06 m 方块沿夹爪指垫连线的宽度大于夹爪张开净距。
    # 绕世界 Z 轴偏转 -21° 后，两指垫连线与方块边近似平行，可稳定夹持。
    GRASP_YAW_OFFSET = np.deg2rad(-21.0)

    # 距离判据：以右肩到目标夹持点的距离和单臂可达半径比较；留 15% 余量，
    # 让目标既在手臂舒适范围内，也不需要靠腰身大幅伸展。
    ARM_COMFORT_REACH_FRACTION = 0.85
    DEFAULT_ARM_REACH = 0.6336

    # 底盘目标：目标前方约 0.55 m，并沿 y 方向大致对齐目标；x 方向再按桌沿
    # 安全距离限幅，避免机器人为了够远目标而顶进桌子。
    BASE_TARGET_STANDOFF_X = 0.55
    BASE_TARGET_Y_LIMIT = 0.25
    MIN_BASE_APPROACH_DISTANCE = 0.035
    BASE_MOVE_MAX_LINEAR = 0.25
    BASE_MOVE_MAX_YAW = 0.35
    BASE_MOVE_LINEAR_ACCEL = 0.45
    BASE_MOVE_YAW_ACCEL = 0.70
    BASE_POSITION_TOL = 0.015
    BASE_YAW_TOL = np.deg2rad(2.0)
    BASE_STOP_LINEAR_SPEED = 0.025
    BASE_STOP_YAW_SPEED = 0.040
    BASE_STOP_HOLD_TIME = 0.15

    ACTIVE_STATES = (
        "base_approach", "pre_reach", "reach", "close", "lift", "hold"
    )
    GRASP_ORIENTATION_STATES = (
        "pre_reach", "reach", "close", "lift", "hold", "retreat"
    )

    def __init__(self, model, data, idle_right_quat=None, robot=None,
                 table_front_x=0.45):
        self.model = model
        self.data = data
        self.robot = robot
        self.table_front_x = float(table_front_x)
        self.max_base_x = (
            self.table_front_x - BASE_FRONT_EXTENT_X - TABLE_CLEARANCE
        )

        self.state = "idle"
        self.state_t0 = 0.0
        self.segment = None

        self.active_body_id = -1
        self.active_name = ""
        self.target_center = np.zeros(3)
        self.reach_pos = np.zeros(3)
        self.pre_reach_pos = np.zeros(3)
        self.lift_pos = np.zeros(3)

        self.left_hold_target = None
        self.return_idle_target = None
        self.approach_left_target = np.zeros(3)
        self.approach_right_target = np.zeros(3)
        self.base_goal = np.zeros(3)
        self.base_approach_cmd = np.zeros(3)
        self.base_settle_time = 0.0
        self._base_arrival_ready = False
        self._base_stopping = False

        self.idle_right_quat = None
        self.grasp_right_quat = None
        if idle_right_quat is not None:
            self.set_idle_right_orientation(idle_right_quat)

        self.state_history = []
        self._record_state("idle")

    def set_idle_right_orientation(self, idle_right_quat) -> None:
        """记录空闲右臂姿态，并生成抓取相位使用的偏航姿态。"""
        quat = np.asarray(idle_right_quat, dtype=float)
        norm = float(np.linalg.norm(quat))
        if quat.shape != (4,) or norm < 1e-12:
            raise ValueError("idle_right_quat must be a non-zero wxyz quaternion")
        self.idle_right_quat = quat / norm
        self.grasp_right_quat = _yaw_quat_wxyz(
            self.idle_right_quat, self.GRASP_YAW_OFFSET
        )

    def right_orientation(self) -> np.ndarray:
        """当前相位应下发的右臂 TCP 姿态（wxyz 四元数）。"""
        if self.idle_right_quat is None or self.grasp_right_quat is None:
            raise RuntimeError("right-arm orientation has not been configured")
        if self.state in self.GRASP_ORIENTATION_STATES:
            return self.grasp_right_quat.copy()
        return self.idle_right_quat.copy()

    def _record_state(self, state: str):
        if not self.state_history or self.state_history[-1] != state:
            self.state_history.append(state)

    def _transition(self, state: str, t: float):
        self.state = state
        self.state_t0 = float(t)
        self._record_state(state)

    def _reset_base_approach(self) -> None:
        self.base_goal[:] = 0.0
        self.base_approach_cmd[:] = 0.0
        self.base_settle_time = 0.0
        self._base_arrival_ready = False
        self._base_stopping = False
        self.segment = None

    @property
    def base_motion_active(self) -> bool:
        """底盘接近或右键取消后的减速阶段是否仍由底盘层接管。"""
        return self.state == "base_approach" or self._base_stopping

    def _arm_reach_distance(self, reach_pos) -> float:
        """返回目标夹持点到当前右肩的距离；无 robot 时退回底盘原点估计。"""
        if self.robot is not None:
            shoulder = self.robot.data.oMf[
                self.robot.shoulder_frames["right"]
            ].translation
            return float(np.linalg.norm(np.asarray(reach_pos) - shoulder))
        return float(np.linalg.norm(np.asarray(reach_pos)))

    def _comfortable_arm_reach(self) -> float:
        arm_reach = (
            float(self.robot.arm_reach["right"])
            if self.robot is not None
            else self.DEFAULT_ARM_REACH
        )
        return self.ARM_COMFORT_REACH_FRACTION * arm_reach

    def _compute_base_goal(self, target_center) -> np.ndarray:
        """由目标位置计算底盘停靠位姿 ``[x, y, yaw]``。"""
        center = np.asarray(target_center, dtype=float)
        x_goal = min(
            float(center[0]) - self.BASE_TARGET_STANDOFF_X,
            float(self.max_base_x),
        )
        y_goal = float(np.clip(
            center[1], -self.BASE_TARGET_Y_LIMIT, self.BASE_TARGET_Y_LIMIT
        ))
        return np.array([x_goal, y_goal, 0.0], dtype=float)

    def _is_reaching_same_body(self, body_id: int) -> bool:
        return (
            body_id == self.active_body_id
            and self.state in self.ACTIVE_STATES
        )

    def request_reach(self, t, request, actual_right_pos, q_base,
                      current_left_target, actual_left_pos=None) -> bool:
        """处理一次左键点击请求；返回是否启动了新的右臂到达。"""
        body_id = int(request["body_id"])
        if self._is_reaching_same_body(body_id):
            print(
                f"[reach] {self.active_name} is already the active target "
                f"(state={self.state}); keeping the current reach"
            )
            return False

        mujoco.mj_kinematics(self.model, self.data)
        center = np.asarray(self.data.xpos[body_id], dtype=float).copy()
        name = str(request.get("name") or f"body_{body_id}")

        self.active_body_id = body_id
        self.active_name = name
        self.target_center = center.copy()
        self.reach_pos = center + np.array([0.0, 0.0, self.REACH_TCP_HEIGHT])
        self.pre_reach_pos = self.reach_pos + np.array(
            [0.0, 0.0, self.PRE_REACH_CLEARANCE]
        )
        self.lift_pos = self.reach_pos + np.array(
            [0.0, 0.0, self.LIFT_HEIGHT]
        )

        q_base = np.asarray(q_base, dtype=float)
        shoulder_dist = self._arm_reach_distance(self.reach_pos)
        comfort_reach = self._comfortable_arm_reach()
        base_xy_dist = float(np.linalg.norm(
            center[:2] - q_base[:2]
        ))
        base_goal = self._compute_base_goal(center)
        base_pos_err = float(np.linalg.norm(base_goal[:2] - q_base[:2]))
        base_yaw_err = abs(_wrap_angle(base_goal[2] - q_base[2]))
        needs_base = (
            shoulder_dist > comfort_reach
            and (
                base_pos_err >= self.MIN_BASE_APPROACH_DISTANCE
                or base_yaw_err > self.BASE_YAW_TOL
            )
        )

        actual_left_pos = (
            np.asarray(current_left_target, dtype=float)
            if actual_left_pos is None
            else np.asarray(actual_left_pos, dtype=float)
        )

        if self.state == "base_approach":
            # 接近途中更换目标：重新计算停靠点；若新目标已经在舒适范围内，
            # 则把当前底盘位置设为目标，先制动停稳，仍不提前抬手/腰。
            self.approach_left_target = actual_left_pos.copy()
            self.approach_right_target = np.asarray(
                actual_right_pos, dtype=float
            ).copy()
            self.base_goal = (
                base_goal.copy()
                if needs_base
                else np.array([
                    q_base[0], q_base[1], q_base[2]
                ], dtype=float)
            )
            # 保留当前速度命令并让 update_base_reference 按加速度限幅过渡，
            # 避免重选目标时直接把底盘速度命令阶跃清零。
            self.base_settle_time = 0.0
            self._base_arrival_ready = False
            self._base_stopping = False
            self.segment = None
            print(
                f"[reach] retarget during base approach -> {name}: "
                f"distance={shoulder_dist:.3f} m, "
                f"base_goal={self.base_goal.round(3)}, "
                f"base_xy_dist={base_xy_dist:.3f} m"
            )
            return True

        # 仅首次进入到达时记录当前左臂目标；连续切换目标时保留既有世界系
        # 目标，避免左臂随新目标漂移。
        if self.left_hold_target is None:
            self.left_hold_target = np.asarray(
                current_left_target, dtype=float
            ).copy()

        if needs_base or self._base_stopping:
            self.approach_left_target = actual_left_pos.copy()
            self.approach_right_target = np.asarray(
                actual_right_pos, dtype=float
            ).copy()
            # 若上一次右键取消还在减速，优先在当前目标或当前位置停稳；
            # 过远时直接把减速命令平滑过渡到新的接近目标。
            self.base_goal = (
                base_goal.copy()
                if needs_base else np.array([
                    q_base[0], q_base[1], q_base[2]
                ], dtype=float)
            )
            self.base_settle_time = 0.0
            self._base_arrival_ready = False
            self._base_stopping = False
            self.segment = None
            self._transition("base_approach", t)
            print(
                f"[reach] {name}: shoulder_dist={shoulder_dist:.3f} m > "
                f"arm_comfort={comfort_reach:.3f} m, "
                f"base_xy_dist={base_xy_dist:.3f} m -> "
                f"base_approach first, base_goal={self.base_goal.round(3)}"
            )
            return True

        self.segment = LinearMoveSegment(
            actual_right_pos, self.pre_reach_pos, t,
            v_max=0.35, accel=0.8,
        )
        self._transition("pre_reach", t)
        reason = (
            "within arm comfort range"
            if shoulder_dist <= comfort_reach
            else "base already at approach limit"
        )
        print(
            f"[reach] {name}: shoulder_dist={shoulder_dist:.3f} m "
            f"(arm_comfort={comfort_reach:.3f} m), "
            f"base_xy_dist={base_xy_dist:.3f} m -> {reason}; "
            f"direct pre_reach, tcp={self.reach_pos.round(3)}"
        )
        return True

    def request_pick(self, t, request, actual_right_pos, q_base,
                     current_left_target, actual_left_pos=None) -> bool:
        """兼容旧调用名；行为等同于 :meth:`request_reach`。"""
        return self.request_reach(
            t, request, actual_right_pos, q_base, current_left_target,
            actual_left_pos=actual_left_pos,
        )

    def cancel_for_drag(self, t, actual_right_pos, idle_right_target) -> None:
        """右键开始拖动物体时张开夹爪释放物体，竖直抬离后再平滑回撤。"""
        if self.state == "base_approach":
            name = self.active_name
            # 保留当前速度命令，由 update_base_reference 按同一加速度上限
            # 斜坡降到零；不能直接清零，否则移动中的底盘会瞬间停死。
            self._base_stopping = True
            self.base_settle_time = 0.0
            self._base_arrival_ready = False
            self.segment = None
            self._transition("idle", t)
            self.left_hold_target = None
            self.active_body_id = -1
            self.active_name = ""
            print(
                f"[reach] right-drag detected: cancelling base approach for "
                f"{name}, stopping base and keeping torso/arms fixed"
            )
            return
        if self.state not in self.ACTIVE_STATES:
            return
        self._begin_clear_retreat(t, actual_right_pos, idle_right_target)
        print(
            f"[reach] right-drag detected: cancelling {self.active_name}, "
            "opening gripper, lifting clear and returning right arm"
        )

    def _abort_to_return(self, t, actual_right_pos, idle_right_target,
                         reason: str) -> None:
        """到达段失败或超时时平滑退回空闲位。"""
        self._begin_clear_retreat(t, actual_right_pos, idle_right_target)
        print(
            f"[reach] abort {self.active_name}: {reason}, "
            "opening gripper, lifting clear and returning right arm"
        )

    def _begin_clear_retreat(self, t, actual_right_pos,
                             idle_right_target) -> None:
        """先沿竖直方向抬离桌面和物体，避免夹爪横向回撤时扫飞物体。"""
        actual_right_pos = np.asarray(actual_right_pos, dtype=float)
        retreat_pos = actual_right_pos.copy()
        retreat_pos[2] = max(
            float(retreat_pos[2]), float(self.pre_reach_pos[2])
        )
        self.return_idle_target = np.asarray(
            idle_right_target, dtype=float
        ).copy()
        self.segment = LinearMoveSegment(
            actual_right_pos, retreat_pos, t,
            v_max=0.18, accel=0.5,
        )
        self._transition("retreat", t)

    def update(self, t, actual_right_pos, idle_left_target, idle_right_target,
               actual_left_pos=None):
        """推进状态机，返回 ``(left_target, right_target, grip_l, grip_r)``。"""
        idle_left_target = np.asarray(idle_left_target, dtype=float)
        idle_right_target = np.asarray(idle_right_target, dtype=float)

        if self.state == "idle":
            self.left_hold_target = None
            return idle_left_target, idle_right_target, 0.0, 0.0

        if self.left_hold_target is None:
            self.left_hold_target = idle_left_target.copy()
        left_target = self.left_hold_target.copy()
        grip_right = 0.0

        if self.state == "base_approach":
            if not self._base_arrival_ready:
                hold_right = np.asarray(actual_right_pos, dtype=float).copy()
                hold_left = (
                    self.approach_left_target.copy()
                    if actual_left_pos is None
                    else np.asarray(actual_left_pos, dtype=float).copy()
                )
                self.approach_left_target[:] = hold_left
                self.approach_right_target[:] = hold_right
                return hold_left, hold_right, 0.0, 0.0
            # 底盘已停稳：用停稳后的实际 TCP 位置重建 pre_reach 起点，防止
            # 底盘整体位移后右臂被旧世界系起点拉回。
            self._base_arrival_ready = False
            self.approach_right_target[:] = np.asarray(
                actual_right_pos, dtype=float
            )
            if actual_left_pos is not None:
                self.left_hold_target = np.asarray(
                    actual_left_pos, dtype=float
                ).copy()
                left_target = self.left_hold_target.copy()
            self.segment = LinearMoveSegment(
                actual_right_pos, self.pre_reach_pos, t,
                v_max=0.35, accel=0.8,
            )
            self._transition("pre_reach", t)
            print(
                f"[reach] {self.active_name}: base settled, starting "
                f"pre_reach from {np.asarray(actual_right_pos).round(3)}"
            )

        if self.state == "pre_reach":
            right_target = self.segment.position(t)
            if self.segment.done(t):
                pos_err = float(
                    np.linalg.norm(actual_right_pos - self.pre_reach_pos)
                )
                if pos_err < self.PRE_REACH_MAX_ERROR:
                    self.segment = LinearMoveSegment(
                        self.pre_reach_pos, self.reach_pos, t,
                        v_max=0.12, accel=0.35,
                    )
                    self._transition("reach", t)
                    print(
                        f"[reach] {self.active_name}: descending to target "
                        f"(pre_reach_err={pos_err:.3f} m)"
                    )
                elif (
                    t - self.state_t0
                    > self.segment.duration + self.SEGMENT_WAIT_TIMEOUT
                ):
                    self._abort_to_return(
                        t, actual_right_pos, idle_right_target,
                        f"pre_reach timeout, err={pos_err:.3f} m",
                    )
                    right_target = self.segment.position(t)
        elif self.state == "reach":
            right_target = self.segment.position(t)
            if self.segment.done(t):
                pos_err = float(
                    np.linalg.norm(actual_right_pos - self.reach_pos)
                )
                if pos_err < self.REACH_MAX_ERROR:
                    self._transition("close", t)
                    print(
                        f"[reach] {self.active_name}: reached target "
                        f"(err={pos_err:.3f} m), closing right gripper"
                    )
                elif (
                    t - self.state_t0
                    > self.segment.duration + self.SEGMENT_WAIT_TIMEOUT
                ):
                    self._abort_to_return(
                        t, actual_right_pos, idle_right_target,
                        f"reach timeout, err={pos_err:.3f} m",
                    )
                    right_target = self.segment.position(t)
        elif self.state == "close":
            right_target = self.reach_pos.copy()
            close_t = max(0.0, float(t) - self.state_t0)
            u = min(max(close_t / self.CLOSE_DURATION, 0.0), 1.0)
            grip_right = u * u * (3.0 - 2.0 * u)
            if close_t >= self.CLOSE_DURATION + self.CLOSE_HOLD:
                grip_right = 1.0
                self.segment = LinearMoveSegment(
                    self.reach_pos, self.lift_pos, t,
                    v_max=self.LIFT_SPEED, accel=self.LIFT_ACCEL,
                )
                self._transition("lift", t)
                print(
                    f"[reach] {self.active_name}: grip closed, lifting "
                    f"{self.LIFT_HEIGHT:.2f} m"
                )
        elif self.state == "lift":
            grip_right = 1.0
            right_target = self.segment.position(t)
            if self.segment.done(t):
                pos_err = float(
                    np.linalg.norm(actual_right_pos - self.lift_pos)
                )
                self._transition("hold", t)
                right_target = self.lift_pos.copy()
                print(
                    f"[reach] {self.active_name}: lifted "
                    f"(err={pos_err:.3f} m), holding grasp"
                )
        elif self.state == "hold":
            right_target = self.lift_pos.copy()
            grip_right = 1.0
        elif self.state == "retreat":
            right_target = self.segment.position(t)
            if self.segment.done(t):
                self.segment = LinearMoveSegment(
                    actual_right_pos, self.return_idle_target, t,
                    v_max=0.35, accel=0.8,
                )
                self._transition("return", t)
                right_target = self.segment.position(t)
        elif self.state == "return":
            right_target = self.segment.position(t)
            if self.segment.done(t):
                self._transition("idle", t)
                self.left_hold_target = None
                self.active_body_id = -1
                self.active_name = ""
                return idle_left_target, idle_right_target, 0.0, 0.0
        else:
            self._transition("idle", t)
            return idle_left_target, idle_right_target, 0.0, 0.0

        return left_target, right_target, 0.0, grip_right

    def update_base_reference(self, q_base, base_locked: bool, dt: float,
                              base_relock_pending: bool = False,
                              v_base=None):
        """推进底盘接近阶段，返回 ``(mpc_base_ref, velocity_ref_or_None)``。

        仅在 ``base_approach`` 阶段产生有限速度参考，并按加速度限幅平滑
        起步/制动。底盘位置、航向和实际速度都进入容差并稳定保持一小段
        时间后设置 ``_base_arrival_ready``，由下一拍 ``update()`` 切换到
        ``pre_reach``。其余阶段返回当前底盘位姿和 ``None``，保持底盘固定。
        """
        q_base = np.asarray(q_base, dtype=float)
        if self.state == "base_approach":
            err_xy = self.base_goal[:2] - q_base[:2]
            err_yaw = _wrap_angle(self.base_goal[2] - q_base[2])
            pos_err = float(np.linalg.norm(err_xy))
            yaw_err = abs(err_yaw)

            if (
                pos_err <= self.BASE_POSITION_TOL
                and yaw_err <= self.BASE_YAW_TOL
            ):
                desired = np.zeros(3)
            else:
                desired = np.zeros(3)
                desired[:2] = np.clip(
                    1.0 * err_xy,
                    -self.BASE_MOVE_MAX_LINEAR,
                    self.BASE_MOVE_MAX_LINEAR,
                )
                desired[2] = float(np.clip(
                    1.6 * err_yaw,
                    -self.BASE_MOVE_MAX_YAW,
                    self.BASE_MOVE_MAX_YAW,
                ))
        elif self._base_stopping:
            # 右键取消接近：在同一速度接口上平滑制动，停稳前仍保持上半身。
            err_xy = np.zeros(2)
            err_yaw = 0.0
            pos_err = 0.0
            yaw_err = 0.0
            desired = np.zeros(3)
        else:
            return q_base[:3].copy(), None

        # 对上层速度参考本身再做一次斜率限制，保证 WBC/MPC 不会收到阶跃。
        accel = np.array([
            self.BASE_MOVE_LINEAR_ACCEL,
            self.BASE_MOVE_LINEAR_ACCEL,
            self.BASE_MOVE_YAW_ACCEL,
        ])
        self.base_approach_cmd += np.clip(
            desired - self.base_approach_cmd, -accel * dt, accel * dt
        )

        if v_base is None:
            actual_lin_speed = float(np.linalg.norm(self.base_approach_cmd[:2]))
            actual_yaw_speed = abs(float(self.base_approach_cmd[2]))
        else:
            v_base = np.asarray(v_base, dtype=float)
            actual_lin_speed = float(np.linalg.norm(v_base[:2]))
            actual_yaw_speed = abs(float(v_base[2]))

        if self._base_stopping:
            stopped = (
                actual_lin_speed <= self.BASE_STOP_LINEAR_SPEED
                and actual_yaw_speed <= self.BASE_STOP_YAW_SPEED
                and np.linalg.norm(self.base_approach_cmd) <= 1e-5
            )
            if stopped:
                self.base_approach_cmd[:] = 0.0
                self._base_stopping = False
                return q_base[:3].copy(), None
            return q_base[:3].copy(), self.base_approach_cmd.copy()

        settled = (
            pos_err <= self.BASE_POSITION_TOL
            and yaw_err <= self.BASE_YAW_TOL
            and actual_lin_speed <= self.BASE_STOP_LINEAR_SPEED
            and actual_yaw_speed <= self.BASE_STOP_YAW_SPEED
        )
        if settled:
            self.base_settle_time += dt
            self.base_approach_cmd[:] = 0.0
            if self.base_settle_time >= self.BASE_STOP_HOLD_TIME:
                self._base_arrival_ready = True
                return q_base[:3].copy(), None
        else:
            self.base_settle_time = 0.0

        # MPC 的底盘参考保持为当前位姿；实际底盘位移由状态机输出的平滑
        # 速度命令直接写入 MuJoCo 底盘速度接口，避免与 WBC 动力学重复驱动。
        return q_base[:3].copy(), self.base_approach_cmd.copy()


def _make_pick_request(model, data, body_name: str) -> dict:
    """构造与鼠标左键点击相同格式的桌面物体请求（无头测试入口）。"""
    body_id = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_BODY, body_name
    )
    if body_id < 0:
        raise RuntimeError(f"pick target body not found: {body_name}")
    mujoco.mj_kinematics(model, data)
    return {
        "body_id": int(body_id),
        "name": body_name,
        "center": np.asarray(data.xpos[body_id], dtype=float).copy(),
        "hit": np.asarray(data.xpos[body_id], dtype=float).copy(),
        "half": _model_body_aabb_half_extents(model, data, body_id),
        "geom_name": None,
    }


def _tcp_positions(robot, sides=("left", "right")):
    out = {}
    for side in sides:
        out[side] = robot.data.oMf[robot.frame_ids[f"{side}_ee"]].translation.copy()
    return out


def main():
    parser = argparse.ArgumentParser(description="Dual-arm path-following demo with viewer.")
    parser.add_argument(
        "--duration",
        type=float,
        default=None,
        help="simulation wall time in seconds; windowed default runs until the "
             "viewer is closed, headless default is 10 s",
    )
    parser.add_argument("--headless", action="store_true",
                        help="run without the interactive viewer (no GLFW/OpenGL)")
    parser.add_argument("--mjcf", type=Path, default=MJCF,
                        help="MuJoCo scene file (default: luna_molmospaces_scene.xml)")
    parser.add_argument(
        "--pick-object",
        action="append",
        default=[],
        metavar="BODY",
        help="headless grasp target; repeat together with --pick-at",
    )
    parser.add_argument(
        "--pick-at",
        action="append",
        type=float,
        default=[],
        metavar="SECONDS",
        help="simulation time for the matching --pick-object request",
    )
    parser.add_argument(
        "--drag-cancel-at",
        action="append",
        type=float,
        default=[],
        metavar="SECONDS",
        help="simulation time to inject a right-drag cancellation",
    )
    args = parser.parse_args()
    if len(args.pick_object) != len(args.pick_at):
        parser.error("--pick-object and --pick-at must be supplied in matching pairs")
    scheduled_picks = sorted(
        zip(args.pick_at, args.pick_object), key=lambda item: item[0]
    )
    scheduled_drag_cancels = sorted(args.drag_cancel_at)
    all_scheduled_times = list(args.pick_at) + list(args.drag_cancel_at)
    if any((not np.isfinite(value)) or value < 0.0 for value in all_scheduled_times):
        parser.error("scheduled interaction times must be finite and non-negative")

    # ---- 载入 MuJoCo 场景 ----
    model = mujoco.MjModel.from_xml_path(str(args.mjcf))
    data = mujoco.MjData(model)
    model.opt.timestep = 0.001
    sim_dt = model.opt.timestep

    # 不清零动态物体的自由关节位姿，保持它们在 MJCF 中的初始位置。
    data.qvel[:] = 0.0

    base_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base_Link")
    if base_body_id < 0:
        raise RuntimeError("MuJoCo body not found: base_Link")
    base_qposadr = np.array(
        [model.jnt_qposadr[_joint_id(model, n)] for n in BASE_JOINT_NAMES],
        dtype=int,
    )
    base_dofadr = np.array(
        [model.jnt_dofadr[_joint_id(model, n)] for n in BASE_JOINT_NAMES],
        dtype=int,
    )

    # ---- 控制侧对象 ----
    pin_robot = PinocchioRobot(URDF)
    # 自动可达性层不直接驱动底盘；底盘只在 RightArmReachController 的
    # base_approach 阶段经显式模式移动，停稳后再交给腰和手臂完成抓取。
    pin_robot.set_base_motion_enabled(False)
    controller = WholeBodyQP(pin_robot)
    ik = WholeBodyIK(pin_robot)
    ee_interface = DualArmEEInterface(pin_robot, controller, ik)
    mpc = WholeBodyMPC(pin_robot, horizon=6, dt=sim_dt * 40)
    ref_buffer = ReferenceBuffer(pin_robot.nv)

    mapping = build_mapping(model, pin_robot)
    qadr, dofadr, actuator_ids = mapping

    # 把 Pinocchio 名义姿态（双臂自然下垂）写回 MuJoCo 作为起点，并把
    # 浮动底盘退到桌子后方较远处，确保点击桌面物体时先触发底盘接近阶段。
    initial_q = pin_robot.q_ref.copy()
    initial_q[:pin_robot.base_nv] = [
        INITIAL_BASE_X, INITIAL_BASE_Y, INITIAL_BASE_YAW
    ]
    data.qpos[qadr] = initial_q
    data.qvel[dofadr] = 0.0
    mujoco.mj_forward(model, data)

    table_object_ids = {}
    for name in TABLE_OBJECT_NAMES:
        body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
        if body_id >= 0:
            table_object_ids[name] = int(body_id)
    unknown_pick_targets = [
        name for name in args.pick_object if name not in table_object_ids
    ]
    if unknown_pick_targets:
        parser.error(
            "unknown tabletop pick target(s): "
            + ", ".join(unknown_pick_targets)
        )

    # ---- 以当前 TCP 位姿为规划起点 ----
    q0, v0 = mujoco_state_to_pin(data, mapping, pin_robot.base_qpos_idx[2])
    pin_robot.update(q0, v0)
    left_start, left_quat0 = ee_interface.get_pose("left")
    right_start, right_quat0 = ee_interface.get_pose("right")

    # ---- 空闲轨迹与鼠标点击到达状态机 ----
    arm_demo = DualArmRaiseDemo(left_start, right_start)
    table_front_x = _table_front_x(model, data)
    reach_controller = RightArmReachController(
        model,
        data,
        right_quat0,
        robot=pin_robot,
        table_front_x=table_front_x,
    )

    print("Dual-arm WBC manipulation demo (left-click tabletop reach enabled)")
    print(
        f"  base start : ({INITIAL_BASE_X:+.3f}, "
        f"{INITIAL_BASE_Y:+.3f}, {INITIAL_BASE_YAW:+.3f}) m/rad"
    )
    print(
        f"  table standoff: front_x={table_front_x:.3f} m, "
        f"base_x_max={reach_controller.max_base_x:.3f} m "
        f"(clearance={TABLE_CLEARANCE:.2f} m)"
    )
    print(f"  left start : {left_start.round(3)} m")
    print(f"  right start: {right_start.round(3)} m")
    print(
        f"  grasp yaw  : "
        f"{np.rad2deg(reach_controller.GRASP_YAW_OFFSET):+.1f} deg "
        "(right TCP, world Z; restored when idle)"
    )
    print(f"  planned path duration: {arm_demo.duration:.2f} s (raise both arms and hold)")
    print(
        "  sequence   : idle raise 0.06 m -> hold; clicked object: "
        "distance check -> base_approach (base only) -> "
        "pre_reach -> reach -> close -> lift -> hold "
        "(waist/arms hold during base approach, left gripper open)"
    )
    print("  control chain: MPC@25Hz (supervision) -> IK/WBC@200Hz (torque)")

    # 路径规划接口接管末端目标；关闭拖拽柔顺，走高刚度跟踪。
    ee_interface.enable()
    controller.set_drag_mode(False, False)
    ik.set_drag_mode(False, False)

    control_decimation = 5
    control_dt = sim_dt * control_decimation
    mpc_decimation = 40

    step_count = 0
    last_tau = np.zeros(pin_robot.nv)
    last_f = np.zeros((controller.nc, 3))
    last_base_cmd = np.zeros(pin_robot.base_nv)
    ik_fail = wbc_fail = mpc_fail = 0
    info = {
        "solve_time_ms": float("nan"),
        "waist_locked": False,
        "base_locked": False,
        "tier": "init",
    }
    mpc_info = {"solve_time_ms": float("nan"), "failed": True}
    idle_left0, idle_right0 = arm_demo.target(0.0)
    last_left_target = idle_left0.copy()
    last_right_target = idle_right0.copy()
    next_pick_idx = 0
    next_drag_cancel_idx = 0

    viewer = None
    if not args.headless:
        from interactive_viewer import InteractiveViewer

        viewer = InteractiveViewer(model, data, enable_table_objects=True)
        apply_camera(viewer, CAMERA_VIEWS[0])
        print("Interactive viewer opened; close the window or press ESC to stop.")
        print(
            "Camera views: 1 = overview, 2 = table close-up, 3 = top-down, "
            "4 = waist depth, 5 = right wrist, 6 = left wrist."
        )
        print("Tabletop objects (obj_cube_red, obj_cube_blue, obj_ball, obj_cup):")
        print("  Left-click object   : print coordinates, then reach, grasp and lift it")
        print("  Right-drag object   : move it on the tabletop (cancels reach and retracts)")
        print("  Left-drag empty     : orbit camera | Right-drag empty: pan | Wheel: zoom")
        print("  Shift+left-click    : pick any surface point in the scene")

    run_duration = args.duration
    if run_duration is None and args.headless:
        run_duration = 10.0
    sim_steps = None if run_duration is None else int(run_duration / sim_dt)
    loop_t0 = time.perf_counter()

    while sim_steps is None or step_count < sim_steps:
        if viewer is not None and not viewer.is_running():
            break
        loop_start = time.perf_counter()
        t = step_count * sim_dt

        q, v = mujoco_state_to_pin(data, mapping, pin_robot.base_qpos_idx[2])
        pin_robot.update(q, v)

        # 缓存本控制周期开头的实际左右 TCP 位置，供到达状态机判断收敛。
        right_fid = pin_robot.frame_ids["right_ee"]
        actual_right_pos = pin_robot.data.oMf[right_fid].translation.copy()
        left_fid = pin_robot.frame_ids["left_ee"]
        actual_left_pos = pin_robot.data.oMf[left_fid].translation.copy()

        idle_left_target, idle_right_target = arm_demo.target(t)

        # ---- 无头测试注入：与鼠标左键/右键拖动走同一到达入口 ----
        while (
            next_pick_idx < len(scheduled_picks)
            and t >= scheduled_picks[next_pick_idx][0] - 1e-9
        ):
            _, pick_name = scheduled_picks[next_pick_idx]
            request = _make_pick_request(model, data, pick_name)
            reach_controller.request_reach(
                t,
                request,
                actual_right_pos,
                q[:pin_robot.base_nv],
                idle_left_target,
                actual_left_pos=actual_left_pos,
            )
            next_pick_idx += 1

        while (
            next_drag_cancel_idx < len(scheduled_drag_cancels)
            and t >= scheduled_drag_cancels[next_drag_cancel_idx] - 1e-9
        ):
            reach_controller.cancel_for_drag(
                t, actual_right_pos, idle_right_target
            )
            next_drag_cancel_idx += 1

        # ---- 交互窗口事件：右键拖动取消到达，左键请求启动/切换到达 ----
        if viewer is not None:
            if viewer.is_dragging_table_object():
                reach_controller.cancel_for_drag(
                    t, actual_right_pos, idle_right_target
                )
            for request in viewer.pop_table_pick_requests():
                reach_controller.request_reach(
                    t,
                    request,
                    actual_right_pos,
                    q[:pin_robot.base_nv],
                    idle_left_target,
                    actual_left_pos=actual_left_pos,
                )

        # ---- 动作序列 @ 1 kHz：右臂到达状态机 + 左右 TCP 目标/夹爪开合 ----
        left_target, right_target, grip_left, grip_right = (
            reach_controller.update(
                t,
                actual_right_pos,
                idle_left_target,
                idle_right_target,
                actual_left_pos=actual_left_pos,
            )
        )
        last_left_target = left_target.copy()
        last_right_target = right_target.copy()
        ee_interface.set_both(
            left_target, left_quat0, right_target,
            reach_controller.right_orientation(),
        )
        ee_interface.set_grippers(grip_left, grip_right)
        ee_interface.apply()

        # base_approach 阶段显式锁定腰和双臂，仅允许底盘跟随状态机速度参考
        # 移动；右键取消后的减速阶段也保持上身，停稳进入 pre_reach 后恢复。
        base_approach_active = reach_controller.base_motion_active
        ik.set_base_approach_mode(base_approach_active)
        controller.set_base_approach_mode(base_approach_active)

        mpc_base_ref, base_v_ref = reach_controller.update_base_reference(
            q[:pin_robot.base_nv],
            base_locked=bool(ik.base_locked),
            dt=sim_dt,
            base_relock_pending=bool(
                getattr(ik, "base_relock_pending", False)
            ),
            v_base=v[:pin_robot.base_nv],
        )
        # 底盘在接近阶段采用显式速度接口，不再让 IK/WBC 同时求解底盘
        # 速度/加速度任务，否则同一自由度会被两套执行路径重复驱动。
        ik.set_base_velocity_reference(None)
        controller.set_base_velocity_reference(None)

        # ---- Whole-body MPC @ 25 Hz ----
        if step_count % mpc_decimation == 0:
            try:
                q_seq, v_seq, _ddq_seq, mpc_info = mpc.solve(
                    q, v, left_target, right_target, base_ref=mpc_base_ref
                )
                if (
                    mpc_info.get("failed", False)
                    or not np.all(np.isfinite(q_seq))
                    or not np.all(np.isfinite(v_seq))
                ):
                    mpc_fail += 1
                else:
                    ref_buffer.set_plan(
                        q_seq, v_seq, _ddq_seq, sim_dt * mpc_decimation
                    )
                    ik.set_mpc_reference(q_seq[1], v_seq[1])
            except Exception as exc:
                mpc_fail += 1
                mpc_info = {"solve_time_ms": float("nan"), "failed": True}
                if mpc_fail == 1:
                    print(f"[mpc] solve failed: {exc}")

        # ---- 底层 IK/WBC @ 200 Hz ----
        if step_count % control_decimation == 0:
            try:
                q_ik, qd_ik, _ = ik.step(q, v=v)
                controller.set_joint_reference(q_ik, qd_ik)
            except Exception as exc:
                ik_fail += 1
                if ik_fail == 1:
                    print(f"[ik] solve failed: {exc}")

            try:
                tau, ddq, info = controller.solve(q, v)
                if np.all(np.isfinite(tau)) and np.all(np.isfinite(ddq)):
                    last_tau = tau
                    last_f = info.get("f", np.zeros((controller.nc, 3)))
                else:
                    last_tau = np.zeros(pin_robot.nv)
                    wbc_fail += 1
            except Exception as exc:
                last_tau = np.zeros(pin_robot.nv)
                wbc_fail += 1
                if wbc_fail == 1:
                    print(f"[wbc] solve failed: {exc}")
        else:
            tau = last_tau

        # 底盘由状态机直接给出平滑速度命令；非接近阶段显式保持静止。
        # WBC 的底盘加速度解不参与执行，避免与 MuJoCo 轮地接触衰减形成
        # 双重积分后把上半身保持任务拖入不可行区。
        if base_v_ref is not None:
            last_base_cmd = np.clip(
                base_v_ref,
                -pin_robot.base_velocity_limit,
                pin_robot.base_velocity_limit,
            ).copy()
        else:
            last_base_cmd[:] = 0.0

        # ---- 把底层命令写回 MuJoCo ----
        # 底盘是理想平面速度接口：物理步内先保持底盘静止，避免轮地摩擦
        # 把每一步人为写入的速度当成巨大减速度反作用到上半身；步进后再
        # 按状态机速度精确积分底盘位姿并恢复其速度状态。这样上半身保持
        # 任务只补偿关节重力/惯性，不会因底盘接触冲量而力矩饱和。
        base_qpos_before = data.qpos[base_qposadr].copy()
        data.qvel[base_dofadr] = 0.0
        for i, aid in enumerate(actuator_ids):
            if aid >= 0:
                data.ctrl[aid] = float(last_tau[i])

        mujoco.mj_step(model, data)
        base_qpos = base_qpos_before + last_base_cmd * sim_dt
        base_qpos[2] = _wrap_angle(base_qpos[2])
        data.qpos[base_qposadr] = base_qpos
        data.qvel[base_dofadr] = last_base_cmd
        mujoco.mj_forward(model, data)
        step_count += 1

        # ---- 渲染 + 实时节奏（有窗口时） ----
        if viewer is not None:
            for key in viewer.pop_key_events():
                if key == glfw.KEY_1:
                    apply_camera(viewer, CAMERA_VIEWS[0])
                    print("camera: overview")
                elif key == glfw.KEY_2:
                    apply_camera(viewer, CAMERA_VIEWS[1])
                    print("camera: table close-up")
                elif key == glfw.KEY_3:
                    apply_camera(viewer, CAMERA_VIEWS[2])
                    print("camera: top-down")
                elif key == glfw.KEY_4:
                    apply_fixed_camera(viewer, model, "waist_depth_cam")
                    print("camera: waist depth")
                elif key == glfw.KEY_5:
                    apply_fixed_camera(viewer, model, "wrist_cam_r")
                    print("camera: right wrist")
                elif key == glfw.KEY_6:
                    apply_fixed_camera(viewer, model, "wrist_cam_l")
                    print("camera: left wrist")
            viewer.sync()
            remaining = sim_dt - (time.perf_counter() - loop_start)
            if remaining > 0:
                time.sleep(remaining)

        # ---- 每秒打印一次状态 ----
        if step_count % 1000 == 0:
            actual = _tcp_positions(pin_robot)
            err = max(
                float(np.linalg.norm(actual["left"] - left_target)),
                float(np.linalg.norm(actual["right"] - right_target)),
            )
            if reach_controller.state == "idle":
                reach_status = "reach=idle"
            elif reach_controller.state == "base_approach":
                base_goal = reach_controller.base_goal
                base_pos_err = float(np.linalg.norm(
                    base_goal[:2] - q[:2]
                ))
                reach_status = (
                    f"reach=base_approach"
                    f"(goal={base_goal.round(3)},"
                    f"base_err={base_pos_err:.3f},"
                    f"settle={reach_controller.base_settle_time:.2f}s)"
                )
            else:
                reach_err = float(
                    np.linalg.norm(actual["right"] - right_target)
                )
                reach_status = (
                    f"reach={reach_controller.state}"
                    f"(target={reach_controller.reach_pos.round(3)},"
                    f"err={reach_err:.4f})"
                )
            base_pos = data.xpos[base_body_id]
            base_yaw = _wrap_angle(data.qpos[base_qposadr[2]])
            grip_open = 1.0 - float(
                q[controller.robot.joint_index["Arm_R10_Joint"]] / 0.04
            )
            if info.get("base_locked", True):
                reach_layer = "arm" if info.get("waist_locked", True) else "waist"
            else:
                reach_layer = "base"
            print(
                f"t={data.time:6.3f}s | "
                f"ee_err={err:.4f} m | "
                f"{reach_status} | "
                f"grip_r={grip_open:.2f} | "
                f"base=({base_pos[0]:+.3f},{base_pos[1]:+.3f},{base_yaw:+.2f}) | "
                f"lock=(w:{int(bool(info.get('waist_locked')))},"
                f"b:{int(bool(info.get('base_locked')))}) | "
                f"layer={reach_layer} | "
                f"tier={info.get('tier')} | "
                f"mpc={mpc_info.get('solve_time_ms', float('nan')):.1f} ms | "
                f"wbc={info.get('solve_time_ms', float('nan')):.2f} ms | "
                f"fail(ik={ik_fail},wbc={wbc_fail},mpc={mpc_fail})"
            )

    # ---- 收尾统计 ----
    if viewer is not None:
        viewer.close()
    actual = _tcp_positions(pin_robot)
    left_goal, right_goal = last_left_target, last_right_target
    final_err = max(
        float(np.linalg.norm(actual["left"] - left_goal)),
        float(np.linalg.norm(actual["right"] - right_goal)),
    )
    wall_s = time.perf_counter() - loop_t0
    print(
        f"done: wall={wall_s:.1f}s sim={data.time:.2f}s "
        f"final_ee_err={final_err:.4f} m fail(ik={ik_fail},wbc={wbc_fail},mpc={mpc_fail})"
    )
    print(
        f"reach: final_state={reach_controller.state} "
        f"history={' -> '.join(reach_controller.state_history)}"
    )
    for name, body_id in table_object_ids.items():
        center = np.asarray(data.xpos[body_id], dtype=float)
        print(
            f"  {name}: center=({center[0]:+.4f}, "
            f"{center[1]:+.4f}, {center[2]:+.4f}) m"
        )


if __name__ == "__main__":
    main()
