"""Composite floating-base whole-body controller for the GENTO LUNA robot.

The chassis (``base_Link`` + wheels) is no longer frozen.  A composite
rigid-body model is built by welding the eight wheel joints and inserting three
base joints (``base_slide_x``, ``base_slide_y``, ``base_yaw``) above the
original tree root, so Pinocchio sees ``nq = nv = 29``: the first three
degrees of freedom are the world-frame x/y/yaw chassis pose and the remaining
26 are the upper body (torso, arms, grippers and head).  The base is an ideal
velocity-driven planar platform: the QP solves the base acceleration ``ddq[:3]``
from wheel-ground contact forces subject to a Coulomb friction cone, and the
caller integrates it into a base velocity command instead of writing any
generalized force for the base back to MuJoCo.

The inverse-dynamics QP minimizes, in a least-squares sense:

  * Cartesian position/orientation tracking of the left and right TCP frames
    (``TCP_Link_L`` / ``TCP_Link_R``), driven by mocap targets;
  * a soft posture task holding the head and grippers near their nominal
    configuration, plus a much weaker posture task on the torso so the waist
    can participate in reaching motions;
  * an optional joint-space tracking task that follows an external reference
    (``q_des``/``qd_des`` from the upper-level IK), resolving the arm/torso
    redundancy toward the IK solution while the Cartesian tasks keep the TCP
    frames accurate;
  * torque and acceleration regularization.

subject to the composite equations of motion
``M ddq + h(q,v) + D v = tau + Jc^T f`` (``D`` is the viscous joint-damping
diagonal and ``Jc`` maps the wheel-ground contact forces ``f`` into the base
degrees of freedom) and per-joint effort limits read from the URDF.  The four
wheel contact forces are each constrained by a linearized Coulomb friction
cone: ``f_z >= 0``, the total normal force equals the robot weight, and the
tangential force at every contact lies inside a polyhedral cone
``n_k . (f_x, f_y) <= mu f_z``.  This keeps the commanded base acceleration
physically realizable without the wheels slipping.  A hard inequality caps the
one-step-integrated joint velocity with a separate, tighter limit for the
three base DOFs, and an increased ``ddq`` regularization softly limits
acceleration, so aggressive mocap drags cannot whip the light head/gripper
links past a safe speed.  A hard inequality keeps the projected center of mass
inside the chassis support bounds over a short prediction horizon, so
whole-body motion cannot tip the chassis.  The COM stability constraint is
computed in the chassis frame, where the three base columns of the COM
Jacobian are exactly zero (moving the base does not change the COM projection
onto the chassis), so the constraint only depends on the 26 upper-body joints.
Before each solve a three-tier reachability layer decides which degrees of
freedom participate: if both TCP targets lie within arm reach the waist is
pinned and the base held in place; if only the upper body (waist + arms) can
reach them the waist is released but the base stays; only when even that is
insufficient does the base unlock and move (this automatic base motion can be
disabled with ``PinocchioRobot.set_base_motion_enabled(False)``).  Tier switches use hysteresis
through ``ARM_REACH_LOCK_MARGIN`` / ``ARM_REACH_UNLOCK_MARGIN``.
The constraints are solved through a fallback chain (full -> relaxed velocity
-> no velocity cap -> dynamics + effort limits only, dropping the friction
cone and COM constraint in the last tier), so an infeasible strict tier
degrades to a still physically bounded solution instead of dropping the
torque.
"""

from __future__ import annotations

import tempfile
import time
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
import osqp
import pinocchio as pin
from scipy import sparse


ARM_JOINT_PREFIXES = ("Joint1_", "Joint2_", "Joint3_", "Joint4_",
                      "Joint5_", "Joint6_", "Joint7_")
TORSO_JOINT_PREFIXES = ("Gento Luna_Leg_",)
HEAD_JOINT_PREFIXES = ("Head_",)
GRIPPER_JOINT_PREFIXES = ("Arm_L1", "Arm_R1")

# 浮动底盘的三个平面关节。复合刚体模型里它们是 Pinocchio 的前三个自由度：
#   base_slide_x -> 世界系 x 平移
#   base_slide_y -> 世界系 y 平移
#   base_yaw     -> 绕世界 z 轴的偏航
BASE_JOINT_NAMES = ("base_slide_x", "base_slide_y", "base_yaw")
BASE_Q_LOWER = np.array([-100.0, -100.0, -100.0])
BASE_Q_UPPER = np.array([100.0, 100.0, 100.0])
# 底盘由地面接触力驱动（摩擦锥模型），没有广义执行器，因此 QP 里把底盘三
# 个自由度的 tau 强制为 0；底盘加速度由轮地接触力决定，不再当成自由变量。
BASE_EFFORT = np.array([0.0, 0.0, 0.0])
# 底盘速度硬上限：x/y 平动 m/s，yaw rad/s。
BASE_VELOCITY_LIMIT = np.array([0.6, 0.6, 0.5])

# 轮地接触点在底盘坐标系（base_Link 系）里的位置，x/y 取 MJCF 中四个
# wheel_Link_2 的轮心水平坐标，接触点落在 z=0 的地面上。四个点构成支撑
# 多边形，QP 里对每个点施加库仑摩擦锥约束。
BASE_CONTACT_POINTS = np.array([
    [0.229, 0.217],
    [0.229, -0.217],
    [-0.229, 0.217],
    [-0.229, -0.217],
])
# 轮地库仑摩擦系数（对应 MJCF 地面的 sliding friction 0.8）。
FRICTION_MU = 0.8
# 摩擦锥的线性化面数。真实的二次锥 sqrt(fx^2+fy^2) <= mu*fz 是二阶锥，
# OSQP（QP 求解器）只能用线性不等式近似，8 面内接棱锥已非常接近真锥。
FRICTION_FACETS = 8

# Natural-hang default arm posture in radians.  Each list holds the seven
# 1-DoF arm joint values (Joint1 .. Joint7) for one side.  Together they put
# the TCP beside the hip with the tool axis pointing straight down, so the
# robot starts in a relaxed arms-at-the-side pose instead of the URDF neutral
# horizontal pose.  The values were obtained with a small least-squares pose
# optimization that matches TCP positions [0.12, +/-0.24, 0.75] m.
LEFT_ARM_HANG = np.array([1.3383, -1.0574, 0.438,
                          -0.9984, -0.0755, 0.4383, 0.0262])
RIGHT_ARM_HANG = np.array([-1.3462, -1.0540, -0.4200,
                           -0.9987, -0.0009, 0.4393, 0.0073])

# 腰身锁定的滞回阈值。目标距肩关节的距离 <= 单臂最大可达半径 * 内阈值时锁腰；
# 已锁定时只有距离超过可达半径 * 外阈值才解锁。阈值不取到 1.0，而是给固定
# 末端姿态、关节限位和方向性留出余量，避免几何上接近伸直、实际却差几厘米才
# 到达的目标被错误锁腰。内外阈值错开，避免边界附近反复锁/解锁。
ARM_REACH_LOCK_MARGIN = 0.90
ARM_REACH_UNLOCK_MARGIN = 0.95

# 腰身/底盘从解锁态重新锁回的速度门控。可达性判据只看几何和预测质心，
# 但若腰身或底盘仍在高速运动，立刻施加刚性保持任务会在动力学耦合下产生
# 很大的瞬时反力。先通过软制动把速度降下来，再重新锁定，切换才连续。
WAIST_RELOCK_SPEED = 0.25       # rad/s
BASE_RELOCK_LINEAR_SPEED = 0.03 # m/s
BASE_RELOCK_YAW_SPEED = 0.05    # rad/s


def _lock_wheels_urdf(urdf_path: str | Path) -> Path:
    """Return a temporary URDF with every wheel joint welded."""
    tree = ET.parse(urdf_path)
    root = tree.getroot()
    for joint in root.findall("joint"):
        if "wheel_joint" in joint.get("name", ""):
            joint.set("type", "fixed")
    fd, path = tempfile.mkstemp(suffix=".urdf")
    with open(fd, "w", encoding="utf-8") as handle:
        tree.write(handle, encoding="unicode", xml_declaration=True)
    return Path(path)


def _composite_urdf(urdf_path: str | Path) -> Path:
    """把固定底座 URDF 扩展成“浮动底盘 + 上半身”的复合刚体模型。

    具体做法：把八个轮子关节焊接成 fixed，然后在原有树根之上插入三个无质量
    link（``base_world`` / ``base_x_link`` / ``base_y_link``）和三个平面关节
    （``base_slide_x`` / ``base_slide_y`` / ``base_yaw``），链式关系为
    ``base_world -> base_x_link -> base_y_link -> base_Link``。这样 Pinocchio
    构建出的模型前三个自由度就是世界系 x/y/yaw 的底盘位姿，后面的 26 个自由
    度仍然是原来的躯干、头、双臂与夹爪。
    """
    tree = ET.parse(urdf_path)
    root = tree.getroot()
    for joint in root.findall("joint"):
        if "wheel_joint" in joint.get("name", ""):
            joint.set("type", "fixed")

    def add_link(name):
        link = ET.SubElement(root, "link")
        link.set("name", name)
        return link

    def add_joint(name, jtype, parent, child, axis):
        joint = ET.SubElement(root, "joint")
        joint.set("name", name)
        joint.set("type", jtype)
        origin = ET.SubElement(joint, "origin")
        origin.set("xyz", "0 0 0")
        origin.set("rpy", "0 0 0")
        p = ET.SubElement(joint, "parent")
        p.set("link", parent)
        c = ET.SubElement(joint, "child")
        c.set("link", child)
        a = ET.SubElement(joint, "axis")
        a.set("xyz", axis)
        limit = ET.SubElement(joint, "limit")
        if jtype == "prismatic":
            limit.set("lower", "-100")
            limit.set("upper", "100")
        else:
            limit.set("lower", "-6.283185307179586")
            limit.set("upper", "6.283185307179586")
        limit.set("effort", "10000")
        limit.set("velocity", "5")
        return joint

    for name in ("base_world", "base_x_link", "base_y_link"):
        add_link(name)
    add_joint("base_slide_x", "prismatic", "base_world", "base_x_link", "1 0 0")
    add_joint("base_slide_y", "prismatic", "base_x_link", "base_y_link", "0 1 0")
    add_joint("base_yaw", "revolute", "base_y_link", "base_Link", "0 0 1")

    fd, path = tempfile.mkstemp(suffix=".urdf")
    with open(fd, "w", encoding="utf-8") as handle:
        tree.write(handle, encoding="unicode", xml_declaration=True)
    return Path(path)


def _urdf_joint_data(urdf_path: str | Path) -> dict[str, dict]:
    """Return lower/upper limits and effort for every movable URDF joint."""
    tree = ET.parse(urdf_path)
    root = tree.getroot()
    data = {}
    for joint in root.findall("joint"):
        if joint.get("type", "") == "fixed":
            continue
        limit = joint.find("limit")
        if limit is None:
            continue
        data[joint.get("name")] = {
            "lower": float(limit.get("lower") or 0),
            "upper": float(limit.get("upper") or 0),
            "effort": float(limit.get("effort") or 0),
        }
    return data


def quat_wxyz_to_rotation(qwxyz) -> np.ndarray:
    qw, qx, qy, qz = qwxyz
    return pin.Quaternion(qw, qx, qy, qz).toRotationMatrix()


class PinocchioRobot:
    """“浮动底盘 + 上半身”的复合刚体 Pinocchio 模型。

    前三个自由度是世界系 x/y/yaw 的底盘位姿，后面 26 个自由度是原来的躯干、
    头、双臂与夹爪。除了完整模型 ``model``，还保留一个只含 26 个上半身自由度
    的固定底座模型 ``com_model``，专门用来计算底盘坐标系里的整车质心及其
    雅可比/加速度偏置：底盘整体平移/旋转时，质心在底盘坐标系里的位置不变，
    所以质心稳定约束本质上只取决于 26 个上半身关节。
    """

    def __init__(self, urdf_path: str | Path, default_effort: float = 80.0):
        urdf_path = Path(urdf_path)
        self.urdf_path = urdf_path

        composite_urdf = _composite_urdf(urdf_path)
        try:
            self.model = pin.buildModelFromUrdf(str(composite_urdf))
        finally:
            composite_urdf.unlink(missing_ok=True)

        locked_urdf = _lock_wheels_urdf(urdf_path)
        try:
            self.com_model = pin.buildModelFromUrdf(str(locked_urdf))
        finally:
            locked_urdf.unlink(missing_ok=True)

        self.data = self.model.createData()
        self.com_data = self.com_model.createData()
        self.nq = self.model.nq
        self.nv = self.model.nv
        self.na = self.nv
        self.base_nv = len(BASE_JOINT_NAMES)
        self.base_qpos_idx = np.arange(self.base_nv, dtype=int)
        self.base_v_idx = np.arange(self.base_nv, dtype=int)
        self.base_velocity_limit = BASE_VELOCITY_LIMIT.copy()
        # 是否允许可达性层在腰+手臂都不可达时自动解锁底盘。通用控制器默认
        # 允许；演示程序若由用户手动定位物体，可关闭该开关，让底盘始终保持
        # 固定，只由腰部与手臂尽量够取。
        self.allow_base_motion = True
        # 整车总质量，用于摩擦锥的“法向力之和 = 总重”平衡约束。
        self.total_mass = float(
            sum(inertia.mass for inertia in self.model.inertias)
        )
        # Viscous joint damping read from the URDF <dynamics> elements. 注入的
        # 底盘关节没有 <dynamics>，Pinocchio 会默认给 0，正好符合速度接口。
        self.damping = np.asarray(self.model.damping, dtype=float).copy()

        # Pinocchio joint order for the composite URDF. 前三项是底盘关节。
        self.joint_names = [self.model.names[i] for i in range(1, self.model.njoints)]
        self.joint_index = {name: i for i, name in enumerate(self.joint_names)}
        self.torso_dof_rows = np.array(
            [i for i, name in enumerate(self.joint_names)
             if name.startswith(TORSO_JOINT_PREFIXES)],
            dtype=int,
        )
        for i, name in enumerate(BASE_JOINT_NAMES):
            if self.joint_index[name] != i:
                raise RuntimeError(f"Base joint {name} is not the {i}-th DOF")

        joint_data = _urdf_joint_data(urdf_path)
        upper_names = [n for n in self.joint_names if n not in BASE_JOINT_NAMES]
        self.q_min = np.concatenate([
            BASE_Q_LOWER,
            np.array([joint_data[n]["lower"] for n in upper_names]),
        ])
        self.q_max = np.concatenate([
            BASE_Q_UPPER,
            np.array([joint_data[n]["upper"] for n in upper_names]),
        ])
        self.effort = np.concatenate([
            BASE_EFFORT,
            np.array([joint_data[n]["effort"] or default_effort
                      for n in upper_names]),
        ])

        # 复合模型（前 3 底盘 + 后 26 上半身）到固定底座 COM 模型（26 自由度）
        # 的列映射。底盘列映射到 -1（不参与质心约束），上半身按名称对齐。
        com_names = [self.com_model.names[i]
                     for i in range(1, self.com_model.njoints)]
        com_index = {name: i for i, name in enumerate(com_names)}
        self.com_col_of = np.array(
            [-1 if name in BASE_JOINT_NAMES else com_index[name]
             for name in self.joint_names],
            dtype=int,
        )
        self.upper_dof_rows = np.flatnonzero(self.com_col_of >= 0)
        self.upper_com_cols = self.com_col_of[self.upper_dof_rows]

        self.frame_ids = {
            "left_ee": self.model.getFrameId("TCP_Link_L"),
            "right_ee": self.model.getFrameId("TCP_Link_R"),
        }
        for name, fid in self.frame_ids.items():
            if fid >= len(self.model.frames):
                raise RuntimeError(f"Missing URDF frame: {name}")

        # 肩关节坐标系和单臂最大可达半径，用于“目标在双臂可达范围内则锁腰”的
        # 判断。半径 = 从肩关节沿手臂链到 TCP 的各段连杆长度之和（在零位姿态
        # 下量取），等于把手臂完全伸直时的最大端部距离。复合模型里这些帧都在
        # 世界系，与 world 系 mocap 目标可直接相减。
        self.shoulder_frames = {
            "left": self.model.getFrameId("Joint1_L"),
            "right": self.model.getFrameId("Joint1_R"),
        }
        q_neutral = pin.neutral(self.model)
        pin.forwardKinematics(self.model, self.data, q_neutral)
        pin.updateFramePlacements(self.model, self.data)
        self.arm_reach = {}
        for side, suffix in (("left", "L"), ("right", "R")):
            chain = [self.shoulder_frames[side]]
            chain += [self.model.getFrameId(f"Joint{k}_{suffix}")
                      for k in range(2, 8)]
            chain += [self.model.getFrameId(f"TCP_Link_{suffix}")]
            reach = 0.0
            for prev, curr in zip(chain[:-1], chain[1:]):
                reach += float(np.linalg.norm(
                    self.data.oMf[curr].translation
                    - self.data.oMf[prev].translation
                ))
            self.arm_reach[side] = reach

        # 上半身整体可达半径：腰身和手臂都完全伸开时，从底盘原点出发的 TCP
        # 最大三维距离。采样只在上半身 26 个关节范围内进行，底盘保持零点。
        rng = np.random.default_rng(0)
        upper_reach = 0.0
        for _ in range(800):
            q_sample = pin.neutral(self.model)
            for j in range(self.base_nv, self.nv):
                q_sample[j] = float(rng.uniform(self.q_min[j], self.q_max[j]))
            pin.forwardKinematics(self.model, self.data, q_sample)
            pin.updateFramePlacements(self.model, self.data)
            for side in ("left", "right"):
                dist = float(np.linalg.norm(
                    self.data.oMf[self.frame_ids[f"{side}_ee"]].translation
                ))
                upper_reach = max(upper_reach, dist)
        self.upper_body_reach = float(upper_reach)

        # Nominal posture used by the soft posture task.  The torso, head and
        # grippers stay at the URDF neutral configuration, while the two 7-DoF
        # arms default to a natural hanging pose (TCPs beside the hips)
        # instead of the neutral horizontal pose.
        self.q_ref = pin.neutral(self.model)
        for side, values in (("L", LEFT_ARM_HANG), ("R", RIGHT_ARM_HANG)):
            for k, value in enumerate(values):
                joint_name = f"Joint{k + 1}_{side}"
                self.q_ref[self.joint_index[joint_name]] = float(value)
        self.q = self.q_ref.copy()
        self.v = np.zeros(self.nv)

        # 夹爪关节索引与行程（q 为手指平移量，0 = 全开，0.04 = 全闭）。
        # 开合参考独立于 robot.q_ref 维护，由 set_gripper_targets 动态写入，
        # 供 WBC/IK 的姿态任务跟踪。
        self.gripper_joints = {
            "left": [self.joint_index["Arm_L10_Joint"],
                     self.joint_index["Arm_L11_Joint"]],
            "right": [self.joint_index["Arm_R10_Joint"],
                      self.joint_index["Arm_R11_Joint"]],
        }
        self.gripper_range = (0.0, 0.04)

        # 采样结束后把 data 恢复到名义姿态，避免调用方在未 update 前读到
        # 随机采样留下的中间位姿。
        pin.forwardKinematics(self.model, self.data, self.q_ref)
        pin.updateFramePlacements(self.model, self.data)

    def set_base_motion_enabled(self, enabled: bool) -> None:
        """启用/禁止可达性层自动解锁底盘。

        关闭后仍允许腰部和手臂参与够取，但底盘始终保持锁定，不会因为目标
        超出上半身可达范围而被 WBC/IK 自动拉走。
        """
        self.allow_base_motion = bool(enabled)

    def base_frame_com(self, q, v):
        """返回底盘坐标系里的整车质心及其雅可比、速度偏置。

        返回 ``(com_rel, J_com_rel, a_bias_rel, v_com_rel)``，其中
        ``J_com_rel`` / ``a_bias_rel`` / ``v_com_rel`` 都是相对复合模型的
        ``nv`` 个自由度，底盘列恒为 0。该量只取决于 26 个上半身关节，因此用
        固定底座的 ``com_model`` 计算再按列映射回 29 维。
        """
        q = np.asarray(q, dtype=float)
        v = np.asarray(v, dtype=float)
        q_upper = q[self.upper_dof_rows]
        v_upper = v[self.upper_dof_rows]
        com_rel = pin.centerOfMass(self.com_model, self.com_data, q_upper).copy()
        J_com_26 = pin.jacobianCenterOfMass(self.com_model, self.com_data, q_upper)
        dvc_dq = pin.getCenterOfMassVelocityDerivatives(self.com_model, self.com_data)
        J_com_rel = np.zeros((3, self.nv))
        J_com_rel[:, self.upper_dof_rows] = J_com_26[:, self.upper_com_cols]
        a_bias_rel = (dvc_dq @ v_upper).copy()
        v_com_rel = J_com_rel @ v
        return com_rel, J_com_rel, a_bias_rel, v_com_rel

    def update(self, q, v) -> None:
        self.q = np.asarray(q, dtype=float).copy()
        self.v = np.asarray(v, dtype=float).copy()
        pin.forwardKinematics(self.model, self.data, self.q, self.v, np.zeros(self.nv))
        pin.computeJointJacobians(self.model, self.data, self.q)
        pin.updateFramePlacements(self.model, self.data)

    def targets_arm_reachable(self, left_target, right_target,
                              margin: float = 1.0) -> bool:
        """判断左右目标是否都在“单臂可达”范围内（腰身不动时）。

        以当前肩关节位置为球心、``arm_reach * margin`` 为球半径。这里只做位置
        层面的判据，姿态可达性由锁腰后的 IK/WBC 约束继续保证，因此这是一个
        “是否解锁腰身”的保守开关，而不是严格的可行性证明。调用前需要保证
        ``self.data.oMf`` 已按当前关节位置更新。
        """
        for side, target in (("left", left_target), ("right", right_target)):
            shoulder = self.data.oMf[self.shoulder_frames[side]].translation
            dist = float(np.linalg.norm(np.asarray(target, dtype=float) - shoulder))
            if dist > self.arm_reach[side] * margin:
                return False
        return True

    def upper_body_reachable(self, q, left_target, right_target,
                             margin: float = 1.0,
                             com_bound_x=None, com_bound_y=None) -> bool:
        """判断两个目标是否都在“腰+手臂”整体可达范围内（底盘不动时）。

        先做几何包络：目标必须在以底盘原点（世界系 ``(q[0], q[1], 0)``）为
        球心、``upper_body_reach * margin`` 为半径的球内，这是必要条件。

        再做稳定性判据：先用阻尼最小二乘 IK 预测腰+手臂朝目标伸出后的上半身
        构型，再检查该预测构型的质心在底盘坐标系里的 x/y 投影是否落在支撑
        多边形 ``com_bound_x`` / ``com_bound_y`` 内。支撑多边形按 ``margin``
        向中心收缩，与几何包络共用同一套滞回系数（锁定时 0.95、解锁时 1.0）。
        当腰+手臂朝目标伸出会把预测质心投影推到支撑域边缘时，判定为“上半身
        不可达”，底盘才会解锁移动，重新把质心带回支撑域中心。
        """
        base_xyz = np.array([float(q[0]), float(q[1]), 0.0])
        reach = self.upper_body_reach * margin
        for target in (left_target, right_target):
            t = np.asarray(target, dtype=float)
            if float(np.linalg.norm(t - base_xyz)) > reach:
                return False

        # 未提供支撑多边形时退回纯几何包络判据。
        if com_bound_x is None or com_bound_y is None:
            return True

        com_rel = self.predicted_upper_body_com(q, left_target, right_target)
        # 支撑多边形中心与半宽，按 margin 收缩后作为进出滞回阈值。
        cx = 0.5 * (com_bound_x[0] + com_bound_x[1])
        hx = 0.5 * (com_bound_x[1] - com_bound_x[0])
        cy = 0.5 * (com_bound_y[0] + com_bound_y[1])
        hy = 0.5 * (com_bound_y[1] - com_bound_y[0])
        if not (
            cx - hx * margin <= com_rel[0] <= cx + hx * margin
            and cy - hy * margin <= com_rel[1] <= cy + hy * margin
        ):
            return False
        return True

    def predicted_upper_body_com(self, q, left_target, right_target,
                                 max_iter: int = 40,
                                 tol: float = 1e-3,
                                 step_scale: float = 0.4,
                                 damping: float = 1e-3):
        """预测腰+手臂朝目标伸出后的上半身质心（底盘坐标系）。

        只更新躯干和双臂关节，头部与夹爪保持在当前位置；底盘三个自由度固定
        在 ``q`` 给定的位姿。用阻尼最小二乘迭代把左右 TCP 朝目标拉动，返回
        收敛（或达到最大迭代次数）时上半身构型的质心投影。目标不可精确到达
        时同样返回“尽力伸出”构型的质心，供可达性层做稳定性判断。
        """
        q = np.asarray(q, dtype=float)
        q_work = q.copy()
        active = np.array([
            i for i in self.upper_dof_rows
            if self.joint_names[i].startswith(TORSO_JOINT_PREFIXES)
            or self.joint_names[i].startswith(ARM_JOINT_PREFIXES)
        ], dtype=int)

        targets = {
            "left_ee": np.asarray(left_target, dtype=float),
            "right_ee": np.asarray(right_target, dtype=float),
        }
        for _ in range(max_iter):
            pin.forwardKinematics(self.model, self.data, q_work)
            pin.computeJointJacobians(self.model, self.data, q_work)
            pin.updateFramePlacements(self.model, self.data)
            j_parts, e_parts = [], []
            err = 0.0
            for frame_name, target in targets.items():
                fid = self.frame_ids[frame_name]
                J = np.asarray(
                    pin.getFrameJacobian(
                        self.model, self.data, fid, pin.LOCAL_WORLD_ALIGNED
                    ),
                    dtype=float,
                )
                p_cur = self.data.oMf[fid].translation
                dp = target - p_cur
                j_parts.append(J[:3, active])
                e_parts.append(dp)
                err += float(np.linalg.norm(dp))
            if err < tol:
                break
            J = np.vstack(j_parts)
            e = np.concatenate(e_parts)
            JTJ = J.T @ J
            lam = damping * max(1.0, float(np.trace(JTJ)) / JTJ.shape[0])
            dq = step_scale * np.linalg.solve(
                JTJ + lam * np.eye(JTJ.shape[0]), J.T @ e
            )
            q_work[active] += dq
            np.clip(q_work[active], self.q_min[active], self.q_max[active],
                    out=q_work[active])

        com_rel = self.base_frame_com(q_work, np.zeros(self.nv))[0]
        # predicted_upper_body_com 会临时改写共享的 kinematics data；返回前
        # 恢复到调用方传入的当前构型，避免后续查询读到预测构型。
        pin.forwardKinematics(self.model, self.data, q)
        pin.computeJointJacobians(self.model, self.data, q)
        pin.updateFramePlacements(self.model, self.data)
        return com_rel

    def evaluate_reachability(self, q, left_target, right_target,
                              waist_locked_prev, base_locked_prev,
                              com_bound_x=None, com_bound_y=None,
                              v=None):
        """评估三层可达性，并给出重新锁定的等待状态。

        三层决策（由内到外，符合工程经验）：
          1) 手臂单独可达            -> 锁腰、锁底盘；
          2) 手臂不可达、腰+手臂可达 -> 解锁腰、锁底盘；
          3) 腰+手臂都不可达          -> 解锁腰、解锁底盘（底盘才移动）。

        若 ``self.allow_base_motion`` 为 False，则第 3 层也保持底盘锁定，
        只解锁腰部并由手臂尽量够取，适用于由用户拖动目标而不是自动移动
        底盘的交互场景。

        每层的进出阈值错开（0.90 锁 / 0.95 解），形成滞回避免目标在边界附近
        来回抖动导致腰身/底盘反复切换。“腰+手臂可达”的判据为：目标在几何
        包络内，且上半身朝目标伸出时预测质心投影仍落在底盘支撑域内。

        从解锁态回到锁定态还要求对应自由度速度低于阈值；速度过高时先保持
        解锁并由控制器软制动，避免高动态下刚性重锁引起动力学反力发散。
        """
        if waist_locked_prev:
            arm_ok = self.targets_arm_reachable(
                left_target, right_target, margin=ARM_REACH_UNLOCK_MARGIN
            )
        else:
            arm_ok = self.targets_arm_reachable(
                left_target, right_target, margin=ARM_REACH_LOCK_MARGIN
            )
        if arm_ok:
            # 手臂已经足够，腰身和底盘都希望锁定；但后续仍需经过速度门控，
            # 不能在底盘或腰身高速运动时直接刚性切回。
            ub_ok = True
        elif base_locked_prev:
            ub_ok = self.upper_body_reachable(
                q, left_target, right_target, margin=ARM_REACH_UNLOCK_MARGIN,
                com_bound_x=com_bound_x, com_bound_y=com_bound_y,
            )
        else:
            ub_ok = self.upper_body_reachable(
                q, left_target, right_target, margin=ARM_REACH_LOCK_MARGIN,
                com_bound_x=com_bound_x, com_bound_y=com_bound_y,
            )

        v_vec = self.v if v is None else np.asarray(v, dtype=float)
        if v_vec.shape != (self.nv,):
            v_vec = self.v
        torso_speed = (
            float(np.max(np.abs(v_vec[self.torso_dof_rows])))
            if self.torso_dof_rows.size else 0.0
        )
        base_lin_speed = float(np.linalg.norm(v_vec[:2]))
        base_yaw_speed = abs(float(v_vec[2])) if self.base_nv > 2 else 0.0
        torso_speed_ok = torso_speed <= WAIST_RELOCK_SPEED
        base_speed_ok = (
            base_lin_speed <= BASE_RELOCK_LINEAR_SPEED
            and base_yaw_speed <= BASE_RELOCK_YAW_SPEED
        )

        if not self.allow_base_motion:
            # 当前任务要求底盘固定，由腰+手臂尽量够取；够不着时交由用户
            # 移动目标物体，而不是自动移动底盘。
            base_locked = True
            base_relock_pending = False
        else:
            base_kinematically_ok = arm_ok or ub_ok
            if base_locked_prev:
                base_locked = base_kinematically_ok
            else:
                base_locked = base_kinematically_ok and base_speed_ok
            base_relock_pending = (
                not base_locked_prev
                and base_kinematically_ok
                and not base_speed_ok
            )

        if base_locked:
            if arm_ok and (waist_locked_prev or torso_speed_ok):
                waist_locked = True
            else:
                waist_locked = False
        else:
            # 底盘尚未停稳时不提前锁腰，否则底盘与腰身同时刚性保持会把
            # 运动的底盘速度通过动力学耦合变成很大的关节反力。
            waist_locked = False
        waist_relock_pending = (
            base_locked and not waist_locked_prev and arm_ok
            and not torso_speed_ok
        )

        return {
            "arm_ok": bool(arm_ok),
            "upper_body_ok": bool(ub_ok),
            "waist_locked": bool(waist_locked),
            "base_locked": bool(base_locked),
            "base_relock_pending": bool(base_relock_pending),
            "waist_relock_pending": bool(waist_relock_pending),
            "torso_speed": torso_speed,
            "base_lin_speed": base_lin_speed,
            "base_yaw_speed": base_yaw_speed,
        }

    def reachability_layer(self, q, left_target, right_target,
                           waist_locked_prev, base_locked_prev,
                           com_bound_x=None, com_bound_y=None, v=None):
        """兼容旧调用，返回 ``(waist_locked, base_locked)``。"""
        state = self.evaluate_reachability(
            q, left_target, right_target,
            waist_locked_prev=waist_locked_prev,
            base_locked_prev=base_locked_prev,
            com_bound_x=com_bound_x,
            com_bound_y=com_bound_y,
            v=v,
        )
        return state["waist_locked"], state["base_locked"]


class WholeBodyQP:
    """“浮动底盘 + 上半身”的逆动力学 QP。

    决策变量 ``z = [ddq(nv), tau(nv), f(3*nc)]``，``nv = 3 底盘 + 26 上半身``，
    ``nc`` 是轮地接触点个数。底盘与手臂在同一组方程里协同求解：底盘三个自由
    度的 tau 被强制为 0，其加速度由四个轮地接触力经摩擦锥约束决定；上层把
    ``ddq[:3]`` 积分成底盘速度命令写回 MuJoCo。
    """

    def __init__(self, robot: PinocchioRobot,
                 com_bound_x=(-0.16, 0.19),
                 com_bound_y=(-0.15, 0.15),
                 com_horizon=0.15,
                 velocity_limit=2.0,
                 dt=0.005,
                 mu: float = FRICTION_MU,
                 friction_facets: int = FRICTION_FACETS,
                 contact_points=None):
        self.robot = robot
        self.nv = robot.nv
        # 接触点与摩擦锥参数。每个接触点贡献 3 个接触力分量（fx, fy, fz），
        # 追加在 tau 之后进入决策变量。
        if contact_points is None:
            contact_points = BASE_CONTACT_POINTS
        self.contact_points = np.asarray(contact_points, dtype=float)
        self.nc = self.contact_points.shape[0]
        self.mu = float(mu)
        self.friction_facets = int(friction_facets)
        self._f_start = 2 * self.nv
        self.nvar = 2 * self.nv + 3 * self.nc
        # 摩擦约束块行数：每个接触点 facets 条摩擦锥半平面 + 1 条单边 fz>=0，
        # 再加 1 条“法向力之和 = 总重”的等式。
        self._ncon_friction = self.nc * self.friction_facets + self.nc + 1

        # Cartesian task gains (position and orientation).  Lower than the
        # original 80/18 so that large mocap errors do not command an
        # unrealistic joint acceleration before the hard limits engage.
        self.kp_pos = 45.0
        self.kd_pos = 16.0
        self.kp_rot = 30.0
        self.kd_rot = 10.0
        self.w_task = 1.0
        # 拖拽柔顺模式下的低阻抗任务增益：人手拖拽时降低末端刚度，使机器人
        # 顺从外力而不是硬性追点，手感更柔。左右臂分开，拖拽一侧柔顺、另一侧
        # 保持高刚度盯住原位，避免被拖侧跟着乱飘。
        self.drag_active = {"left": False, "right": False}
        self.kp_pos_drag = 12.0
        self.kd_pos_drag = 6.0
        self.kp_rot_drag = 8.0
        self.kd_rot_drag = 4.0
        self.w_task_drag = 0.35

        # 头部姿态保持任务。头部只需要回到中立位，不参与夹持，因此保留
        # 原来的软增益，避免高增益姿态任务通过动力学耦合干扰双臂。
        self.kp_posture = 60.0
        self.kd_posture = 15.0
        self.w_posture = 0.5

        # 夹爪独立的任务参数。夹爪是 prismatic 关节，质量很小；若沿用头部的
        # 软增益，闭合时力矩不足以夹住桌面物体；若直接提高全局姿态增益，又会
        # 把头部一起变硬并与 TCP 姿态任务争抢，导致抓取时腕部倾斜。因此这里
        # 单独给夹爪设置高增益，同时用较低权重和力矩上限约束夹持力，让末端
        # Cartesian 任务始终优先保持 TCP 姿态。
        self.kp_gripper = 1200.0
        self.kd_gripper = 50.0
        self.w_gripper = 0.5
        self.gripper_effort_limit = 4.0

        # Weaker posture gains for the torso, so the waist can move.
        self.kp_torso = 12.0
        self.kd_torso = 10.0
        self.w_torso = 0.08

        # 手臂冗余自由度的关节限位回避。7 DoF 手臂相对 6D TCP 位姿任务仍有
        # 一个零空间自由度；若不加约束，逆动力学求解会沿该自由度漂到肘/腕
        # 限位，随后位姿任务无法再保持夹爪姿态。这里只在关节进入危险边距时
        # 产生把关节推回安全区的期望加速度，并通过 TCP 任务的零空间投影加入，
        # 因而不占用末端位置/姿态自由度。
        self.arm_limit_margin = 0.25
        self.kp_arm_limit = 18.0
        self.kd_arm_limit = 6.0
        self.w_arm_limit = 0.08

        self.w_tau = 5e-4
        # 接触力的小幅正则化：法向力总和已被等式钉住，这里只是给 fx/fy 一个
        # 极小的对角项避免 P 半正定，数值上不会改变解。
        self.w_f = 1e-6
        # ddq 的正则化权重。它是对关节加速度的软限制：比原来的 1e-4 大，
        # 能在不引入“不可行死锁”的情况下抑制瞬时巨大力矩/抖动。
        self.w_ddq = 1e-3
        # 底盘加速度单独的正则化权重。底盘惯性大，给它更大的软阻尼，让底盘
        # 只有在手臂实在够不到时才平缓移动。
        self.w_base_acc = 8e-3

        # COM stability constraint.  ``com_bound_x/y`` are [min, max] meters
        # and ``com_horizon`` is the one-step prediction horizon in seconds.
        # 取 0.15 s 而不是更短的 0.05 s：预测得越远，控制器就会更早、以更小
        # 的加速度把质心拉回支撑域，既更保守也更不容易和力矩限位冲突。
        self.com_bound_x = np.asarray(com_bound_x, dtype=float)
        self.com_bound_y = np.asarray(com_bound_y, dtype=float)
        self.com_horizon = float(com_horizon)

        # 关节速度硬上限。速度约束按控制周期 dt 做一阶积分：
        #   v_min <= v + ddq * dt <= v_max
        # 加速度不设硬约束（否则速度略微超界时 QP 会不可行、连续失败），
        # 改用上面加大的 w_ddq 做软限制。这样既堵住“猛拖 -> 巨大 ddq -> 甩飞”
        # 的路径，又保证求解器始终有可行解、失败后能自动恢复。
        self.velocity_limit = float(velocity_limit)
        # 回退时允许的速度上限：满约束 2.0 与质心/力矩冲突时，放宽到 5.0
        # 而不是完全取消，既保留“不甩飞”的能力，又给 QP 留出可行空间。
        self.relaxed_velocity_limit = 5.0
        # 底盘速度上限不回退，始终保持在 [0.6, 0.6, 0.5]。
        self.base_velocity_limit = robot.base_velocity_limit.copy()
        self.dt = float(dt)

        self.targets = {}
        self.target_R = {}
        self.last_solution = np.zeros(self.nvar)

        # 各回退层级的约束行数。满约束和“放宽速度”层都包含速度限位，因此
        # 行数相同，只是速度上限不同；去掉速度限位后少 nv 行；最底层只保留
        # 动力学和力矩限位，摩擦锥与质心约束一并去掉（必然可行）。
        self._ncon_full = 3 * self.nv + 4 + self._ncon_friction
        self._ncon_relaxed = 3 * self.nv + 4 + self._ncon_friction
        self._ncon_novel = 2 * self.nv + 4 + self._ncon_friction
        self._ncon_min = 2 * self.nv

        # OSQP 需要固定稀疏模式，这里为每一种约束组合预建 A 模板。P 与决策
        # 变量维度有关，所有层级共用同一个 P 模板，只有 A 的行数不同。
        self._P_template = sparse.csc_matrix(
            np.triu(np.ones((self.nvar, self.nvar)))
        )
        self._A_full_template = sparse.csc_matrix(
            np.ones((self._ncon_full, self.nvar))
        )
        self._A_relaxed_template = sparse.csc_matrix(
            np.ones((self._ncon_relaxed, self.nvar))
        )
        self._A_novel_template = sparse.csc_matrix(
            np.ones((self._ncon_novel, self.nvar))
        )
        self._A_min_template = sparse.csc_matrix(
            np.ones((self._ncon_min, self.nvar))
        )
        self._solver = None          # 满约束求解器
        self._solver_relaxed = None  # 放宽速度上限的求解器
        self._solver_novel = None    # 去掉速度限位、保留质心约束的求解器
        self._solver_min = None      # 只保留动力学与力矩限位的求解器

        # Joint groups: arms and torso are free; head and grippers have separate
        # posture tasks so gripper closing no longer stiffens the head.
        self.arm_mask = np.array(
            [name.startswith(ARM_JOINT_PREFIXES) for name in robot.joint_names]
        )
        self.torso_mask = np.array(
            [name.startswith(TORSO_JOINT_PREFIXES) for name in robot.joint_names]
        )
        self.head_mask = np.array(
            [name.startswith(HEAD_JOINT_PREFIXES) for name in robot.joint_names]
        )
        self.gripper_mask = np.array(
            [name.startswith(GRIPPER_JOINT_PREFIXES) for name in robot.joint_names]
        )
        self.hold_mask = self.head_mask | self.gripper_mask
        self.base_mask = np.arange(robot.base_nv, dtype=int)
        self._head_rows = np.flatnonzero(self.head_mask)
        self._gripper_rows = np.flatnonzero(self.gripper_mask)
        # 兼容旧属性名：表示所有由姿态任务保持的关节。
        self._posture_rows = np.flatnonzero(self.hold_mask)
        self._torso_rows = np.flatnonzero(self.torso_mask)
        self._arm_rows_by_side = {
            side: np.array([
                i for i, name in enumerate(robot.joint_names)
                if name.startswith(ARM_JOINT_PREFIXES)
                and name.endswith(f"_{suffix}")
            ], dtype=int)
            for side, suffix in (("left", "L"), ("right", "R"))
        }
        # 头部与夹爪的姿态参考。初始等于 robot.q_ref（头部/夹爪中立位），
        # 夹爪开合时只改夹爪部分，头部始终保持中立。
        self.posture_ref = robot.q_ref.copy()

        # 关节空间跟踪任务：跟踪外部参考（例如上层 IK 给出的 q_des/qd_des）。
        # 跟踪底盘 + 手臂 + 躯干，头部和夹爪仍由上面的姿态保持任务负责。
        # 该任务只应作为冗余自由度的一个柔顺引导，不能做成硬跟踪：增益过高时
        # 会与末端 Cartesian 任务争抢，25 Hz 的 MPC 参考阶跃经 IK 传入后被放大，
        # 导致初始位置双臂持续晃动。因此把刚度/阻尼调成软值。
        self.w_track = 0.25
        self.kp_track = 12.0
        self.kd_track = 6.0
        self.q_ref_track = robot.q_ref.copy()
        self.qd_ref_track = np.zeros(self.nv)
        self.track_enabled = False
        self._track_rows = np.flatnonzero(
            self.arm_mask | self.torso_mask | (np.arange(self.nv) < robot.base_nv)
        )

        # 腰身锁定状态：目标在双臂单独可达范围内时锁定腰身（强保持），超出后
        # 再解锁让腰身参与够取。waist_q_hold 记录锁定时腰身的关节位置。
        self.waist_locked = False
        self.waist_q_hold = robot.q_ref[self._torso_rows].copy()
        self.kp_waist_lock = 150.0
        self.kd_waist_lock = 32.0
        self.w_waist_lock = 1.0
        self.lock_margin = ARM_REACH_LOCK_MARGIN
        self.unlock_margin = ARM_REACH_UNLOCK_MARGIN

        # 可达性评估层状态。waist_locked=True 表示当前处于“手臂单独可达”层，
        # 腰身被钉住；base_locked=True 表示底盘不参与（第 1/2 层），只有第 3
        # 层（腰+手臂都不可达）才解锁底盘。
        self.base_locked = False
        self.base_relock_pending = False
        # 底盘锁定时把底盘速度拉回 0 的软任务。目标减速度限制在
        # ``base_hold_accel_limit`` 内，底盘以工程上可接受的最大减速度平稳
        # 停下；``w_base_hold`` 在 ddq 空间表达该任务，足够压过底盘加速度
        # 正则化项，确保锁定后底盘真正停住而不是缓慢漂移。
        self.w_base_hold = 20.0
        self.base_hold_accel_limit = np.array([3.0, 3.0, 4.0])
        # 腰身等待重新锁定时使用的平缓制动任务。强位置保持会把腰身猛地拉回
        # 旧的 waist_q_hold；这里先限制减速度把速度平滑降下来，低于阈值后再
        # 在当前姿态原地锁定。
        self.waist_relock_pending = False
        self.w_waist_brake = 3.0
        self.waist_brake_accel_limit = 12.0
        # 上层给出的底盘速度参考（x/y/yaw）。只有底盘解锁时才生效；底盘锁定
        # 时仍使用上面的平稳刹停任务，保持原有分层控制逻辑不变。
        self.base_velocity_ref = np.zeros(robot.base_nv)
        self.base_velocity_ref_enabled = False
        self.w_base_velocity_ref = 2.0
        self.base_ref_accel_limit = np.array([0.6, 0.6, 0.8])
        # 显式底盘接近模式：只移动底盘，腰、头、双臂和夹爪保持进入模式时
        # 的关节构型。该模式由 manipulation_demo 的 base_approach 状态机
        # 显式开关，优先于自动可达性锁定逻辑。
        self.base_approach_mode = False
        self._approach_q_hold = None
        self.kp_base_approach = 100.0
        self.kd_base_approach = 25.0
        self.w_base_approach = 1.0
        self.w_base_approach_velocity_ref = 20.0

    @staticmethod
    def _pack_csc(dense, template):
        """Copy ``dense`` into a CSC matrix with ``template``'s fixed pattern."""
        out = template.copy()
        for col in range(dense.shape[1]):
            start = template.indptr[col]
            end = template.indptr[col + 1]
            rows = template.indices[start:end]
            out.data[start:end] = dense[rows, col]
        return out

    def set_cartesian_targets(self, left_pos, left_quat_wxyz,
                              right_pos, right_quat_wxyz) -> None:
        """设置左右 TCP 的笛卡尔目标位姿（位置 + 姿态）。"""
        self.targets["left_ee"] = np.asarray(left_pos, dtype=float).copy()
        self.targets["right_ee"] = np.asarray(right_pos, dtype=float).copy()
        self.target_R["left_ee"] = quat_wxyz_to_rotation(left_quat_wxyz)
        self.target_R["right_ee"] = quat_wxyz_to_rotation(right_quat_wxyz)

    def update_targets_from_mocap(self, left_pos, left_quat_wxyz,
                                  right_pos, right_quat_wxyz) -> None:
        """mocap 目标入口，与 ``set_cartesian_targets`` 等价。"""
        self.set_cartesian_targets(left_pos, left_quat_wxyz,
                                   right_pos, right_quat_wxyz)

    def set_drag_mode(self, left_active, right_active=None) -> None:
        """切换拖拽柔顺模式，支持左右臂分别设置。

        传两个布尔时分别控制左右 TCP 的柔顺增益；只传一个布尔时按旧接口把左右
        设为相同值。被拖侧降低末端刚度顺从人手，另一侧保持高刚度盯住原位。
        """
        if right_active is None:
            right_active = left_active
        self.drag_active["left"] = bool(left_active)
        self.drag_active["right"] = bool(right_active)

    def set_base_velocity_reference(self, v_ref=None) -> None:
        """设置底盘期望速度 ``[vx, vy, omega]``；传 ``None`` 关闭跟踪。

        该参考只用于底盘解锁层。锁定时忽略上层参考，继续执行原有的
        ``base_hold_accel_limit`` 平稳刹停任务。
        """
        if v_ref is None:
            self.base_velocity_ref_enabled = False
            self.base_velocity_ref[:] = 0.0
            return
        ref = np.asarray(v_ref, dtype=float).reshape(-1)
        if ref.shape != (self.robot.base_nv,):
            raise ValueError(
                f"v_ref must have shape ({self.robot.base_nv},), got {ref.shape}"
            )
        self.base_velocity_ref = np.clip(
            ref, -self.base_velocity_limit, self.base_velocity_limit
        ).copy()
        self.base_velocity_ref_enabled = True

    def set_base_approach_mode(self, enabled: bool) -> None:
        """开启/关闭“只动底盘、上半身保持不动”的显式接近模式。

        第一次进入时在 ``solve(q, v)`` 内记录当前完整关节构型，并用高刚度
        关节姿态任务保持所有上半身自由度；接近结束后恢复原有三层可达性
        逻辑。
        """
        enabled = bool(enabled)
        if enabled == self.base_approach_mode:
            return
        self.base_approach_mode = enabled
        self._approach_q_hold = None

    def set_joint_reference(self, q_des, qd_des=None) -> None:
        """设置关节空间跟踪目标（由上层 IK 提供），并启用跟踪任务。"""
        self.q_ref_track = np.asarray(q_des, dtype=float).copy()
        self.qd_ref_track = (
            np.zeros(self.nv)
            if qd_des is None
            else np.asarray(qd_des, dtype=float).copy()
        )
        self.track_enabled = True

    def set_gripper_targets(self, left_opening=0.0, right_opening=None) -> None:
        """设置夹爪开合目标，0.0 = 全开、1.0 = 全闭。

        归一化开合量映射到夹爪关节的平移行程 ``gripper_range``；同侧两个手指
        写入同一个目标值，保证对称开合。
        """
        if right_opening is None:
            right_opening = left_opening
        lo = float(np.clip(left_opening, 0.0, 1.0))
        ro = float(np.clip(right_opening, 0.0, 1.0))
        q_min, q_max = self.robot.gripper_range
        for joint_i in self.robot.gripper_joints["left"]:
            self.posture_ref[joint_i] = q_min + lo * (q_max - q_min)
        for joint_i in self.robot.gripper_joints["right"]:
            self.posture_ref[joint_i] = q_min + ro * (q_max - q_min)
    def _frame_jacobian_and_bias(self, frame_id):
        model, data = self.robot.model, self.robot.data
        J = pin.getFrameJacobian(model, data, frame_id, pin.LOCAL_WORLD_ALIGNED)
        # forwardKinematics ran with zero generalized acceleration, so the
        # classical frame acceleration is exactly the Jdot * v bias term.
        bias = pin.getFrameClassicalAcceleration(
            model, data, frame_id, pin.LOCAL_WORLD_ALIGNED
        ).vector.copy()
        return J, bias

    def _contact_jacobian(self, q):
        """轮地接触点的接触雅可比（3*nc x nv）。

        底盘只有 x/y/yaw 三个自由度，接触点固定在底盘上，因此每个接触点的
        世界速度只有 x/y 分量，且只依赖底盘速度 [vx, vy, omega]。第 i 个接触
        点的雅可比为 ``[vx, vy, omega] -> [vx - ry*omega, vy + rx*omega, 0]``，
        其中 (rx, ry) 是接触点相对底盘原点的世界系水平偏移。上半身关节列全为
        0（轮子焊接在底盘上，不受上半身影响）。
        """
        psi = float(q[2])  # base_yaw
        c, s = np.cos(psi), np.sin(psi)
        J = np.zeros((3 * self.nc, self.nv))
        for i in range(self.nc):
            px, py = self.contact_points[i]
            rx = c * px - s * py
            ry = s * px + c * py
            row = 3 * i
            J[row, 0] = 1.0
            J[row, 2] = -ry
            J[row + 1, 1] = 1.0
            J[row + 1, 2] = rx
            # z 行保持 0：平面平台没有垂直方向接触速度。
        return J

    def _build_qp(self, q, v, with_velocity=True, velocity_limit=None,
                  with_com=True, with_friction=True):
        robot = self.robot
        model, data = robot.model, robot.data
        nv, nvar = self.nv, self.nvar
        robot.update(q, v)

        # computeAllTerms populates the mass matrix, non-linear effects and the
        # COM velocity derivatives in one pass over the model.
        pin.computeAllTerms(model, data, q, v)
        M = data.M.copy()
        M = np.triu(M) + np.triu(M, 1).T
        h = data.nle.copy()
        # Damping contributes -damping*v to the passive joint force, so the
        # torque needed for zero generalized acceleration is h + damping*v.
        h_bias = h + robot.damping * v

        # 底盘坐标系里的整车质心位置、雅可比与 (dJ/dt)*v 加速度偏置。底盘三
        # 个自由度对应的列恒为 0：底盘整体平移/旋转不会改变质心在底盘坐标系
        # 里的投影，所以倾覆约束只取决于上半身 26 个关节。
        com_pos, J_com, v_com, a_com_bias = robot.base_frame_com(q, v)

        P = np.zeros((nvar, nvar))
        g = np.zeros(nvar)
        approach_hold_active = (
            self.base_approach_mode and self._approach_q_hold is not None
        )
        # base_relock_pending 表示底盘的目标已在几何/质心意义下重新可达，但
        # 速度还没降到重锁阈值。此时和锁底盘一样把底盘从 Cartesian/参考任务
        # 中排除，只执行带加速度上限的制动，避免“末端任务拉底盘”与“零速
        # 参考”同时作用导致速度反向累积和 QP 发散。
        base_hold_active = (
            not approach_hold_active
            and (self.base_locked or self.base_relock_pending)
        )

        # Cartesian tasks: 6D pose tracking for each TCP frame。拖拽柔顺按左右
        # 臂分开：被拖侧用低阻抗增益，另一侧保持高刚度盯住原位。
        ee_errors = []
        arm_task_jacobians = {}
        for side in ("left", "right"):
            if self.drag_active[side]:
                kp_pos, kd_pos = self.kp_pos_drag, self.kd_pos_drag
                kp_rot, kd_rot = self.kp_rot_drag, self.kd_rot_drag
                w_task = self.w_task_drag
            else:
                kp_pos, kd_pos = self.kp_pos, self.kd_pos
                kp_rot, kd_rot = self.kp_rot, self.kd_rot
                w_task = self.w_task
            frame_name = f"{side}_ee"
            fid = robot.frame_ids[frame_name]
            J, bias = self._frame_jacobian_and_bias(fid)
            if approach_hold_active:
                # 接近阶段完全屏蔽 TCP 任务，避免世界系末端目标在底盘移动
                # 过程中拉动腰和手臂。
                w_task = 0.0
            # 锁定腰身时把躯干列清零：手臂末端任务只用手臂关节，腰身不再
            # 参与够取，改由下面的强姿态保持把它钉在当前位姿。
            J_arm = J.copy()
            if approach_hold_active:
                J_arm[:, :] = 0.0
            if self.waist_locked:
                J_arm[:, self._torso_rows] = 0.0
            if base_hold_active:
                # 底盘锁定或等待重新锁定时把底盘列清零：末端任务只能用腰和
                # 手臂够取，底盘由下面的制动任务平滑拉回 0 速度。
                J_arm[:, :robot.base_nv] = 0.0
            current = data.oMf[fid]
            p_err = self.targets[frame_name] - current.translation
            R_des = self.target_R[frame_name]
            r_err = pin.log3(R_des @ current.rotation.T)
            vel = J_arm @ v
            a_cmd = np.zeros(6)
            a_cmd[:3] = kp_pos * p_err - kd_pos * vel[:3]
            a_cmd[3:] = kp_rot * r_err - kd_rot * vel[3:]
            Jtask = np.zeros((6, nvar))
            Jtask[:, :nv] = J_arm
            rhs = a_cmd - bias
            P += 2.0 * w_task * (Jtask.T @ Jtask)
            g += -2.0 * w_task * (Jtask.T @ rhs)
            ee_errors.append(np.linalg.norm(p_err))
            arm_task_jacobians[side] = J_arm

        # 每侧手臂的 TCP 6D 任务占 6 个自由度，剩余 1 个可解析的自由度用于
        # 关节安全区回避。N = I - J^+ J 把抬离限位的期望加速度投影到 TCP
        # 任务的零空间，所以不会牺牲末端位置和姿态精度。
        for side, arm_rows in self._arm_rows_by_side.items():
            if arm_rows.size == 0 or approach_hold_active:
                continue
            J_task = arm_task_jacobians[side][:, arm_rows]
            N_full = np.eye(arm_rows.size) - np.linalg.pinv(
                J_task, rcond=1e-4
            ) @ J_task
            # 仅对称半正定部分进入 P；同时约束 N ddq ≈ N a_des。
            N = 0.5 * (N_full + N_full.T)
            q_safe = np.clip(
                q[arm_rows],
                robot.q_min[arm_rows] + self.arm_limit_margin,
                robot.q_max[arm_rows] - self.arm_limit_margin,
            )
            a_arm = (
                self.kp_arm_limit * (q_safe - q[arm_rows])
                - self.kd_arm_limit * v[arm_rows]
            )
            a_null = N @ a_arm
            idx = np.ix_(arm_rows, arm_rows)
            P[idx] += 2.0 * self.w_arm_limit * (N.T @ N)
            g[arm_rows] += -2.0 * self.w_arm_limit * (N.T @ a_null)

        # Head posture task: keep the head near neutral with the original soft
        # gains.  Grippers are handled separately below.
        if self._head_rows.size and not approach_hold_active:
            A_head = np.zeros((self._head_rows.size, nvar))
            b_head = np.zeros(self._head_rows.size)
            for row_i, joint_i in enumerate(self._head_rows):
                A_head[row_i, joint_i] = 1.0
                b_head[row_i] = (
                    -self.kd_posture * v[joint_i]
                    - self.kp_posture * (q[joint_i] - self.posture_ref[joint_i])
                )
            P += 2.0 * self.w_posture * (A_head.T @ A_head)
            g += -2.0 * self.w_posture * (A_head.T @ b_head)

        # Gripper posture/closure task.  Separate gains and weight let the
        # fingers close with enough force while leaving TCP orientation
        # dominant in the QP; the effort limit below caps the actual squeeze.
        if self._gripper_rows.size and not approach_hold_active:
            A_grip = np.zeros((self._gripper_rows.size, nvar))
            b_grip = np.zeros(self._gripper_rows.size)
            for row_i, joint_i in enumerate(self._gripper_rows):
                A_grip[row_i, joint_i] = 1.0
                b_grip[row_i] = (
                    -self.kd_gripper * v[joint_i]
                    - self.kp_gripper
                    * (q[joint_i] - self.posture_ref[joint_i])
                )
            P += 2.0 * self.w_gripper * (A_grip.T @ A_grip)
            g += -2.0 * self.w_gripper * (A_grip.T @ b_grip)

        # 腰身姿态保持：解锁时很弱，让腰身参与够取；锁定时强保持，把腰身
        # 钉在锁定时刻记录的 waist_q_hold 上，不再被末端任务拉动。
        if self._torso_rows.size and not approach_hold_active:
            if self.waist_locked:
                kp_t = self.kp_waist_lock
                kd_t = self.kd_waist_lock
                w_t = self.w_waist_lock
                ref_t = self.waist_q_hold
            else:
                kp_t = self.kp_torso
                kd_t = self.kd_torso
                w_t = self.w_torso
                ref_t = robot.q_ref[self._torso_rows]
            A_torso = np.zeros((self._torso_rows.size, nvar))
            b_torso = np.zeros(self._torso_rows.size)
            for row_i, joint_i in enumerate(self._torso_rows):
                A_torso[row_i, joint_i] = 1.0
                b_torso[row_i] = (
                    -kd_t * v[joint_i]
                    - kp_t * (q[joint_i] - ref_t[row_i])
                )
            P += 2.0 * w_t * (A_torso.T @ A_torso)
            g += -2.0 * w_t * (A_torso.T @ b_torso)

        if (
            self.waist_relock_pending
            and not approach_hold_active
            and not self.waist_locked
            and self._torso_rows.size
        ):
            ddq_torso_des = np.clip(
                -v[self._torso_rows] / self.dt,
                -self.waist_brake_accel_limit,
                self.waist_brake_accel_limit,
            )
            A_torso_brake = np.zeros((self._torso_rows.size, nvar))
            A_torso_brake[
                np.arange(self._torso_rows.size), self._torso_rows
            ] = 1.0
            P += 2.0 * self.w_waist_brake * (
                A_torso_brake.T @ A_torso_brake
            )
            g += -2.0 * self.w_waist_brake * (
                A_torso_brake.T @ ddq_torso_des
            )

        # 显式底盘接近模式：腰、头、双臂和夹爪全部保持到进入模式时的
        # 关节构型，确保底盘加减速过程中上半身不会随动、下垂或继续追旧目标。
        if approach_hold_active:
            upper_rows = np.arange(robot.base_nv, nv, dtype=int)
            A_hold = np.zeros((upper_rows.size, nvar))
            b_hold = np.zeros(upper_rows.size)
            for row_i, joint_i in enumerate(upper_rows):
                A_hold[row_i, joint_i] = 1.0
                b_hold[row_i] = (
                    -self.kd_base_approach * v[joint_i]
                    - self.kp_base_approach
                    * (q[joint_i] - self._approach_q_hold[joint_i])
                )
            P += 2.0 * self.w_base_approach * (A_hold.T @ A_hold)
            g += -2.0 * self.w_base_approach * (A_hold.T @ b_hold)

        # 关节空间跟踪任务：让手臂与躯干跟随上层 IK 的参考位置和速度。
        # 该任务给冗余自由度提供 IK 的可达解（含关节限位与质心约束），而末端
        # Cartesian 任务仍保证 TCP 位置/姿态的精确跟踪。锁腰时只跟踪手臂，
        # 躯干由上面的强姿态保持接管；锁底盘时同样不跟踪底盘参考，底盘由
        # 下面的“停住”软代价单独拉回 0 速度。
        track_rows = self._track_rows
        if self.waist_locked:
            track_rows = track_rows[~np.isin(track_rows, self._torso_rows)]
        if base_hold_active:
            track_rows = track_rows[
                ~np.isin(track_rows, np.arange(robot.base_nv))
            ]
        # 只有底盘真正参与（第 3 层 whole-body 模式）时才启用关节空间跟踪。
        # 第 1/2 层（手臂或腰+手臂可达，底盘锁定）时末端 Cartesian 任务已完全
        # 决定 TCP 姿态，MPC 给出的关节参考只是冗余噪声，注入后会和跟踪任务
        # 打架，正是初始位置双臂晃动的原因。
        if (
            self.track_enabled
            and not self.base_locked
            and not approach_hold_active
            and track_rows.size
        ):
            A_track = np.zeros((track_rows.size, nvar))
            b_track = np.zeros(track_rows.size)
            for row_i, joint_i in enumerate(track_rows):
                A_track[row_i, joint_i] = 1.0
                b_track[row_i] = (
                    self.kp_track * (self.q_ref_track[joint_i] - q[joint_i])
                    - self.kd_track * (v[joint_i] - self.qd_ref_track[joint_i])
                )
            P += 2.0 * self.w_track * (A_track.T @ A_track)
            g += -2.0 * self.w_track * (A_track.T @ b_track)

        # 底盘锁定软任务：把底盘速度拉回 0。目标减速度 = -v/dt，但把每步
        # 减速度限制在 base_hold_accel_limit 内，避免从较高速度急刹带来的
        # 抖动；摩擦锥仍是硬约束，最终加速度不会超过轮地摩擦上限。
        w_base_ref = (
            self.w_base_approach_velocity_ref
            if approach_hold_active
            else self.w_base_velocity_ref
        )
        if base_hold_active and robot.base_nv:
            ddq_des = np.clip(
                -v[:robot.base_nv] / self.dt,
                -self.base_hold_accel_limit,
                self.base_hold_accel_limit,
            )
            A_base = np.zeros((robot.base_nv, nvar))
            A_base[np.arange(robot.base_nv), np.arange(robot.base_nv)] = 1.0
            b_base = ddq_des
            P += 2.0 * self.w_base_hold * (A_base.T @ A_base)
            g += -2.0 * self.w_base_hold * (A_base.T @ b_base)
        elif self.base_velocity_ref_enabled and not approach_hold_active and robot.base_nv:
            # 底盘解锁时跟踪上层限速后的速度参考。目标加速度做限幅，使底盘
            # 从静止起步或从移动切到保持时都是连续加速/减速。显式接近模式
            # 由上层状态机直接驱动底盘速度接口，WBC 不再重复求解底盘速度。
            v_base_ref = self.base_velocity_ref
            ddq_des = np.clip(
                (v_base_ref - v[:robot.base_nv]) / self.dt,
                -self.base_ref_accel_limit,
                self.base_ref_accel_limit,
            )
            A_base = np.zeros((robot.base_nv, nvar))
            A_base[np.arange(robot.base_nv), np.arange(robot.base_nv)] = 1.0
            P += 2.0 * w_base_ref * (A_base.T @ A_base)
            g += -2.0 * w_base_ref * (A_base.T @ ddq_des)

        # Regularization.  The torque term penalizes deviation from the bias
        # ``h + damping*v`` (gravity + Coriolis + viscous damping), so holding
        # the posture is the zero-cost solution rather than sagging.
        P[np.ix_(range(nv), range(nv))] += 2.0 * self.w_ddq * np.eye(nv)
        P[np.ix_(range(robot.base_nv), range(robot.base_nv))] += (
            2.0 * (self.w_base_acc - self.w_ddq)
            * np.eye(robot.base_nv)
        )
        P[np.ix_(range(nv, 2 * nv), range(nv, 2 * nv))] += (
            2.0 * self.w_tau * np.eye(nv)
        )
        g[nv:2 * nv] += -2.0 * self.w_tau * h_bias
        # 接触力正则化块（f 变量）。
        P[np.ix_(range(self._f_start, nvar), range(self._f_start, nvar))] += (
            2.0 * self.w_f * np.eye(3 * self.nc)
        )

        # 接触雅可比：接触力 f 通过 Jc^T 作用到底盘三个自由度上。
        Jc = self._contact_jacobian(q)

        # Dynamics equality: M ddq + h + damping*v = tau + Jc^T f。
        # 底盘三行 tau 已被 effort 限为 0，所以底盘加速度完全由轮地接触力
        # 决定；上半身 26 行仍是关节力矩驱动。
        A_dyn = np.zeros((nv, nvar))
        A_dyn[:, :nv] = M
        A_dyn[:, nv:2 * nv] = -np.eye(nv)
        A_dyn[:, self._f_start:] = -Jc.T
        b_dyn = -h_bias

        # Torque bounds: -effort <= tau <= effort.  Gripper joints use a
        # separate lower effort cap so closing against a tabletop object cannot
        # generate an excessive reaction torque at the wrist.
        effort_limit = robot.effort.copy()
        if (
            self.gripper_effort_limit is not None
            and self._gripper_rows.size
        ):
            effort_limit[self._gripper_rows] = np.minimum(
                effort_limit[self._gripper_rows],
                max(0.0, float(self.gripper_effort_limit)),
            )
        A_ineq = np.zeros((nv, nvar))
        A_ineq[:, nv:2 * nv] = np.eye(nv)
        l_ineq = -effort_limit
        u_ineq = effort_limit

        # 动力学与力矩约束先拼起来，速度限位作为可选项追加。
        A = np.vstack([A_dyn, A_ineq])
        lower = np.concatenate([b_dyn, l_ineq])
        upper = np.concatenate([b_dyn, u_ineq])

        if with_velocity:
            # 关节速度硬约束：v + ddq*dt 必须落在 [-velocity_limit, velocity_limit]。
            # 这是执行层真正的速度上限；上层 IK 的 2.0 rad/s 参考不会再被忽略。
            limit = self.velocity_limit if velocity_limit is None else velocity_limit
            v_min = np.full(nv, -limit)
            v_max = np.full(nv, limit)
            v_min[:robot.base_nv] = -self.base_velocity_limit
            v_max[:robot.base_nv] = self.base_velocity_limit
            A_vel = np.zeros((nv, nvar))
            A_vel[:, :nv] = self.dt * np.eye(nv)
            l_vel = v_min - v
            u_vel = v_max - v
            A = np.vstack([A, A_vel])
            lower = np.concatenate([lower, l_vel])
            upper = np.concatenate([upper, u_vel])

        # 质心投影稳定约束：预测 c + v*h + 0.5*h^2*(J ddq + Jdot v) 的 x/y
        # 分量必须落在支撑矩形内。它是可选硬约束；最底层回退会去掉它。
        B_com = np.zeros((2, nv))
        pred_xy = com_pos[:2].copy()
        if with_com:
            h_com = self.com_horizon
            B_com = 0.5 * h_com * h_com * J_com[:2, :]
            pred_xy = (
                com_pos[:2]
                + v_com[:2] * h_com
                + 0.5 * h_com * h_com * a_com_bias[:2]
            )
            A_com = np.zeros((4, nvar))
            A_com[0, :nv] = B_com[0]
            A_com[1, :nv] = B_com[1]
            A_com[2, :nv] = -B_com[0]
            A_com[3, :nv] = -B_com[1]
            l_com = np.full(4, -np.inf)
            u_com = np.array([
                self.com_bound_x[1] - pred_xy[0],
                self.com_bound_y[1] - pred_xy[1],
                pred_xy[0] - self.com_bound_x[0],
                pred_xy[1] - self.com_bound_y[0],
            ])

            A = np.vstack([A, A_com])
            lower = np.concatenate([lower, l_com])
            upper = np.concatenate([upper, u_com])

        # 摩擦锥约束块（可选，最底层回退会去掉它）。对每个接触点施加：
        #   1) 单边约束 fz >= 0（地面只能推不能拉）；
        #   2) 法向力之和 = 整车总重（把法向力大小钉在物理值上）；
        #   3) 线性化库仑锥：接触切向力 (fx, fy) 必须落在 mu*fz 张成的多面
        #      锥内。真实锥是二阶锥，这里用 facets 个内接半平面近似。
        if with_friction:
            f_start = self._f_start
            gravity_z = -float(robot.model.gravity.linear[2])

            A_uni = np.zeros((self.nc, nvar))
            for i in range(self.nc):
                A_uni[i, f_start + 3 * i + 2] = -1.0
            l_uni = np.full(self.nc, -np.inf)
            u_uni = np.zeros(self.nc)

            A_bal = np.zeros((1, nvar))
            for i in range(self.nc):
                A_bal[0, f_start + 3 * i + 2] = 1.0
            normal_sum = self.robot.total_mass * gravity_z
            l_bal = np.array([normal_sum])
            u_bal = np.array([normal_sum])

            angles = (2.0 * np.pi * np.arange(self.friction_facets)
                      / self.friction_facets)
            dirs = np.stack([np.cos(angles), np.sin(angles)], axis=1)
            A_cone = np.zeros((self.nc * self.friction_facets, nvar))
            for i in range(self.nc):
                col = f_start + 3 * i
                for k in range(self.friction_facets):
                    row = i * self.friction_facets + k
                    A_cone[row, col] = dirs[k, 0]
                    A_cone[row, col + 1] = dirs[k, 1]
                    A_cone[row, col + 2] = -self.mu
            l_cone = np.full(self.nc * self.friction_facets, -np.inf)
            u_cone = np.zeros(self.nc * self.friction_facets)

            A = np.vstack([A, A_uni, A_bal, A_cone])
            lower = np.concatenate([lower, l_uni, l_bal, l_cone])
            upper = np.concatenate([upper, u_uni, u_bal, u_cone])

        return P, g, A, lower, upper, float(max(ee_errors)), com_pos[:2], B_com, pred_xy

    def _solve_qp(self, kind, P, g, A, lower, upper):
        """用指定层级的求解器解一次 QP，返回 ``(x, status_val)``。

        ``kind`` 对应四种约束组合（约束依次放宽）：
          * ``full``    满约束：速度 2.0 + 质心 + 力矩 + 摩擦锥；
          * ``relaxed`` 放宽速度：速度 5.0 + 质心 + 力矩 + 摩擦锥；
          * ``novel``   去掉速度限位：质心 + 力矩 + 摩擦锥；
          * ``minimal`` 只保留动力学与力矩限位（必然可行）。

        所有层级都不用热启动：窄可行域下热启动点容易落在可行域外，被 OSQP
        误判为不可行；从头求解虽然略慢，但判定结果更可靠。回退层级只在主
        层失败后才会被调用，因此给它们更长的求解时限。
        """
        configs = {
            "full": ("_solver", self._A_full_template, 0.004),
            "relaxed": ("_solver_relaxed", self._A_relaxed_template, 0.02),
            "novel": ("_solver_novel", self._A_novel_template, 0.02),
            "minimal": ("_solver_min", self._A_min_template, 0.02),
        }
        solver_attr, a_template, time_limit = configs[kind]

        P_sym = 0.5 * (P + P.T)
        P_sparse = self._pack_csc(P_sym, self._P_template)
        A_sparse = self._pack_csc(A, a_template)

        solver = getattr(self, solver_attr)
        if solver is None:
            solver = osqp.OSQP()
            solver.setup(
                P=P_sparse,
                q=g,
                A=A_sparse,
                l=lower,
                u=upper,
                verbose=False,
                warm_starting=False,
                polishing=False,
                eps_abs=2e-4,
                eps_rel=2e-4,
                max_iter=4000,
                time_limit=time_limit,
            )
            setattr(self, solver_attr, solver)
        else:
            solver.update(Px=P_sparse.data, Ax=A_sparse.data, q=g, l=lower, u=upper)

        result = solver.solve()
        return result.x, result.info.status_val

    def solve(self, q, v):
        q = np.asarray(q, dtype=float)
        v = np.asarray(v, dtype=float)
        t0 = time.perf_counter()

        # 先更新正运动学，再用三层可达性评估层决定腰身和底盘是否参与：
        #   1) 手臂单独可达           -> 锁腰、锁底盘；
        #   2) 手臂不可达、腰+手臂可达 -> 解锁腰、锁底盘；
        #   3) 腰+手臂都不可达         -> 解锁腰、解锁底盘。
        #   若 pin_robot.allow_base_motion=False，第 3 层仍锁底盘。
        # 各层进出阈值错开形成滞回，避免目标在边界附近来回抖动导致腰身/底盘
        # 反复切换。锁定腰身时记录锁定瞬间的腰身位置作为强保持目标。
        self.robot.update(q, v)
        if self.base_approach_mode:
            # 显式接近阶段：底盘解锁、全部上半身锁定。首次进入时记录当前
            # 构型，后续即使底盘运动也不重采样。
            if self._approach_q_hold is None:
                self._approach_q_hold = q.copy()
                self.waist_q_hold = q[self._torso_rows].copy()
            self.waist_locked = True
            self.base_locked = False
            self.base_relock_pending = False
            self.waist_relock_pending = False
        else:
            reach = self.robot.evaluate_reachability(
                q,
                self.targets["left_ee"],
                self.targets["right_ee"],
                waist_locked_prev=self.waist_locked,
                base_locked_prev=self.base_locked,
                com_bound_x=self.com_bound_x,
                com_bound_y=self.com_bound_y,
                v=v,
            )
            waist_locked = reach["waist_locked"]
            base_locked = reach["base_locked"]
            self.base_relock_pending = reach["base_relock_pending"]
            self.waist_relock_pending = reach["waist_relock_pending"]
            if waist_locked and not self.waist_locked:
                # 通过速度门控后再锁定，记录的是当前已经停稳的腰身位置。
                self.waist_q_hold = q[self._torso_rows].copy()
            self.waist_locked = waist_locked
            self.base_locked = base_locked

        # 分层求解：优先满足全部硬约束（速度 + 质心 + 力矩），约束不可行时
        # 逐级放宽，最后一级只保留“动力学 + 力矩限位”，它是必然可行的。
        # 这样任何情况下都能给出一个物理上有界、带重力补偿的力矩，而不是
        # 清零力矩让关节在重力作用下自由掉落。注意：质心约束只有在含它的
        # 层级里才是硬约束；真正不可行时（力矩不足以把质心拉回支撑域内），
        # 最底层会暂时放开质心约束，但关节加速度仍受力矩限位约束。
        tiers = [
            ("full", dict(with_velocity=True, with_friction=True)),
            (
                "relaxed",
                dict(
                    with_velocity=True,
                    velocity_limit=self.relaxed_velocity_limit,
                    with_friction=True,
                ),
            ),
            ("novel", dict(with_velocity=False, with_friction=True)),
            (
                "minimal",
                dict(with_velocity=False, with_com=False, with_friction=False),
            ),
        ]
        last_status = None
        for kind, kwargs in tiers:
            P, g, A, lower, upper, ee_error, com_xy, B_com, pred_xy = self._build_qp(
                q, v, **kwargs
            )
            x, status = self._solve_qp(kind, P, g, A, lower, upper)
            if status in (1, 2) and x is not None:
                break
            last_status = status
        else:
            # 最底层（动力学 + 力矩限位）理论上必然可行，走到这里说明求解器
            # 本身出了问题，抛异常交由 main.py 做安全降级。
            raise RuntimeError(f"OSQP failed: status_val={last_status}")

        self.last_solution = x.copy()
        ddq = x[:self.nv]
        tau = x[self.nv:2 * self.nv]
        f = x[self._f_start:].reshape(self.nc, 3)
        # 只有含质心约束的层级才有有意义的预测质心投影。
        if kind in ("full", "relaxed", "novel"):
            pred_com_xy = pred_xy + B_com @ ddq
        else:
            pred_com_xy = None
        # 摩擦利用率：沿每个摩擦锥半平面方向 (n_k . f_tan) / (mu * f_z)，取
        # 所有接触点、所有 facet 里的最大值。<=1 表示在锥内，越接近 1 越接近
        # 打滑边界。
        f_norm = np.maximum(f[:, 2], 1e-6)
        if kind != "minimal":
            angles = (2.0 * np.pi * np.arange(self.friction_facets)
                      / self.friction_facets)
            dirs = np.stack([np.cos(angles), np.sin(angles)], axis=1)
            facet_vals = f[:, :2] @ dirs.T  # (nc, facets)
            friction_usage = float(
                np.max(facet_vals / (self.mu * f_norm[:, None]))
            )
        else:
            friction_usage = None
        return tau, ddq, {
            "ee_error": ee_error,
            "solve_time_ms": (time.perf_counter() - t0) * 1000.0,
            "status": status,
            "com_xy": com_xy,
            "pred_com_xy": pred_com_xy,
            "relaxed": kind != "full",
            "tier": kind,
            "waist_locked": self.waist_locked,
            "base_locked": self.base_locked,
            "base_relock_pending": self.base_relock_pending,
            "waist_relock_pending": self.waist_relock_pending,
            "base_approach": self.base_approach_mode,
            "friction_usage": friction_usage,
            "f_total_xy": float(np.linalg.norm(f[:, :2].sum(axis=0))),
            "f_normal_sum": float(f[:, 2].sum()),
            "f": f.copy(),
        }
