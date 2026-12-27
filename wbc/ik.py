"""固定底盘全上半身的 QP 微分逆运动学（differential IK）。

与 :mod:`wbc.controller` 里的逆动力学 QP 不同，这里的决策变量是关节速度
``z = qd``，在速度层面求解：给定左右末端（TCP）的任务空间误差，反解出
满足关节限位、速度限位和质心稳定约束的关节速度，再积分得到关节位置。

每个控制周期求解如下 QP：:

    min   sum_k w_k * || J_k qd - v_des_k ||^2  +  w_reg * ||qd||^2
    s.t.   q_min <= q + qd * dt <= q_max      （关节位置限位，一阶近似）
           -v_lim <= qd <= v_lim              （关节速度限位）
           com_min <= com + J_com qd * h <= com_max   （质心投影稳定）

任务按权重加权进入代价（不是严格优先级）：左右 TCP 的位置/姿态跟踪权重最高，
头部与夹爪用中等权重拉回中立位，躯干（腰身）只用很弱的权重，以便腰身参与
够取运动。所有不等式都是硬约束，OSQP 解出来天然满足。

该模块与 :mod:`wbc.controller` 共用同一套 Pinocchio 模型和 OSQP 稀疏
热启动写法，便于后续把决策变量从 ``qd`` 升级为 ``ddq`` 再接回逆动力学。
"""

from __future__ import annotations

import time

import numpy as np
import osqp
import pinocchio as pin
from scipy import sparse

from wbc.controller import (
    ARM_REACH_LOCK_MARGIN,
    ARM_REACH_UNLOCK_MARGIN,
    ARM_JOINT_PREFIXES,
    GRIPPER_JOINT_PREFIXES,
    HEAD_JOINT_PREFIXES,
    TORSO_JOINT_PREFIXES,
    PinocchioRobot,
    quat_wxyz_to_rotation,
)


def _pack_csc(dense: np.ndarray, template: sparse.csc_matrix) -> sparse.csc_matrix:
    """把稠密矩阵按 ``template`` 固定的稀疏模式打包成 CSC。

    OSQP 热启动更新时要求稀疏模式不变，所以先建好恒定模式的模板，之后每步
    只替换数值，避免重新解析稀疏结构。
    """
    out = template.copy()
    for col in range(dense.shape[1]):
        start = template.indptr[col]
        end = template.indptr[col + 1]
        rows = template.indices[start:end]
        out.data[start:end] = dense[rows, col]
    return out


class WholeBodyIK:
    """“浮动底盘 + 上半身”复合模型的 QP 微分 IK。"""

    def __init__(
        self,
        robot: PinocchioRobot,
        velocity_limit: float = 2.0,
        com_bound_x=(-0.16, 0.19),
        com_bound_y=(-0.15, 0.15),
        com_horizon: float = 0.15,
        dt: float = 0.005,
    ):
        self.robot = robot
        self.nv = robot.nv
        self.nvar = self.nv
        self.dt = float(dt)

        # 关节速度硬上限（rad/s，夹爪 prismatic 同样复用该值）。
        self.velocity_limit = float(velocity_limit)
        # 底盘速度上限（x/y m/s，yaw rad/s），不回退。
        self.base_velocity_limit = robot.base_velocity_limit.copy()

        # 末端任务增益：位置误差和姿态误差分别换算成期望线速度/角速度。
        self.kp_pos = 20.0
        self.kp_rot = 12.0
        self.w_task = 1.0
        # 拖拽柔顺模式：降低末端速度增益，让参考层也顺从人手。左右臂分开，
        # 拖拽一侧柔顺、另一侧保持高刚度盯住原位。
        self.drag_active = {"left": False, "right": False}
        self.kp_pos_drag = 6.0
        self.kp_rot_drag = 4.0
        self.w_task_drag = 0.35

        # MPC 参考跟踪任务（速度级）：把 IK 输出拉向全身 MPC 给出的 q_ref。
        # 只在底盘解锁进入 whole-body 模式时才生效；底盘锁定时 MPC 的关节参考
        # 只是冗余噪声，不必引入速度级参考放大 25 Hz 阶跃。
        self.mpc_enabled = False
        self.q_ref_mpc = robot.q_ref.copy()
        self.qd_ref_mpc = np.zeros(self.nv)
        self.w_mpc = 0.2
        self.kp_mpc = 3.0

        # 头部与夹爪使用独立的姿态任务：头部保持原来的软增益；夹爪在闭合时
        # 单独提高速度增益，避免影响头部或通过冗余任务干扰 TCP 姿态。
        self.kp_posture = 8.0
        self.w_posture = 0.2
        self.kp_gripper = 20.0
        self.w_gripper = 0.2

        # 躯干（腰身）只用很弱的姿态保持，让腰身参与够取。
        self.kp_torso = 2.0
        self.w_torso = 0.05

        # 与 WBC 相同的手臂限位回避任务：通过 TCP 任务零空间把靠近关节限位
        # 的冗余自由度推回安全区，避免微分 IK 给出顶在限位上的关节参考。
        self.arm_limit_margin = 0.25
        self.kp_arm_limit = 12.0
        self.w_arm_limit = 0.20

        # 对 qd 的小幅正则化，等价于数值阻尼，避免奇异位形附近速度发散。
        self.w_reg = 1e-3
        # 底盘速度的软代价：只有手臂确实够不到目标时，TCP 任务才值得付这个
        # 代价去挪底盘；否则底盘保持不动。
        self.w_base_vel = 0.5
        # 底盘锁定时把底盘参考速度额外压向 0 的软代价。IK 的决策变量是 qd，
        # 因此直接在底盘速度项上追加权重即可，无需 g 项（目标速度为 0）。
        self.w_base_hold = 2.0
        # 上层给出的底盘速度参考（x/y/yaw）。仅在底盘解锁时启用；默认关闭，
        # 保持原有自动可达外环行为不变。
        self.base_velocity_ref = np.zeros(robot.base_nv)
        self.base_velocity_ref_enabled = False
        self.w_base_velocity_ref = 2.0

        # 质心投影稳定约束，边界含义与 wbc/controller.py 保持一致。
        self.com_bound_x = np.asarray(com_bound_x, dtype=float)
        self.com_bound_y = np.asarray(com_bound_y, dtype=float)
        self.com_horizon = float(com_horizon)

        # 任务目标：左右 TCP 的位置和姿态（姿态存旋转矩阵）。
        self.targets = {}
        self.target_R = {}

        # 关节分组：手臂与躯干自由，头部与夹爪由独立姿态任务保持。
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
            [name.startswith(GRIPPER_JOINT_PREFIXES)
             for name in robot.joint_names]
        )
        self.hold_mask = self.head_mask | self.gripper_mask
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
        self._track_rows = np.flatnonzero(
            self.arm_mask | self.torso_mask | (np.arange(self.nv) < robot.base_nv)
        )
        # 头部与夹爪的姿态参考，初始等于中立位；夹爪开合只改夹爪部分。
        self.posture_ref = robot.q_ref.copy()

        # 腰身锁定状态：目标在双臂单独可达范围内时锁定腰身（强保持），超出后
        # 再解锁让腰身参与够取。waist_q_hold 记录锁定时腰身的关节位置。
        self.waist_locked = False
        self.waist_q_hold = robot.q_ref[self._torso_rows].copy()
        self.kp_waist_lock = 20.0
        self.w_waist_lock = 5.0
        self.lock_margin = ARM_REACH_LOCK_MARGIN
        self.unlock_margin = ARM_REACH_UNLOCK_MARGIN
        # 可达性评估层状态：与 WBC 保持同一套三层逻辑。
        #   base_locked=True 表示底盘不参与（第 1/2 层），只有第 3 层才解锁。
        self.base_locked = False
        self.base_relock_pending = False
        self.waist_relock_pending = False
        # 显式底盘接近模式：只移动底盘，腰、头、双臂和夹爪保持在进入模式
        # 时的关节构型。该模式优先于自动可达性判断，供上层 base_approach
        # 状态机在“先底盘、后腰和手臂”的阶段显式开关。
        self.base_approach_mode = False
        self._approach_q_hold = None
        self.kp_base_approach = 20.0
        self.w_base_approach = 5.0
        self.w_base_approach_velocity_ref = 20.0

        # OSQP 稀疏模式固定：约束为 nv 个速度/位置限位 + 4 个质心边界。
        self._ncon = self.nv + 4
        self._P_template = sparse.csc_matrix(
            np.triu(np.ones((self.nvar, self.nvar)))
        )
        self._A_template = sparse.csc_matrix(
            np.ones((self._ncon, self.nvar))
        )
        self._solver = None
        self.last_solution = np.zeros(self.nvar)

    def set_cartesian_targets(
        self, left_pos, left_quat_wxyz, right_pos, right_quat_wxyz
    ) -> None:
        """设置左右 TCP 的笛卡尔目标位姿（位置 + 姿态）。"""
        self.targets["left_ee"] = np.asarray(left_pos, dtype=float).copy()
        self.targets["right_ee"] = np.asarray(right_pos, dtype=float).copy()
        self.target_R["left_ee"] = quat_wxyz_to_rotation(left_quat_wxyz)
        self.target_R["right_ee"] = quat_wxyz_to_rotation(right_quat_wxyz)

    def update_targets_from_mocap(
        self, left_pos, left_quat_wxyz, right_pos, right_quat_wxyz
    ) -> None:
        """mocap 目标入口，与 ``set_cartesian_targets`` 等价。"""
        self.set_cartesian_targets(left_pos, left_quat_wxyz,
                                   right_pos, right_quat_wxyz)

    def set_gripper_targets(self, left_opening=0.0, right_opening=None) -> None:
        """设置夹爪开合目标，0.0 = 全开、1.0 = 全闭。"""
        if right_opening is None:
            right_opening = left_opening
        lo = float(np.clip(left_opening, 0.0, 1.0))
        ro = float(np.clip(right_opening, 0.0, 1.0))
        q_min, q_max = self.robot.gripper_range
        for joint_i in self.robot.gripper_joints["left"]:
            self.posture_ref[joint_i] = q_min + lo * (q_max - q_min)
        for joint_i in self.robot.gripper_joints["right"]:
            self.posture_ref[joint_i] = q_min + ro * (q_max - q_min)

    def set_drag_mode(self, left_active, right_active=None) -> None:
        """切换拖拽柔顺模式，支持左右臂分别设置。

        传两个布尔时分别控制左右 TCP 的柔顺增益；只传一个布尔时按旧接口把左右
        设为相同值。被拖侧降低末端速度增益，另一侧保持高刚度盯住原位。
        """
        if right_active is None:
            right_active = left_active
        self.drag_active["left"] = bool(left_active)
        self.drag_active["right"] = bool(right_active)

    def set_base_velocity_reference(self, v_ref=None) -> None:
        """设置底盘期望速度 ``[vx, vy, omega]``；传 ``None`` 关闭跟踪。

        该参考只在底盘解锁的 whole-body 层生效。底盘锁定时仍由
        ``w_base_hold`` 把底盘平稳刹停，不会被上层参考拉动。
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

        第一次进入时在 ``solve(q, v)`` 内记录当前完整关节构型，后续所有
        上半身自由度都以该构型为目标保持；退出时清除保持参考，并恢复原有
        的自动可达性锁定逻辑。
        """
        enabled = bool(enabled)
        if enabled == self.base_approach_mode:
            return
        self.base_approach_mode = enabled
        self._approach_q_hold = None

    def set_mpc_reference(self, q_ref, qd_ref=None) -> None:
        """设置全身 MPC 的关节参考，并启用 MPC 参考跟踪任务。"""
        self.q_ref_mpc = np.asarray(q_ref, dtype=float).copy()
        self.qd_ref_mpc = (
            np.zeros(self.nv)
            if qd_ref is None
            else np.asarray(qd_ref, dtype=float).copy()
        )
        self.mpc_enabled = True

    def _build_qp(self, q):
        """由当前关节位置构造速度级 IK 的二次规划数据。"""
        robot = self.robot
        model, data = robot.model, robot.data
        nv, nvar = self.nv, self.nvar
        q = np.asarray(q, dtype=float)

        # 更新正运动学与雅可比，供帧任务和质心约束使用。
        pin.forwardKinematics(model, data, q)
        pin.computeJointJacobians(model, data, q)
        pin.updateFramePlacements(model, data)

        P = np.zeros((nvar, nvar))
        g = np.zeros(nvar)
        approach_hold_active = (
            self.base_approach_mode and self._approach_q_hold is not None
        )
        base_hold_active = (
            not approach_hold_active
            and (self.base_locked or self.base_relock_pending)
        )

        # 左右 TCP 的位置/姿态任务：希望 J_k qd ≈ v_des_k。拖拽柔顺按左右臂
        # 分开：被拖侧用低阻抗速度增益，另一侧保持高刚度盯住原位。
        ee_errors = []
        arm_task_jacobians = {}
        for side in ("left", "right"):
            if self.drag_active[side]:
                kp_pos, kp_rot = self.kp_pos_drag, self.kp_rot_drag
                w_task = self.w_task_drag
            else:
                kp_pos, kp_rot = self.kp_pos, self.kp_rot
                w_task = self.w_task
            frame_name = f"{side}_ee"
            fid = robot.frame_ids[frame_name]
            J = np.asarray(
                pin.getFrameJacobian(model, data, fid, pin.LOCAL_WORLD_ALIGNED),
                dtype=float,
            ).copy()
            if approach_hold_active:
                # 接近阶段完全屏蔽 TCP 任务，避免旧世界系末端目标在底盘
                # 移动时把腰和手臂拉住或拉离当前构型。
                J[:, :] = 0.0
                w_task = 0.0
            # 锁定腰身时把躯干列清零：末端任务只用手臂关节，腰身由下面的强
            # 姿态保持钉在当前位姿。
            if self.waist_locked:
                J[:, self._torso_rows] = 0.0
            # 底盘锁定时把底盘列清零：末端任务只用腰和手臂够取。底盘已经
            # 几何可达但仍在滑行（base_relock_pending）时也先排除底盘列，
            # 避免 Cartesian 任务继续拉底盘，与零速重锁参考互相冲突。
            if base_hold_active:
                J[:, :robot.base_nv] = 0.0
            current = data.oMf[fid]
            p_err = self.targets[frame_name] - current.translation
            # 姿态误差：把“当前旋转转到目标旋转”的旋转向量，作为期望角速度。
            r_err = pin.log3(self.target_R[frame_name] @ current.rotation.T)
            v_des = np.zeros(6)
            v_des[:3] = kp_pos * p_err
            v_des[3:] = kp_rot * r_err
            P += 2.0 * w_task * (J.T @ J)
            g += -2.0 * w_task * (J.T @ v_des)
            ee_errors.append(np.linalg.norm(p_err))
            arm_task_jacobians[side] = J

        # 手臂关节限位回避：只作用在 6D TCP 任务的零空间内，优先保持末端
        # 位姿，再用多余自由度把即将顶限位的关节推回安全区。
        for side, arm_rows in self._arm_rows_by_side.items():
            if arm_rows.size == 0 or approach_hold_active:
                continue
            J_task = arm_task_jacobians[side][:, arm_rows]
            N_full = np.eye(arm_rows.size) - np.linalg.pinv(
                J_task, rcond=1e-4
            ) @ J_task
            N = 0.5 * (N_full + N_full.T)
            q_safe = np.clip(
                q[arm_rows],
                robot.q_min[arm_rows] + self.arm_limit_margin,
                robot.q_max[arm_rows] - self.arm_limit_margin,
            )
            qd_des = self.kp_arm_limit * (q_safe - q[arm_rows])
            qd_null = N @ qd_des
            idx = np.ix_(arm_rows, arm_rows)
            P[idx] += 2.0 * self.w_arm_limit * (N.T @ N)
            g[arm_rows] += -2.0 * self.w_arm_limit * (N.T @ qd_null)

        # 头部姿态保持：qd_j ≈ kp_posture * (posture_ref - q)。
        if not approach_hold_active:
            for joint_i in self._head_rows:
                P[joint_i, joint_i] += 2.0 * self.w_posture
                g[joint_i] += (
                    -2.0 * self.w_posture * self.kp_posture
                    * (self.posture_ref[joint_i] - q[joint_i])
                )

        # 夹爪独立姿态/闭合任务：posture_ref 由 set_gripper_targets 动态更新。
        if not approach_hold_active:
            for joint_i in self._gripper_rows:
                P[joint_i, joint_i] += 2.0 * self.w_gripper
                g[joint_i] += (
                    -2.0 * self.w_gripper * self.kp_gripper
                    * (self.posture_ref[joint_i] - q[joint_i])
                )

        # 躯干姿态保持：解锁时弱保持让腰身参与够取；锁定时强保持把腰身钉在
        # 锁定时刻记录的 waist_q_hold 上。
        if not approach_hold_active:
            if self.waist_locked:
                w_t = self.w_waist_lock
                kp_t = self.kp_waist_lock
                ref_t = self.waist_q_hold
            else:
                w_t = self.w_torso
                kp_t = self.kp_torso
                ref_t = robot.q_ref[self._torso_rows]
            for row_i, joint_i in enumerate(self._torso_rows):
                P[joint_i, joint_i] += 2.0 * w_t
                g[joint_i] += -2.0 * w_t * kp_t * (ref_t[row_i] - q[joint_i])

        # 腰身已经可以锁回但仍有残余速度时，给它一个独立的速度阻尼项，
        # 让它先平稳减速；下一控制周期速度低于阈值后再强保持到当前姿态。
        if (
            self.waist_relock_pending
            and not approach_hold_active
            and self._torso_rows.size
        ):
            for joint_i in self._torso_rows:
                P[joint_i, joint_i] += 2.0 * 1.0

        # 显式底盘接近模式：所有上半身自由度（腰、头、双臂、夹爪）一起
        # 保持到进入模式时的构型，避免底盘加减速时上身随动或下垂。
        if approach_hold_active:
            for joint_i in range(robot.base_nv, nv):
                P[joint_i, joint_i] += 2.0 * self.w_base_approach
                g[joint_i] += (
                    -2.0 * self.w_base_approach * self.kp_base_approach
                    * (self._approach_q_hold[joint_i] - q[joint_i])
                )

        # MPC 参考跟踪任务（速度级）：把手臂/躯干（以及未锁定时底盘）拉向
        # 全身 MPC 给出的参考，优先级低于末端拖拽任务、高于零空间姿态保持。
        mpc_rows = self._track_rows
        if base_hold_active:
            mpc_rows = mpc_rows[
                ~np.isin(mpc_rows, np.arange(robot.base_nv))
            ]
        # 与 WBC 一致：仅当底盘解锁（whole-body 模式）时，MPC 关节参考才有意义；
        # 底盘锁定（第 1/2 层）时忽略 MPC 关节参考，避免 25 Hz 参考阶跃经 IK
        # 放大后传给 WBC，造成初始位置双臂抖动。
        if (
            self.mpc_enabled
            and not self.base_locked
            and not approach_hold_active
            and mpc_rows.size
        ):
            for joint_i in mpc_rows:
                v_des = (
                    self.kp_mpc * (self.q_ref_mpc[joint_i] - q[joint_i])
                    + self.qd_ref_mpc[joint_i]
                )
                P[joint_i, joint_i] += 2.0 * self.w_mpc
                g[joint_i] += -2.0 * self.w_mpc * v_des

        # 对 qd 的小幅正则化。
        P[np.diag_indices(nvar)] += 2.0 * self.w_reg
        # 底盘速度软代价，让底盘只在必要时移动；锁定时再追加一个更强的
        # “停住”权重，把底盘参考速度压回 0。
        base_rows = np.arange(robot.base_nv)
        P[base_rows, base_rows] += 2.0 * self.w_base_vel
        w_base_ref = (
            self.w_base_approach_velocity_ref
            if approach_hold_active
            else self.w_base_velocity_ref
        )
        if base_hold_active:
            P[base_rows, base_rows] += 2.0 * self.w_base_hold
        elif self.base_velocity_ref_enabled and not approach_hold_active and robot.base_nv:
            # 未锁底盘时跟踪上层给出的低速参考，避免 Cartesian 任务直接把
            # 底盘拉满速度。显式接近模式由状态机直接驱动底盘速度接口，
            # IK 只负责保持上半身构型。
            v_base_ref = self.base_velocity_ref
            P[base_rows, base_rows] += 2.0 * w_base_ref
            g[base_rows] += -2.0 * w_base_ref * v_base_ref

        # 关节位置限位（一阶近似）与速度限位取交集，并保证上下界可行。
        # 底盘 x/y/yaw 不给位置限位（世界系无界），只限制它的速度。
        v_lim = np.full(nv, self.velocity_limit)
        v_lim[:robot.base_nv] = self.base_velocity_limit
        upper_rows = np.arange(robot.base_nv, nv)
        l_pos = np.full(nv, -np.inf)
        u_pos = np.full(nv, np.inf)
        l_pos[upper_rows] = (robot.q_min[upper_rows] - q[upper_rows]) / self.dt
        u_pos[upper_rows] = (robot.q_max[upper_rows] - q[upper_rows]) / self.dt
        l_box = np.maximum(l_pos, -v_lim)
        u_box = np.minimum(u_pos, v_lim)
        l_box = np.minimum(l_box, u_box)

        A_ineq = np.zeros((nv, nvar))
        A_ineq[np.arange(nv), np.arange(nv)] = 1.0

        # 质心投影稳定：预测 com + J_com qd * h 的 x/y 分量落在支撑矩形内。
        com_pos, J_com, _, _ = robot.base_frame_com(q, np.zeros(nv))
        h_com = self.com_horizon
        A_com = np.zeros((4, nvar))
        A_com[0, :] = h_com * J_com[0, :]
        A_com[1, :] = h_com * J_com[1, :]
        A_com[2, :] = -h_com * J_com[0, :]
        A_com[3, :] = -h_com * J_com[1, :]
        l_com = np.full(4, -np.inf)
        u_com = np.array([
            self.com_bound_x[1] - com_pos[0],
            self.com_bound_y[1] - com_pos[1],
            com_pos[0] - self.com_bound_x[0],
            com_pos[1] - self.com_bound_y[0],
        ])

        A = np.vstack([A_ineq, A_com])
        lower = np.concatenate([l_box, l_com])
        upper = np.concatenate([u_box, u_com])
        return P, g, A, lower, upper, float(max(ee_errors)), com_pos[:2]

    def solve(self, q, v=None):
        """求解一次速度级 IK，返回 ``(qd, info)``。"""
        q = np.asarray(q, dtype=float)

        if self.base_approach_mode:
            # 显式接近阶段：锁定全部上半身、解锁底盘。首次进入时记录当前
            # 构型，后续即使底盘运动也不重采样，保证上身相对底盘不动。
            if self._approach_q_hold is None:
                self._approach_q_hold = q.copy()
                self.waist_q_hold = q[self._torso_rows].copy()
            self.waist_locked = True
            self.base_locked = False
            self.base_relock_pending = False
            self.waist_relock_pending = False
        else:
            # 先更新正运动学，再用三层可达性评估层决定腰身和底盘是否参与：
            #   1) 手臂单独可达           -> 锁腰、锁底盘；
            #   2) 手臂不可达、腰+手臂可达 -> 解锁腰、锁底盘；
            #   3) 腰+手臂都不可达         -> 解锁腰、解锁底盘。
            # 与 WBC 使用同一套滞回阈值，保证参考层和执行层状态一致。
            pin.forwardKinematics(self.robot.model, self.robot.data, q)
            pin.updateFramePlacements(self.robot.model, self.robot.data)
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
                self.waist_q_hold = q[self._torso_rows].copy()
            self.waist_locked = waist_locked
            self.base_locked = base_locked

        t0 = time.perf_counter()
        P, g, A, lower, upper, ee_error, com_xy = self._build_qp(q)
        P_sparse = _pack_csc(P, self._P_template)
        A_sparse = _pack_csc(A, self._A_template)

        if self._solver is None:
            self._solver = osqp.OSQP()
            self._solver.setup(
                P=P_sparse,
                q=g,
                A=A_sparse,
                l=lower,
                u=upper,
                verbose=False,
                warm_starting=True,
                polishing=False,
                eps_abs=1e-4,
                eps_rel=1e-4,
                max_iter=4000,
                time_limit=0.004,
            )
        else:
            self._solver.update(Px=P_sparse.data, Ax=A_sparse.data, q=g, l=lower, u=upper)

        self._solver.warm_start(x=self.last_solution)
        result = self._solver.solve()
        if result.info.status_val not in (1, 2) or result.x is None:
            raise RuntimeError(f"OSQP failed: {result.info.status}")
        self.last_solution = result.x.copy()
        qd = result.x
        return qd, {
            "ee_error": ee_error,
            "solve_time_ms": (time.perf_counter() - t0) * 1000.0,
            "status": result.info.status,
            "com_xy": com_xy,
            "waist_locked": self.waist_locked,
            "base_locked": self.base_locked,
            "base_relock_pending": self.base_relock_pending,
            "waist_relock_pending": self.waist_relock_pending,
            "base_approach": self.base_approach_mode,
        }

    def step(self, q, v=None):
        """解出 qd 并积分一个时间步，返回下一时刻的关节位置。"""
        q = np.asarray(q, dtype=float)
        qd, info = self.solve(q, v=v)
        q_next = pin.integrate(self.robot.model, q, qd * self.dt)
        return q_next, qd, info
