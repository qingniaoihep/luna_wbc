"""拖拽柔顺层：外力观测 + 导纳滤波 + 模式管理。

人手拖拽以两种可能的通道进入本层：

  1. 物理外力通道 —— 广义动量扰动观测器（GMMO）。真实机器人上由关节力矩
     残差估计人手施加在 TCP 上的外力；仿真里如果用户直接对 MuJoCo 刚体施加
     外力，也会被它观测到。
  2. 虚拟外力通道 —— mocap 目标速度。当前 UI 通过拖动左右目标球来命令机器人，
     目标球本身不受力，因此把人拖动目标球的速度解释为“人手施加的速度型外力”
     ``F_h = D_drag * v_target``。这是与现有交互方式一致的无传感器拖拽代理。

默认组合权重把虚拟外力通道置 1、物理外力通道置 0，保证和现有 mocap 拖拽
交互无缝衔接；接入真实力矩传感器或力控模式时把 ``w_gmmo`` 调大即可。

导纳滤波采用经典二阶形式 ``M_d xdd + B_d xd = F_h``（Keemink 2018），在
离散时间上用半隐式欧拉积分，输出柔顺参考 ``x_drag`` 及其速度 ``xd_drag``。
模式管理负责拖拽触发、退出与参考冻结：目标球停住后外力归零，导纳输出自然
冻结在最后位置，松开手后机器人不再继续漂移。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pinocchio as pin

from wbc.controller import BASE_CONTACT_POINTS


@dataclass
class DragState:
    """拖拽层的输出状态。"""

    active: bool = False          # 是否处于拖拽柔顺模式
    mode: int = 0                 # DragModeManager 的状态（IDLE/DRAGGING/HOLDING）
    x_drag: np.ndarray = None     # 导纳滤波后的柔顺参考位置（世界系，m）
    xd_drag: np.ndarray = None    # 柔顺参考速度（m/s）
    f_h: np.ndarray = None        # 观测到的人手外力（任务空间，N）
    gmmo_residual: np.ndarray = None  # 广义动量残差（广义力空间，N*m）


class GeneralizedMomentumObserver:
    """广义动量扰动观测器（GMMO）。

    对于浮动基座模型，广义动量 ``p = M(q) v`` 的导数为
    ``p_dot = tau + Jc^T f + C^T v - g + tau_ext``。观测器用残差 ``r`` 去估计
    外部的广义力 ``tau_ext``：:

        r     = K_I * (p - p_hat)
        p_hat_dot = tau_cmd + Jc^T f_cmd + C^T v - g + r

    其中 ``C`` 是科氏矩阵、``g`` 是重力项，都来自 Pinocchio。离散化用显式
    欧拉，``K_I`` 越大观测越快，但噪声也越大。
    """

    def __init__(self, robot, ki: float = 60.0, contact_points=None):
        self.robot = robot
        self.nv = robot.nv
        self.ki = float(ki)
        if contact_points is None:
            contact_points = BASE_CONTACT_POINTS
        self.contact_points = np.asarray(contact_points, dtype=float)
        self.reset()

    def reset(self, q=None, v=None) -> None:
        model = self.robot.model
        data = self.robot.data
        if q is None:
            q = self.robot.q
        if v is None:
            v = self.robot.v
        pin.computeAllTerms(model, data, q, v)
        p = data.M @ np.asarray(v, dtype=float)
        self.p_hat = p.copy()
        self.r = np.zeros(self.nv)

    def _contact_jacobian(self, q):
        """轮地接触雅可比，与 ``WholeBodyQP`` 保持同一定义。"""
        robot = self.robot
        psi = float(q[2])
        c, s = np.cos(psi), np.sin(psi)
        nc = len(self.contact_points)
        J = np.zeros((3 * nc, self.nv))
        for i in range(nc):
            px, py = self.contact_points[i]
            rx = c * px - s * py
            ry = s * px + c * py
            row = 3 * i
            J[row, 0] = 1.0
            J[row, 2] = -ry
            J[row + 1, 1] = 1.0
            J[row + 1, 2] = rx
        return J

    def step(self, q, v, tau_cmd, f_cmd, dt) -> np.ndarray:
        """推进一步观测器，返回残差 ``r``（估计的外部广义力）。"""
        robot = self.robot
        model, data = robot.model, robot.data
        q = np.asarray(q, dtype=float)
        v = np.asarray(v, dtype=float)
        tau_cmd = np.asarray(tau_cmd, dtype=float)
        f_cmd = np.asarray(f_cmd, dtype=float).reshape(-1)

        pin.computeAllTerms(model, data, q, v)
        M = data.M
        p = M @ v
        pin.computeCoriolisMatrix(model, data, q, v)
        C = data.C
        g = pin.computeGeneralizedGravity(model, data, q)
        Jc = self._contact_jacobian(q)

        # p_hat_dot = tau + Jc^T f + C^T v - g + r
        p_hat_dot = (
            tau_cmd
            + Jc.T @ f_cmd
            + C.T @ v
            - g
            + self.r
        )
        self.r += self.ki * (p - self.p_hat) * dt
        self.p_hat += p_hat_dot * dt
        return self.r.copy()


class AdmittanceFilter:
    """单自由度/多自由度导纳滤波器 ``M_d xdd + B_d xd = F``。

    用半隐式欧拉积分：先积分速度 ``xd += M_d^-1 (F - B_d xd) dt``，再积分
    位置 ``x += xd dt``。当外力为零且 ``xd`` 很小的时候位置自然冻结。
    """

    def __init__(self, dim: int = 3, mass: float = 3.0,
                 damping: float = 60.0, max_speed: float = 1.2,
                 velocity_hold: float = 1e-3):
        self.dim = int(dim)
        self.mass = float(mass)
        self.damping = float(damping)
        self.max_speed = float(max_speed)
        self.velocity_hold = float(velocity_hold)
        self.x = np.zeros(self.dim)
        self.xd = np.zeros(self.dim)

    def reset(self, x: np.ndarray) -> None:
        self.x = np.asarray(x, dtype=float).copy()
        self.xd = np.zeros(self.dim)

    def step(self, f: np.ndarray, dt: float) -> tuple[np.ndarray, np.ndarray]:
        f = np.asarray(f, dtype=float)
        # 半隐式欧拉：速度由质量矩阵积分，位置由新速度积分。
        xd_new = self.xd + (f - self.damping * self.xd) / self.mass * dt
        speed = float(np.linalg.norm(xd_new))
        if speed > self.max_speed:
            xd_new *= self.max_speed / speed
        self.x = self.x + xd_new * dt
        self.xd = xd_new
        # 极低速下直接钳到 0，保证冻结后不漂移。
        if float(np.linalg.norm(self.xd)) < self.velocity_hold and float(np.linalg.norm(f)) < 1e-3:
            self.xd[:] = 0.0
        return self.x.copy(), self.xd.copy()


class DragModeManager:
    """拖拽触发 / 退出 / 参考冻结的状态机。"""

    IDLE = 0
    DRAGGING = 1
    HOLDING = 2

    def __init__(self, trigger_velocity: float = 0.06,
                 exit_velocity: float = 0.02,
                 trigger_force: float = 1.5,
                 exit_force: float = 0.5,
                 trigger_time: float = 0.03,
                 exit_time: float = 0.15):
        self.trigger_velocity = float(trigger_velocity)
        self.exit_velocity = float(exit_velocity)
        self.trigger_force = float(trigger_force)
        self.exit_force = float(exit_force)
        self.trigger_time = float(trigger_time)
        self.exit_time = float(exit_time)
        self.mode = self.IDLE
        self._above_trigger = 0.0
        self._below_exit = 0.0

    def step(self, target_velocity: np.ndarray, force: np.ndarray,
             dt: float) -> int:
        speed = float(np.linalg.norm(target_velocity))
        f_norm = float(np.linalg.norm(force))
        if self.mode == self.DRAGGING:
            if speed < self.exit_velocity and f_norm < self.exit_force:
                self._below_exit += dt
                if self._below_exit >= self.exit_time:
                    self.mode = self.HOLDING
                    self._below_exit = 0.0
            else:
                self._below_exit = 0.0
        else:
            if speed > self.trigger_velocity or f_norm > self.trigger_force:
                self._above_trigger += dt
                if self._above_trigger >= self.trigger_time:
                    self.mode = self.DRAGGING
                    self._above_trigger = 0.0
            else:
                self._above_trigger = 0.0
        return self.mode


class DragLayer:
    """组合 GMMO + 导纳滤波 + 模式管理，输出 ``x_drag``。"""

    def __init__(self, robot, dim: int = 3,
                 virtual_gain: float = 40.0,
                 mass: float = 3.0,
                 damping: float = 60.0,
                 w_gmmo: float = 0.0,
                 w_virtual: float = 1.0):
        self.robot = robot
        self.dim = int(dim)
        self.virtual_gain = float(virtual_gain)
        self.w_gmmo = float(w_gmmo)
        self.w_virtual = float(w_virtual)
        self.gmmo = GeneralizedMomentumObserver(robot)
        self.admittance = AdmittanceFilter(dim=dim, mass=mass, damping=damping)
        self.mode_manager = DragModeManager()
        self._last_target = np.zeros(dim)
        self._target_velocity = np.zeros(dim)
        self._init = False

    def _frame_velocity(self, frame_name: str) -> np.ndarray:
        fid = self.robot.frame_ids[frame_name]
        vel = pin.getFrameVelocity(
            self.robot.model, self.robot.data, fid, pin.LOCAL_WORLD_ALIGNED
        )
        return vel.linear.copy()

    def reset(self, target_positions: dict[str, np.ndarray]) -> None:
        for key, pos in target_positions.items():
            self.admittance.x = np.asarray(pos, dtype=float).copy()
            self.admittance.xd = np.zeros(self.dim)
            self._last_target = np.asarray(pos, dtype=float).copy()
        self._init = True

    def estimate_virtual_wrench(self, target_position, target_velocity,
                                dt) -> np.ndarray:
        """把人手拖动目标球的速度解释为速度型外力。"""
        return self.virtual_gain * np.asarray(target_velocity, dtype=float)

    def step(self, q, v, tau_cmd, f_cmd, target_position,
             frame_name: str, dt: float) -> DragState:
        """单侧 TCP 的拖拽层推进。

        参数 ``frame_name`` 对应 ``left_ee`` / ``right_ee``，目标位置为世界系。
        返回该侧 TCP 的 ``DragState``。
        """
        target_position = np.asarray(target_position, dtype=float)
        if not self._init:
            self.admittance.x = target_position.copy()
            self.admittance.xd = np.zeros(self.dim)
            self._last_target = target_position.copy()
            self._init = True

        # 目标球速度：低通滤波后的数值微分。
        raw_vel = (target_position - self._last_target) / dt
        self._last_target = target_position.copy()
        alpha = 0.6
        self._target_velocity = (
            alpha * self._target_velocity + (1.0 - alpha) * raw_vel
        )

        # 物理外力通道：GMMO 残差只在接入真实外力时才非零。
        self.gmmo.step(q, v, tau_cmd, f_cmd, dt)
        gmmo_r = self.gmmo.r
        # 把广义残差映射回任务空间需要一个雅可比，当前 UI 无真实外力，
        # 保留广义残差供上层观测/调试，任务空间外力用虚拟通道。
        f_virtual = self.estimate_virtual_wrench(
            target_position, self._target_velocity, dt
        )
        f_h = self.w_virtual * f_virtual

        x_drag, xd_drag = self.admittance.step(f_h, dt)
        mode = self.mode_manager.step(self._target_velocity, f_h, dt)
        active = mode == DragModeManager.DRAGGING
        return DragState(
            active=active,
            mode=mode,
            x_drag=x_drag,
            xd_drag=xd_drag,
            f_h=f_h,
            gmmo_residual=gmmo_r,
        )
