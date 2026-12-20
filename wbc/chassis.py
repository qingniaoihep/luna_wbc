"""可移动底盘的松耦合运动层。

底盘被建模成一个在水平面上可平移（x/y）和旋转（yaw）的平面平台，与上半身
保持松耦合：上半身仍由 :mod:`wbc.controller` / :mod:`wbc.ik` 在“底盘坐标系”
里解算（固定底座假设），底盘则作为一个独立的低速外环，只有当目标超出上半身
整体可达范围时才开始移动。

三层决策（由调用方按目标距离从小到大排列）：

  1. 目标在双臂单独可达范围内  -> 锁腰、底盘不动；
  2. 超出双臂但仍在腰身+手臂可达范围内 -> 腰身参与够取、底盘仍不动；
  3. 超出上半身整体可达范围   -> 底盘朝目标方向移动，把目标“送”回可达范围。

底盘移动必须满足“不倾覆”约束。倾覆发生在整车质心（COM）的水平投影滑出支撑
多边形时。平面底盘的平移加速度 a 会让质心相对支撑多边形产生 ``-a * h / g``
的偏移（h 为质心高度，g 为重力加速度）。因此本模块每一步都根据当前整车质心
位置实时限制平移加速度：::

    a_max = g * (L - |com_offset|) / h

其中 ``L`` 是沿运动方向的支撑半宽。该限制叠加上标称加速度上限，共同决定本
控制周期允许的最大速度增量，从而保证指令层面不会把底盘“甩翻”。

输出是底盘的目标速度 ``(vx, vy, omega)``，由 ``main.py`` 直接写入 MuJoCo
平面关节的 ``qvel``，等价于一个理想的轮式移动平台速度接口。
"""

from __future__ import annotations

import numpy as np


def _wrap_angle(theta: float) -> float:
    """把角度折到 ``[-pi, pi]``，用于 yaw 误差。"""
    return float((theta + np.pi) % (2.0 * np.pi) - np.pi)


class ChassisController:
    """平面底盘的外环运动规划 + 不倾覆加速度限制。"""

    def __init__(
        self,
        upper_body_reach: float = 1.8,
        reach_margin: float = 0.92,
        v_max: float = 0.6,
        a_max: float = 1.5,
        omega_max: float = 0.5,
        alpha_max: float = 1.0,
        kp_xy: float = 1.2,
        kp_yaw: float = 1.5,
        support_x: float = 0.21,
        support_y: float = 0.19,
        safety: float = 0.7,
        gravity: float = 9.81,
        dt: float = 0.005,
        pos_deadzone: float = 0.03,
        yaw_deadzone: float = 0.05,
    ):
        # 上半身整体可达半径（从底盘原点出发），由 PinocchioRobot 初始化时
        # 采样得到。reach_margin 让底盘在目标还差一点就够不到时提前介入，
        # 并把目标送到可达范围的 92% 处，给上半身留出收尾余量。
        self.upper_body_reach = float(upper_body_reach)
        self.reach_eff = float(upper_body_reach) * float(reach_margin)

        # 底盘速度/加速度上限（平动与转动分开）。
        self.v_max = float(v_max)
        self.a_max = float(a_max)
        self.omega_max = float(omega_max)
        self.alpha_max = float(alpha_max)

        # 比例增益：kp_xy 把“还差多远才够到”换算成目标速度；kp_yaw 把 yaw
        # 误差换算成目标角速度。
        self.kp_xy = float(kp_xy)
        self.kp_yaw = float(kp_yaw)

        # 支撑多边形半宽（轮底接触点构成的矩形），以及倾覆约束的安全系数。
        self.support_x = float(support_x)
        self.support_y = float(support_y)
        self.safety = float(safety)
        self.gravity = float(gravity)
        self.dt = float(dt)
        # 底盘拖拽标记的判据：标记与底盘的位置/姿态误差小于这两个阈值时，
        # 认为用户没有在拖拽，回落到自动可达外环。
        self.pos_deadzone = float(pos_deadzone)
        self.yaw_deadzone = float(yaw_deadzone)

    def _tip_accel_limit(self, total_com_base: np.ndarray) -> float:
        """由当前整车质心计算不倾覆允许的最大平动加速度。"""
        com = np.asarray(total_com_base, dtype=float)
        h = max(float(com[2]), 0.1)  # 质心高度下限，避免除零
        ax = self.gravity * (self.support_x - abs(float(com[0]))) / h
        ay = self.gravity * (self.support_y - abs(float(com[1]))) / h
        # 取两个方向里更紧的那个，再乘安全系数，最后与标称上限取小。
        return min(self.a_max, self.safety * max(0.0, min(ax, ay)))

    def step(
        self,
        base_pos: np.ndarray,
        base_yaw: float,
        base_vel: np.ndarray,
        base_yaw_rate: float,
        target_left_world: np.ndarray,
        target_right_world: np.ndarray,
        total_com_base: np.ndarray,
    ):
        """返回 ``(vx, vy, omega, active)``。

        参数均为世界系/底盘系的 numpy 数组：``base_pos`` 为底盘 xy，``base_vel``
        为底盘 xy 速度，``total_com_base`` 为整车质心在底盘坐标系里的位置。
        """
        base_pos = np.asarray(base_pos, dtype=float)
        base_vel = np.asarray(base_vel, dtype=float)
        targets = np.stack(
            [np.asarray(target_left_world, dtype=float),
             np.asarray(target_right_world, dtype=float)]
        )  # (2, 3)

        # 从底盘原点看两个目标的三维距离，取更远的那一个作为“约束最紧”的目标。
        base_xyz = np.array([base_pos[0], base_pos[1], 0.0])
        d3 = np.linalg.norm(targets - base_xyz[None, :], axis=1)
        i = int(np.argmax(d3))
        target_far = targets[i]
        d3_far = float(d3[i])

        # 目标高度在底盘移动过程中不变，因此想让目标三维距离回到 reach_eff，
        # 只需把水平距离缩到 sqrt(reach_eff^2 - z^2)。
        tz = float(target_far[2])
        d_xy_des = float(np.sqrt(max(0.0, self.reach_eff**2 - tz**2)))

        dxy = target_far[:2] - base_pos
        d_xy = float(np.linalg.norm(dxy))
        excess = d_xy - d_xy_des

        # 目标已进入上半身可达范围：底盘不主动移动。
        if excess <= 1e-3 or d_xy < 1e-3:
            v_new = np.zeros(2)
            omega_new = 0.0
            return v_new[0], v_new[1], omega_new, False

        # 平动目标速度：沿着“底盘 -> 最远目标”的水平方向，按比例把误差压掉。
        direction = dxy / d_xy
        v_des = self.kp_xy * excess * direction
        v_des_norm = float(np.linalg.norm(v_des))
        if v_des_norm > self.v_max:
            v_des = v_des * (self.v_max / v_des_norm)

        # 不倾覆加速度上限 -> 本周期允许的最大速度增量 -> 平滑速率限制。
        a_lim = self._tip_accel_limit(total_com_base)
        dv = v_des - base_vel
        dv_norm = float(np.linalg.norm(dv))
        max_dv = a_lim * self.dt
        if dv_norm > max_dv:
            dv = dv * (max_dv / dv_norm)
        v_new = base_vel + dv
        v_new_norm = float(np.linalg.norm(v_new))
        if v_new_norm > self.v_max:
            v_new = v_new * (self.v_max / v_new_norm)

        # yaw 对齐：让底盘 +x 轴慢慢转向最远目标，便于上半身在正前方够取。
        desired_yaw = float(np.arctan2(dxy[1], dxy[0]))
        err_yaw = _wrap_angle(desired_yaw - float(base_yaw))
        omega_des = np.clip(self.kp_yaw * err_yaw, -self.omega_max, self.omega_max)
        domega = float(np.clip(omega_des - float(base_yaw_rate),
                               -self.alpha_max * self.dt,
                               self.alpha_max * self.dt))
        omega_new = float(base_yaw_rate) + domega

        return v_new[0], v_new[1], omega_new, True

    def track_pose(
        self,
        base_pos: np.ndarray,
        base_yaw: float,
        base_vel: np.ndarray,
        base_yaw_rate: float,
        x_des: float,
        y_des: float,
        yaw_des: float,
        total_com_base: np.ndarray,
    ):
        """返回 ``(vx, vy, omega, active)``，让底盘跟随用户拖拽的平面位姿。

        与 :meth:`step` 不同，这里的期望位姿直接来自 mocap 拖拽标记，而不是
        由“目标是否超出上半身可达范围”决定。手动模式仍沿用同一条不倾覆加速
        度上限和速度/角速度限幅，避免猛拖底盘把平台甩翻。
        """
        base_pos = np.asarray(base_pos, dtype=float)
        base_vel = np.asarray(base_vel, dtype=float)

        # 位置误差（世界系平面）与 yaw 误差。
        dxy = np.array([float(x_des) - base_pos[0], float(y_des) - base_pos[1]])
        d = float(np.linalg.norm(dxy))
        err_yaw = _wrap_angle(float(yaw_des) - float(base_yaw))

        # 位置误差按比例变成目标速度，再套不倾覆加速度上限做速率限制。
        v_des = self.kp_xy * dxy
        v_des_norm = float(np.linalg.norm(v_des))
        if v_des_norm > self.v_max:
            v_des = v_des * (self.v_max / v_des_norm)

        a_lim = self._tip_accel_limit(total_com_base)
        dv = v_des - base_vel
        dv_norm = float(np.linalg.norm(dv))
        max_dv = a_lim * self.dt
        if dv_norm > max_dv:
            dv = dv * (max_dv / dv_norm)
        v_new = base_vel + dv
        v_new_norm = float(np.linalg.norm(v_new))
        if v_new_norm > self.v_max:
            v_new = v_new * (self.v_max / v_new_norm)

        # yaw 对齐，速率限制与自动模式一致。
        omega_des = np.clip(self.kp_yaw * err_yaw, -self.omega_max, self.omega_max)
        domega = float(np.clip(omega_des - float(base_yaw_rate),
                               -self.alpha_max * self.dt,
                               self.alpha_max * self.dt))
        omega_new = float(base_yaw_rate) + domega

        active = d > self.pos_deadzone or abs(err_yaw) > self.yaw_deadzone
        return v_new[0], v_new[1], omega_new, active
