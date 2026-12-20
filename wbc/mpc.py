"""Whole-body MPC 监督层（线性化单次 SQP / RTI，OSQP 求解）。

与底层单步逆动力学 QP 不同，这里在一个有限的预测时域上求解整条
``(q, v, ddq)`` 轨迹，目标是把拖拽层给出的软目标 ``x_drag`` 平滑地变成一条
全身参考轨迹。MPC 只做监督：它不直接输出力矩，而是把时域上的第一步参考写入
参考缓冲，交给 200 Hz 的底层 IK/WBC 跟踪，符合“拖拽层 -> MPC 监督层 ->
底层 QP”的三层结构。

优化问题在每一个 MPC 周期围绕当前状态 ``(q0, v0)`` 做一次线性化（即 RTI 的
一次 SQP 迭代），把非线性全阶动力学近似成线性约束后交给 OSQP：:

    min  sum_k [ w_ee ||x_ee(q_k) - x_drag||^2
               + w_b  ||x_b(q_k)  - x_b_ref||^2
               + w_reg||ddq_k||^2 + w_f||f_k||^2 ]
    s.t. q_0 = q0, v_0 = v0
         q_{k+1} = q_k + dt v_k + 0.5 dt^2 ddq_k
         v_{k+1} = v_k + dt ddq_k
         tau_min <= M ddq_k + h + D v_k - Jc^T f_k <= tau_max
         v_min <= v_k <= v_max
         f_z >= 0,  sum f_z = m g,  (f_x, f_y) in Coulomb cone

其中 ``tau = M ddq + h + D v - Jc^T f`` 是全阶动力学方程（底盘三行 tau 被限为
0，其加速度完全由轮地接触力决定），力矩限位以该等式两侧的上下界形式保留，
与底层 ``WholeBodyQP`` 的动力学约束严格一致。轮滚动在这里体现为平面底盘
的轮地接触雅可比 + 库仑摩擦锥 + 底盘速度上限：四轮固定接触点若再加“纯滚动
无滑移”等式会过约束三个平面自由度，因此底盘采用与现有仿真一致的全向平面
平台模型（轮地接触力在摩擦锥内可产生任意平面力旋量，对应麦克纳姆/转向轮
底盘的特性），这比强加纯滚动更符合本底盘。

参考：Mastalli et al., "Crocoddyl: An Efficient and Versatile Framework for
Multi-Contact Optimal Control"（arXiv:2010.06322）中关于全身轨迹优化与接触
约束的建模方式；本实现针对速度接口平面底盘做了上述简化。
"""

from __future__ import annotations

import time

import numpy as np
import osqp
import pinocchio as pin
from scipy import sparse

from wbc.controller import FRICTION_FACETS, FRICTION_MU, PinocchioRobot


class ReferenceBuffer:
    """MPC 输出到底层 QP 的参考缓冲，带线性插值。"""

    def __init__(self, nv: int):
        self.nv = int(nv)
        self.q_seq = np.zeros((1, self.nv))
        self.v_seq = np.zeros((1, self.nv))
        self.ddq_seq = np.zeros((1, self.nv))
        self.period = 0.04
        self._t = 0.0

    def set_plan(self, q_seq, v_seq, ddq_seq, period: float) -> None:
        self.q_seq = np.asarray(q_seq, dtype=float)
        self.v_seq = np.asarray(v_seq, dtype=float)
        self.ddq_seq = np.asarray(ddq_seq, dtype=float)
        self.period = float(period)
        self._t = 0.0

    def sample(self, t: float):
        """在 ``[0, period]`` 内按 MPC 步长线性插值，返回 ``(q, v, ddq)``。"""
        dt = self.period / max(1, self.q_seq.shape[0] - 1)
        t = min(max(0.0, float(t)), self.period)
        k = int(t // dt)
        k = min(k, self.q_seq.shape[0] - 2)
        frac = (t - k * dt) / dt
        q = self.q_seq[k] + frac * (self.q_seq[k + 1] - self.q_seq[k])
        v = self.v_seq[k] + frac * (self.v_seq[k + 1] - self.v_seq[k])
        if self.ddq_seq.shape[0] > k:
            ddq = self.ddq_seq[k]
        else:
            ddq = np.zeros(self.nv)
        return q, v, ddq

    def latest(self):
        return self.sample(self._t)


class WholeBodyMPC:
    """有限时域线性化全身 MPC（一次 SQP 迭代）。"""

    def __init__(
        self,
        robot: PinocchioRobot,
        horizon: int = 6,
        dt: float = 0.04,
        w_ee: float = 1.0,
        w_base: float = 0.02,
        w_reg: float = 1e-3,
        w_f: float = 1e-4,
        mu: float = FRICTION_MU,
        friction_facets: int = FRICTION_FACETS,
        contact_points=None,
    ):
        self.robot = robot
        self.nv = robot.nv
        self.N = int(horizon)
        self.dt = float(dt)
        self.w_ee = float(w_ee)
        self.w_base = float(w_base)
        self.w_reg = float(w_reg)
        self.w_f = float(w_f)
        # 状态速度变量的极小正则化：v 不直接进入代价，给 P 补一个对角项保证
        # 半正定 Hessian 在 v 方向也正定，提升 OSQP 的数值稳定性。
        self.w_v = 1e-6
        self.mu = float(mu)
        self.friction_facets = int(friction_facets)
        if contact_points is None:
            from wbc.controller import BASE_CONTACT_POINTS
            contact_points = BASE_CONTACT_POINTS
        self.contact_points = np.asarray(contact_points, dtype=float)
        self.nc = self.contact_points.shape[0]
        self.nc3 = 3 * self.nc

        self._off_ddq = 0
        self._off_f = self.N * self.nv
        self._off_q = self._off_f + self.N * self.nc3
        self._off_v = self._off_q + (self.N + 1) * self.nv
        self.nvar = self._off_v + (self.N + 1) * self.nv
        self._ncon = (
            2 * self.nv
            + 4 * self.N * self.nv
            + self.N * (self.nc + 1 + self.nc * self.friction_facets)
        )

        self._solver = None
        self._prev_x = None
        self.gravity_z = -float(robot.model.gravity.linear[2])

    @staticmethod
    def _add(P, i, j, val):
        if i <= j:
            P[0].append(i)
            P[1].append(j)
            P[2].append(val)

    def _contact_jacobian(self, q):
        psi = float(q[2])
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
        return J

    def _frame_position_jacobian(self, frame_name):
        fid = self.robot.frame_ids[frame_name]
        J = np.asarray(
            pin.getFrameJacobian(
                self.robot.model, self.robot.data, fid, pin.LOCAL_WORLD_ALIGNED
            ),
            dtype=float,
        )
        pos = self.robot.data.oMf[fid].translation.copy()
        return J[:3, :], pos

    def _build_qp(self, q0, v0, targets, base_ref):
        robot = self.robot
        model, data = robot.model, robot.data
        nv, N, nc, nc3 = self.nv, self.N, self.nc, self.nc3
        nvar, ncon = self.nvar, self._ncon
        dt = self.dt

        robot.update(q0, v0)
        pin.computeAllTerms(model, data, q0, v0)
        M = data.M.copy()
        M = np.triu(M) + np.triu(M, 1).T
        h = data.nle.copy()
        D = robot.damping
        Jc = self._contact_jacobian(q0)

        frame_jacs = {}
        for key in ("left_ee", "right_ee"):
            frame_jacs[key] = self._frame_position_jacobian(key)

        P_rows, P_cols, P_vals = [], [], []
        g = np.zeros(nvar)

        # 控制正则化：ddq 与接触力。
        for k in range(N):
            for j in range(nv):
                self._add((P_rows, P_cols, P_vals),
                          self._off_ddq + k * nv + j,
                          self._off_ddq + k * nv + j,
                          2.0 * self.w_reg)
        for k in range(N):
            for j in range(nc3):
                self._add((P_rows, P_cols, P_vals),
                          self._off_f + k * nc3 + j,
                          self._off_f + k * nc3 + j,
                          2.0 * self.w_f)
        # 状态速度变量 v 的极小正则化（v0 被等式钉住，其余 k=1..N）。
        for k in range(N + 1):
            for j in range(nv):
                self._add((P_rows, P_cols, P_vals),
                          self._off_v + k * nv + j,
                          self._off_v + k * nv + j,
                          2.0 * self.w_v)

        # 末端跟踪：线性化 x_ee(q_k) ≈ p0 + J_pos (q_k - q0)。
        for key, target in targets.items():
            J_pos, p0 = frame_jacs[key]
            b = np.asarray(target, dtype=float) - p0 + J_pos @ q0
            ATA = J_pos.T @ J_pos
            ATb = J_pos.T @ b
            for k in range(1, N + 1):
                base_col = self._off_q + k * nv
                rows, cols = np.nonzero(ATA)
                for i, j in zip(rows, cols):
                    self._add((P_rows, P_cols, P_vals),
                              base_col + i, base_col + j,
                              2.0 * self.w_ee * ATA[i, j])
                g[base_col:base_col + nv] += -2.0 * self.w_ee * ATb

        # 底盘跟踪：小权重但非零，让底盘只在必要时代价更低时才移动。
        for k in range(1, N + 1):
            base_col = self._off_q + k * nv
            for j in range(robot.base_nv):
                self._add((P_rows, P_cols, P_vals),
                          base_col + j, base_col + j,
                          2.0 * self.w_base)
            g[base_col:base_col + robot.base_nv] += (
                -2.0 * self.w_base * base_ref
            )

        A_rows, A_cols, A_vals = [], [], []
        lower = np.zeros(ncon)
        upper = np.zeros(ncon)
        row = 0

        def add_row(idx, coeff_pairs, l, u):
            for col, val in coeff_pairs:
                if val != 0.0:
                    A_rows.append(idx)
                    A_cols.append(col)
                    A_vals.append(val)
            lower[idx] = l
            upper[idx] = u

        # 1) 初始状态等式。
        for j in range(nv):
            add_row(row, [(self._off_q + j, 1.0)], q0[j], q0[j]); row += 1
            add_row(row, [(self._off_v + j, 1.0)], v0[j], v0[j]); row += 1

        # 2) 状态传播等式。
        for k in range(N):
            qk = self._off_q + k * nv
            qk1 = self._off_q + (k + 1) * nv
            vk = self._off_v + k * nv
            vk1 = self._off_v + (k + 1) * nv
            dk = self._off_ddq + k * nv
            for j in range(nv):
                # v_{k+1} - v_k - dt ddq_k = 0
                add_row(row, [(vk1 + j, 1.0), (vk + j, -1.0),
                              (dk + j, -dt)], 0.0, 0.0)
                row += 1
                # q_{k+1} - q_k - dt v_k - 0.5 dt^2 ddq_k = 0
                add_row(row, [(qk1 + j, 1.0), (qk + j, -1.0),
                              (vk + j, -dt), (dk + j, -0.5 * dt * dt)],
                        0.0, 0.0)
                row += 1

        # 3) 力矩限位：tau = M ddq + h + D v - Jc^T f，把 h 移到上下界后，
        #    -effort <= M ddq + D v - Jc^T f + h <= effort。
        #    底盘三行 effort=0，等价于 tau_base=0（加速度完全由接触力决定）。
        for k in range(N):
            dk = self._off_ddq + k * nv
            vk = self._off_v + k * nv
            fk = self._off_f + k * nc3
            for j in range(nv):
                coeffs = []
                for m in range(nv):
                    if M[j, m] != 0.0:
                        coeffs.append((dk + m, M[j, m]))
                if D[j] != 0.0:
                    coeffs.append((vk + j, D[j]))
                for m in range(nc3):
                    if Jc.T[j, m] != 0.0:
                        coeffs.append((fk + m, -Jc.T[j, m]))
                add_row(row, coeffs,
                        -robot.effort[j] - h[j],
                        robot.effort[j] - h[j])
                row += 1

        # 4) 速度限位：v_k (k=1..N)。
        v_min = np.full(nv, -2.0)
        v_max = np.full(nv, 2.0)
        v_min[:robot.base_nv] = -robot.base_velocity_limit
        v_max[:robot.base_nv] = robot.base_velocity_limit
        for k in range(1, N + 1):
            vk = self._off_v + k * nv
            for j in range(nv):
                add_row(row, [(vk + j, 1.0)], v_min[j], v_max[j]); row += 1

        # 5) 摩擦锥：fz >= 0，sum fz = m g，Coulomb cone 半平面。
        normal_sum = robot.total_mass * self.gravity_z
        angles = (2.0 * np.pi * np.arange(self.friction_facets)
                  / self.friction_facets)
        dirs = np.stack([np.cos(angles), np.sin(angles)], axis=1)
        for k in range(N):
            fk = self._off_f + k * nc3
            for i in range(nc):
                add_row(row, [(fk + 3 * i + 2, -1.0)], -np.inf, 0.0)
                row += 1
            bal = [(fk + 3 * i + 2, 1.0) for i in range(nc)]
            add_row(row, bal, normal_sum, normal_sum)
            row += 1
            for i in range(nc):
                base = fk + 3 * i
                for a in range(self.friction_facets):
                    add_row(row, [(base, dirs[a, 0]),
                                  (base + 1, dirs[a, 1]),
                                  (base + 2, -self.mu)],
                            -np.inf, 0.0)
                    row += 1

        P = sparse.coo_matrix(
            (P_vals, (P_rows, P_cols)), shape=(nvar, nvar)
        ).tocsc()
        A = sparse.coo_matrix(
            (A_vals, (A_rows, A_cols)), shape=(ncon, nvar)
        ).tocsc()
        return P, g, A, lower, upper

    def solve(self, q0, v0, left_target, right_target,
              base_ref=None):
        q0 = np.asarray(q0, dtype=float)
        v0 = np.asarray(v0, dtype=float)
        if base_ref is None:
            base_ref = q0[:self.robot.base_nv].copy()
        t0 = time.perf_counter()

        P, g, A, lower, upper = self._build_qp(
            q0, v0,
            {"left_ee": left_target, "right_ee": right_target},
            base_ref,
        )

        if self._solver is None:
            self._solver = osqp.OSQP()
            self._solver.setup(
                P=P, q=g, A=A, l=lower, u=upper,
                verbose=False,
                warm_starting=True,
                polishing=False,
                eps_abs=1e-4,
                eps_rel=1e-4,
                max_iter=2000,
                time_limit=0.02,
            )
        else:
            self._solver.update(Px=P.data, Ax=A.data, q=g, l=lower, u=upper)

        if self._prev_x is not None and self._prev_x.size == self.nvar:
            self._solver.warm_start(x=self._prev_x)
        result = self._solver.solve()
        solve_ms = (time.perf_counter() - t0) * 1000.0

        if result.info.status_val not in (1, 2) or result.x is None:
            # 安全回退：保持当前状态，底层仍能跟踪。
            q_seq = np.tile(q0, (self.N + 1, 1))
            v_seq = np.tile(v0, (self.N + 1, 1))
            ddq_seq = np.zeros((self.N, self.nv))
            return q_seq, v_seq, ddq_seq, {
                "solve_time_ms": solve_ms,
                "status": result.info.status_val,
                "failed": True,
            }

        x = result.x.copy()
        self._prev_x = x

        q_seq = np.zeros((self.N + 1, self.nv))
        v_seq = np.zeros((self.N + 1, self.nv))
        ddq_seq = np.zeros((self.N, self.nv))
        for k in range(self.N):
            ddq_seq[k] = x[self._off_ddq + k * self.nv:
                           self._off_ddq + (k + 1) * self.nv]
        q_seq[0] = q0
        v_seq[0] = v0
        for k in range(self.N):
            v_seq[k + 1] = v_seq[k] + self.dt * ddq_seq[k]
            q_seq[k + 1] = (
                q_seq[k] + self.dt * v_seq[k]
                + 0.5 * self.dt * self.dt * ddq_seq[k]
            )
        return q_seq, v_seq, ddq_seq, {
            "solve_time_ms": solve_ms,
            "status": result.info.status_val,
            "failed": False,
        }
