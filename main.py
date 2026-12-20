"""Run the composite floating-base whole-body controller in the MuJoCo viewer.

控制链路为三层：

  * 拖拽层 @ 1 kHz：广义动量观测器（GMMO）+ 导纳滤波 + 拖拽触发/退出/参考
    冻结。人手拖动目标球的速度被解释为外力 ``F_h``，导纳滤波器
    ``M_d xdd + B_d xd = F_h`` 输出柔顺参考 ``x_drag``；
  * Whole-body MPC @ 25 Hz：把 ``x_drag`` 作为软目标，在线性化全阶动力学、
    摩擦锥、轮地接触、关节/力矩限位下求解有限时域轨迹，第一条参考写入缓冲；
  * 底层 IK/WBC @ 200 Hz：按优先级执行 —— 1) 稳定性硬约束（质心支撑域、
    摩擦锥、速度限位），2) 拖拽柔顺（低阻抗跟踪 ``x_drag``），3) MPC 参考
    跟踪，4) 零空间姿态保持。底盘加速度由轮地接触力在摩擦锥内决定，积分成
    速度写入 MuJoCo 平面关节。
"""

import argparse
import time
from pathlib import Path

# GLFW：读取键盘按键常量（夹爪开合）。
import glfw
# MuJoCo：物理仿真引擎，负责动力学积分、渲染和 mocap 拖拽交互。
import mujoco
# NumPy：数值数组计算，状态映射、力矩写入和周期打印都依赖它。
import numpy as np
# Pinocchio：刚体运动学/动力学库，这里用来做四元数与旋转矩阵的相互转换。
import pinocchio as pin

# interactive_viewer：自带 GLFW 窗口的可视化封装，保留相机控制与 mocap
# 拖拽，并额外支持 Shift+左键点击读取世界坐标。
from interactive_viewer import InteractiveViewer

# wbc.controller：复合刚体全身逆动力学 QP 控制器。
from wbc.controller import BASE_JOINT_NAMES, PinocchioRobot, WholeBodyQP
# wbc.ik：速度级 QP 微分逆运动学，给 WBC 提供含底盘的关节参考 q_ik/qd_ik。
from wbc.ik import WholeBodyIK
# wbc.drag_layer：拖拽柔顺层（GMMO + 导纳 + 模式管理）。
from wbc.drag_layer import DragLayer, DragModeManager
# wbc.ee_interface：双臂末端笛卡尔控制接口，供路径规划器接入。
from wbc.ee_interface import DualArmEEInterface
# wbc.mpc：全身 MPC 监督层与参考缓冲。
from wbc.mpc import ReferenceBuffer, WholeBodyMPC


ROOT = Path(__file__).resolve().parent
# MuJoCo 场景文件：室内环境 + 平面可移动底盘 + 26 个上半身关节。
# 默认使用 MolmoSpaces 风格的室内场景，也可用 --mjcf 指回裸地面场景。
MJCF = ROOT / "models" / "mjcf" / "luna_molmospaces_scene.xml"
# 原始 URDF：Pinocchio 用它构建“底盘 + 上半身”的复合刚体模型。
URDF = ROOT / "models" / "source" / "gento_luna.urdf"


def _joint_id(model, name):
    """按名称查 MuJoCo 关节索引；找不到时抛出带关节名的错误。"""
    idx = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
    if idx < 0:
        raise RuntimeError(f"MuJoCo joint not found: {name}")
    return idx


def _actuator_id(model, name):
    """按名称查 MuJoCo 执行器索引；找不到时抛出带执行器名的错误。"""
    idx = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
    if idx < 0:
        raise RuntimeError(f"MuJoCo actuator not found: {name}")
    return idx


def _mocap_id(model, name):
    """按 body 名查 mocap 目标索引，用于把鼠标拖拽位置同步给控制器。"""
    body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
    if body < 0:
        raise RuntimeError(f"MuJoCo body not found: {name}")
    mocap = model.body_mocapid[body]
    if mocap < 0:
        raise RuntimeError(f"MuJoCo body is not a mocap target: {name}")
    return mocap


def _wrap_angle(theta):
    """把角度折到 ``[-pi, pi]``，避免底盘 yaw 与 Pinocchio integrate 错位。"""
    return float((float(theta) + np.pi) % (2.0 * np.pi) - np.pi)


def build_mapping(model, pin_robot):
    """建立 Pinocchio 关节序到 MuJoCo 的 qpos/dof/actuator 索引映射。"""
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
    """把 MuJoCo 当前状态按映射取回 Pinocchio 的 (q, v)，并折好 yaw 角。"""
    qadr, dofadr, _ = mapping
    q = data.qpos[qadr].copy()
    v = data.qvel[dofadr].copy()
    q[yaw_q_idx] = _wrap_angle(q[yaw_q_idx])
    return q, v


def main():
    parser = argparse.ArgumentParser(description="Whole-body MPC controller with viewer.")
    parser.add_argument("--mjcf", type=Path, default=MJCF,
                        help="MuJoCo scene file (default: luna_molmospaces_scene.xml)")
    args = parser.parse_args()
    scene_path = Path(args.mjcf)

    # ---- 载入 MuJoCo 场景 ----
    model = mujoco.MjModel.from_xml_path(str(scene_path))
    data = mujoco.MjData(model)
    model.opt.timestep = 0.001  # 仿真步长 1 ms（1 kHz）
    sim_dt = model.opt.timestep

    # 初始速度清零；位姿保持 MJCF 里的初始值（场景中的动态物体因此不会复位，
    # 机器人关节位姿稍后会由 pin_robot.q_ref 写回）。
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

    # ---- 构建控制侧对象 ----
    pin_robot = PinocchioRobot(URDF)
    controller = WholeBodyQP(pin_robot)
    ik = WholeBodyIK(pin_robot)
    # 双臂末端笛卡尔控制接口，默认关闭，路径规划器调用 enable() 后接管目标。
    ee_interface = DualArmEEInterface(pin_robot, controller, ik)
    # 拖拽柔顺层：左右 TCP 各一个。
    drag_left = DragLayer(pin_robot)
    drag_right = DragLayer(pin_robot)
    # Whole-body MPC 监督层 + 参考缓冲。horizon=6、25 Hz，单次 SQP/RTI。
    mpc_horizon = 6
    mpc_decimation = 40               # 25 Hz @ 1 kHz
    mpc = WholeBodyMPC(pin_robot, horizon=mpc_horizon, dt=sim_dt * mpc_decimation)
    ref_buffer = ReferenceBuffer(pin_robot.nv)

    mapping = build_mapping(model, pin_robot)
    qadr, dofadr, actuator_ids = mapping

    # 把 Pinocchio 的默认姿态写回 MuJoCo，再跑一次正向运动学。
    data.qpos[qadr] = pin_robot.q_ref
    data.qvel[dofadr] = 0.0
    mujoco.mj_forward(model, data)

    # ---- 初始化左右拖拽目标 ----
    left_mocap = _mocap_id(model, "left_target")
    right_mocap = _mocap_id(model, "right_target")

    q0, v0 = mujoco_state_to_pin(data, mapping, pin_robot.base_qpos_idx[2])
    pin_robot.update(q0, v0)
    initial_left_pos = np.array([0.45, 0.28, 0.95])
    initial_right_pos = np.array([0.45, -0.28, 0.95])
    for side, mocap_id, init_pos in (
        ("left", left_mocap, initial_left_pos),
        ("right", right_mocap, initial_right_pos),
    ):
        fid = pin_robot.frame_ids[f"{side}_ee"]
        pose = pin_robot.data.oMf[fid]
        data.mocap_pos[mocap_id] = init_pos
        data.mocap_quat[mocap_id] = pin.Quaternion(pose.rotation).coeffs()[[3, 0, 1, 2]]

    print("MuJoCo + Pinocchio composite floating-base whole-body MPC")
    print(f"Upper-body reach = {pin_robot.upper_body_reach:.3f} m")
    print("Layers: drag(GMMO+admittance)@1kHz -> whole-body MPC@25Hz -> IK/WBC@200Hz")
    print("Drag the green/blue spheres to lead the TCPs; release freezes the reference.")
    print("Shift+left-click prints the world coordinate under the cursor.")
    print("Press O to open both grippers, C to close both grippers.")
    print("Press ESC or close the viewer to stop.")

    control_decimation = 5          # 200 Hz 底层 IK/WBC
    control_dt = sim_dt * control_decimation
    mpc_period = sim_dt * mpc_decimation

    with InteractiveViewer(model, data) as viewer:
        viewer.cam.distance = 3.2
        viewer.cam.azimuth = 135
        viewer.cam.elevation = -18
        viewer.cam.lookat[:] = [0.25, 0.0, 0.85]

        step_count = 0
        last_tau = np.zeros(pin_robot.nv)
        last_f = np.zeros((controller.nc, 3))
        last_base_cmd = np.zeros(pin_robot.base_nv)
        ik_fail_count = 0
        wbc_fail_count = 0
        mpc_fail_count = 0
        info = {"ee_error": float("nan"), "solve_time_ms": float("nan")}
        mpc_info = {"solve_time_ms": float("nan")}

        while viewer.is_running():
            loop_start = time.perf_counter()

            # mocap 目标（世界系）。拖拽层始终用它推进内部状态；末端目标是否
            # 采用它取决于 ee_interface 是否启用。
            left_world = data.mocap_pos[left_mocap].copy()
            right_world = data.mocap_pos[right_mocap].copy()
            left_quat_mocap = data.mocap_quat[left_mocap]
            right_quat_mocap = data.mocap_quat[right_mocap]

            # 每个仿真步都把 MuJoCo 状态映射回 Pinocchio，供拖拽层与 MPC 使用。
            q, v = mujoco_state_to_pin(
                data, mapping, pin_robot.base_qpos_idx[2]
            )
            pin_robot.update(q, v)

            # ---- 键盘开合夹爪 ----
            # O = 双爪全开，C = 双爪全闭。夹爪参考写入 WBC/IK 的姿态任务，
            # 与末端目标（mocap 或路径规划接口）解耦，随时可用。
            for key in viewer.pop_key_events():
                if key == glfw.KEY_O:
                    ee_interface.open_grippers()
                    ee_interface.apply_grippers()
                    print("grippers: open")
                elif key == glfw.KEY_C:
                    ee_interface.close_grippers()
                    ee_interface.apply_grippers()
                    print("grippers: close")

            # ---- 拖拽层 @ 1 kHz ----
            left_drag = drag_left.step(
                q, v, last_tau, last_f, left_world, "left_ee", sim_dt
            )
            right_drag = drag_right.step(
                q, v, last_tau, last_f, right_world, "right_ee", sim_dt
            )

            # ---- 末端目标选择：路径规划接口优先，否则走 mocap/拖拽 ----
            if ee_interface.enabled:
                # 规划器接管：使用接口缓存的目标位姿，关闭拖拽柔顺（高刚度跟踪）。
                left_target = ee_interface.position["left"].copy()
                right_target = ee_interface.position["right"].copy()
                left_quat = ee_interface.quaternion["left"].copy()
                right_quat = ee_interface.quaternion["right"].copy()
                drag_active = False
                controller.set_drag_mode(False, False)
                ik.set_drag_mode(False, False)
            else:
                drag_active = left_drag.active or right_drag.active
                controller.set_drag_mode(left_drag.active, right_drag.active)
                ik.set_drag_mode(left_drag.active, right_drag.active)

                # 拖拽/冻结时跟踪 x_drag，空闲时直接跟踪 mocap 目标。
                def effective_target(drag, raw):
                    if drag.active or drag.mode == DragModeManager.HOLDING:
                        return drag.x_drag
                    return raw

                left_target = effective_target(left_drag, left_world)
                right_target = effective_target(right_drag, right_world)
                left_quat = left_quat_mocap
                right_quat = right_quat_mocap

            controller.set_cartesian_targets(
                left_target, left_quat, right_target, right_quat
            )
            ik.set_cartesian_targets(
                left_target, left_quat, right_target, right_quat
            )

            # ---- Whole-body MPC @ 25 Hz ----
            if step_count % mpc_decimation == 0:
                try:
                    q_seq, v_seq, ddq_seq, mpc_info = mpc.solve(
                        q, v, left_target, right_target
                    )
                    ref_buffer.set_plan(q_seq, v_seq, ddq_seq, mpc_period)
                    # 底层 IK 跟踪 MPC 的第一步参考。
                    ik.set_mpc_reference(q_seq[1], v_seq[1])
                except Exception as exc:
                    mpc_fail_count += 1
                    if mpc_fail_count % 25 == 1:
                        print(f"MPC solver warning: {exc}")

            # ---- 底层 IK/WBC @ 200 Hz ----
            if step_count % control_decimation == 0:
                try:
                    q_ik, qd_ik, _ = ik.step(q)
                    controller.set_joint_reference(q_ik, qd_ik)
                except Exception as exc:
                    ik_fail_count += 1
                    if ik_fail_count % 100 == 1:
                        print(f"IK solver warning: {exc}")

                try:
                    tau, ddq, info = controller.solve(q, v)
                    if np.all(np.isfinite(tau)) and np.all(np.isfinite(ddq)):
                        last_tau = tau
                        last_f = info.get("f", np.zeros((controller.nc, 3)))
                        last_base_cmd = (
                            v[:pin_robot.base_nv]
                            + ddq[:pin_robot.base_nv] * control_dt
                        )
                        last_base_cmd = np.clip(
                            last_base_cmd,
                            -pin_robot.base_velocity_limit,
                            pin_robot.base_velocity_limit,
                        )
                    else:
                        tau = np.zeros(pin_robot.nv)
                        last_tau = tau
                        last_base_cmd = np.zeros(pin_robot.base_nv)
                        wbc_fail_count += 1
                except Exception as exc:
                    tau = np.zeros(pin_robot.nv)
                    last_tau = tau
                    last_base_cmd = np.zeros(pin_robot.base_nv)
                    wbc_fail_count += 1
                    if wbc_fail_count % 100 == 1:
                        print(f"WBC solver warning: {exc}")
            else:
                tau = last_tau

            # 底盘速度写入平面关节，上半身力矩写入执行器。
            data.qvel[base_dofadr] = last_base_cmd
            for i, aid in enumerate(actuator_ids):
                if aid >= 0:
                    data.ctrl[aid] = float(tau[i])

            mujoco.mj_step(model, data)
            viewer.sync()
            step_count += 1

            elapsed = time.perf_counter() - loop_start
            remaining = sim_dt - elapsed
            if remaining > 0:
                time.sleep(remaining)

            if step_count % 1000 == 0:
                base_pos = data.xpos[base_body_id]
                base_yaw = _wrap_angle(data.qpos[base_qposadr[2]])
                com_xy = info.get("com_xy")
                com_xy = [float("nan")] * 2 if com_xy is None else com_xy
                print(
                    f"t={data.time:7.3f}s | "
                    f"base=({base_pos[0]:+.3f},{base_pos[1]:+.3f},{base_yaw:+.2f}) | "
                    f"base_cmd=({last_base_cmd[0]:+.3f},{last_base_cmd[1]:+.3f},"
                    f"{last_base_cmd[2]:+.3f}) | "
                    f"ee_err={info.get('ee_error', float('nan')):.4f} m | "
                    f"drag={int(drag_active)} | "
                    f"mpc={mpc_info.get('solve_time_ms', float('nan')):.1f} ms | "
                    f"lock=(w:{int(bool(info.get('waist_locked')))},"
                    f"b:{int(bool(info.get('base_locked')))}) | "
                    f"mu_use={info.get('friction_usage', float('nan')):.2f} | "
                    f"com=({com_xy[0]:+.3f},{com_xy[1]:+.3f}) | "
                    f"wbc={info.get('solve_time_ms', float('nan')):.2f} ms | "
                    f"fail(ik={ik_fail_count},wbc={wbc_fail_count},"
                    f"mpc={mpc_fail_count})"
                )


if __name__ == "__main__":
    main()
