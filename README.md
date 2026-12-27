# GENTO LUNA 复合刚体全身 MPC + WBC 控制框架

本项目是面向 GENTO LUNA 轮式人形机器人的 MuJoCo + Pinocchio + OSQP 研究原型。控制侧把 **3 DoF 平面浮动底盘**与 **26 DoF 上半身**放进同一套复合刚体动力学模型，共 **29 DoF**，形成如下控制链路：

```text
人手拖拽 mocap / DualArmEEInterface 路径规划器
                    │
                    ▼
拖拽层 @ 1 kHz
  DragLayer = GMMO + AdmittanceFilter + DragModeManager
                    │ x_drag
                    ▼
Whole-body MPC @ 25 Hz（监督层）
  horizon=6, dt=0.04 s, 单次线性化 SQP/RTI
                    │ q_seq / v_seq / ddq_seq
                    ▼
WholeBodyIK @ 200 Hz（速度级 QP）
                    │ q_ik / qd_ik
                    ▼
WholeBodyQP (WBC) @ 200 Hz（逆动力学 QP）
                    │
        ┌───────────┴────────────┐
        ▼                        ▼
26 个上半身力矩 -> data.ctrl   3 个底盘速度 -> data.qvel
        └───────────┬────────────┘
                    ▼
             MuJoCo @ 1 kHz
```

项目当前包含以下能力：

- 29 DoF 复合刚体全阶动力学，底盘与上半身在同一逆动力学 QP 中求解。
- 四轮支撑点接触与库仑摩擦锥约束，WBC/MPC 输出底盘加速度和接触力。
- “手臂 → 腰+手臂 → 腰+手臂+底盘”三层可达性评估，判据为几何包络加预测质心投影。
- 拖拽柔顺层：广义动量扰动观测器 GMMO、导纳滤波和拖拽模式状态机。
- 全身 MPC 监督层：有限时域、全阶动力学线性化、RTI 单次 SQP、OSQP。
- 速度级双臂 + 腰部的全身 IK 与逆动力学 WBC，支持双臂笛卡尔目标接口。
- MuJoCo 交互窗口：mocap 拖拽、坐标拾取、桌面物体抓取与右键拖拽、多相机切换。
- 桌面抓取分层流程：点击物体后先判断右肩到目标的距离，过远时先移动底盘，停稳后再动腰和右臂。

## 1. 技术架构

### 1.1 控制频率与数据流

| 层级 | 主要类 / 文件 | 运行周期 | 输入 | 输出 |
| --- | --- | --- | --- | --- |
| 物理仿真 | MuJoCo | 1 ms / 1 kHz | `data.ctrl`、底盘 `data.qvel` | `qpos`、`qvel`、接触状态、渲染 |
| 拖拽层 | `wbc.drag_layer.DragLayer` | 每个仿真步 / 1 kHz（`main.py`） | `q, v`、上一步 `tau, f`、mocap 目标、`dt` | `DragState(x_drag, active, f_h, ...)` |
| 全身 MPC | `wbc.mpc.WholeBodyMPC` | 每 40 步 / 25 Hz | `q0, v0`、左右 TCP 目标、可选 `base_ref` | `q_seq, v_seq, ddq_seq, info` |
| 全身 IK | `wbc.ik.WholeBodyIK` | 每 5 步 / 200 Hz | `q, v`、笛卡尔目标、MPC 参考 | `q_ik, qd_ik, info` |
| 全身 WBC | `wbc.controller.WholeBodyQP` | 每 5 步 / 200 Hz | `q, v`、目标、IK 参考、拖拽模式 | `tau, ddq, info`（含 4 路接触力 `f`） |

默认参数：

- 仿真步长 `sim_dt = 0.001 s`。
- MPC：`horizon = 6`、`dt = 0.04 s`，预测时域 `0.24 s`；OSQP 时间上限 `20 ms`。
- IK：控制周期 `dt = 0.005 s`，OSQP 时间上限 `4 ms`。
- WBC：控制周期 `dt = 0.005 s`；满约束层 OSQP 时间上限 `4 ms`，回退层 `20 ms`。

### 1.2 当前主循环的实际接线

阅读代码时需要注意以下实现事实：

1. `main.py` 每个 1 ms 仿真步推进左右 `DragLayer`，每 40 步求解一次 `WholeBodyMPC`，每 5 步求解一次 `WholeBodyIK` 和 `WholeBodyQP`。
2. MPC 只做监督参考：主循环把首步参考 `q_seq[1], v_seq[1]` 传给 `WholeBodyIK.set_mpc_reference(...)`，WBC 不直接使用 MPC 的 `ddq_seq`；WBC 通过 `set_joint_reference(q_ik, qd_ik)` 跟踪 IK 输出。
3. `ReferenceBuffer` 已在 `main.py` 和 `manipulation_demo.py` 中创建并写入规划结果，但当前主循环没有从 buffer 采样，而是直接取 `q_seq[1], v_seq[1]`。
4. `main.py` 中底盘速度命令由 WBC 的解计算：`v_base + ddq_base * control_dt`，再裁剪到 `[0.6, 0.6, 0.5]`，写入 MuJoCo 三个底盘关节的 `qvel`；`manipulation_demo.py` 的显式底盘接近阶段使用状态机给出的限加速度速度参考。
5. 底盘三个自由度没有 MuJoCo 执行器；26 个 `motor_<joint_name>` 只驱动上半身。
6. `wbc/chassis.py` 中的 `ChassisController` 是旧版松耦合底盘外环，当前 `main.py` 和 `manipulation_demo.py` 均未调用，保留作兼容接口。
7. `manipulation_demo.py` 通过 `pin_robot.set_base_motion_enabled(False)` 关闭自动解锁底盘，改由 `RightArmReachController` 显式判断并执行接近：初始底盘站位为 `(-0.45, 0, 0)`；左键点击后若右肩到目标夹持点超过单臂舒适可达范围，先进入 `base_approach` 只移动底盘，腰、头、双臂和夹爪保持当前构型；底盘停稳后再进入 `pre_reach -> reach -> close -> lift -> hold`。

## 2. 模型、场景与接触建模

### 2.1 复合刚体模型：29 DoF

`PinocchioRobot` 载入 `models/source/gento_luna.urdf` 时会构造两个 Pinocchio 模型：

1. **完整复合模型 `robot.model`**：把 8 个 wheel joint 改为固定关节，并在 `base_Link` 上方插入 3 个无质量平面关节 `base_slide_x`、`base_slide_y`、`base_yaw`，得到 `nq = nv = 29`。
2. **固定底座模型 `robot.com_model`**：只焊接轮子，不插入底盘平面关节，共 26 个上半身自由度，用于在底盘坐标系中计算质心及其雅可比。

完整模型的自由度分配如下：

| 部分 | DoF 数 | 关节 |
| --- | ---: | --- |
| 平面底盘 | 3 | `base_slide_x`、`base_slide_y`、`base_yaw` |
| 腰部 / 躯干 | 6 | `Gento Luna_Leg_J1_Joint` … `Gento Luna_Leg_J6_Joint` |
| 头部 | 2 | `Head_J1_Joint`、`Head_J2_Joint` |
| 左臂 | 7 | `Joint1_L` … `Joint7_L` |
| 右臂 | 7 | `Joint1_R` … `Joint7_R` |
| 左夹爪 | 2 | `Arm_L10_Joint`、`Arm_L11_Joint`（prismatic） |
| 右夹爪 | 2 | `Arm_R10_Joint`、`Arm_R11_Joint`（prismatic） |
| **总计** | **29** | 3 底盘 + 26 上半身 |

坐标与接口约定：

- 底盘前三个自由度是**世界系**的 `x / y / yaw`。
- 末端任务帧为 `TCP_Link_L`、`TCP_Link_R`，Pinocchio 中键名为 `left_ee`、`right_ee`。
- MuJoCo 中的目标球为绿色 `left_target` 和蓝色 `right_target`；当前场景没有黄色 `chassis_target`。
- 关节力矩上限、位置限位和阻尼来自 URDF；默认姿态 `q_ref` 是双臂自然下垂构型。
- MuJoCo 执行器为 26 个 `motor_<joint_name>`；底盘由主循环直接写 `qvel`。

### 2.2 场景资产

默认场景为 `models/mjcf/luna_molmospaces_scene.xml`，它通过 `<include>` 加载机器人本体 `models/mjcf/luna_robot.xml`。`models/mjcf/wbc_mobile.xml` 是最简裸地面场景。

默认室内场景包含：

- 6 m × 6 m 地面与四面墙。
- 桌子：`table_top` 中心 `(0.8, 0, 0.72)`，半尺寸 `(0.35, 0.65, 0.03)`，桌面上表面高度 `0.75 m`。
- 四个带自由关节的桌面物体：`obj_cube_red`、`obj_cube_blue`、`obj_ball`、`obj_cup`。
- 三个机器人自带相机：`waist_depth_cam`、`wrist_cam_r`、`wrist_cam_l`。
- 两个 mocap 目标球：`left_target`、`right_target`。

### 2.3 接触与摩擦锥

MuJoCo 仿真侧与 QP/MPC 优化侧使用不同但对应的接触模型。

**MuJoCo 侧（完整椭圆摩擦锥）：**

- `<option cone="elliptic" noslip_iterations="10" noslip_tolerance="1e-6"/>`。
- 四个外轮 `front_left_wheel`、`front_right_wheel`、`rear_left_wheel`、`rear_right_wheel` 保留轮地接触：`contype="1" conaffinity="1" condim="4" friction="0.8 0.05 0.01"`。
- 右夹爪两个指垫保留接触：`right_finger_pad_r10`、`right_finger_pad_r11`，`condim="4" friction="1.2 0.6 0.05"`；左夹爪当前没有配置额外碰撞指垫。
- 机器人其余 geom 关闭接触（`contype="0" conaffinity="0"`），桌面物体和结构由场景中的动态/结构 geom 参与碰撞。

**WBC / MPC 侧（8 面线性化摩擦锥）：**

- 4 个轮地接触点位于底盘系 `(±0.229, ±0.217)`，共 4 组三维接触力。
- `FRICTION_MU = 0.8`，`FRICTION_FACETS = 8`。
- 每个接触点施加 `f_z >= 0` 和 8 个半平面约束：

```text
n_k · (f_x, f_y) <= mu * f_z,  k = 0 ... 7
```

- 四路法向力满足总重平衡：

```text
sum_i f_{z,i} = m_total * g
```

底盘在模型中被处理为理想速度驱动的平面平台：底盘三个广义自由度没有执行器力矩（QP 中强制 `tau_base = 0`），平面加速度由四个轮地接触力经接触雅可比产生。当前没有单独建模轮子转动动力学，也没有额外施加四轮纯滚动无滑移等式；滚动约束通过接触雅可比、库仑摩擦锥和底盘速度上限表达，避免对 3 DoF 平面底盘造成过约束。

## 3. 分层控制逻辑

### 3.1 可达性评估层

`PinocchioRobot.evaluate_reachability(...)` 返回三层可达性状态：

| 层级 | 判据 | 腰 | 底盘 |
| --- | --- | --- | --- |
| 1. 手臂单独可达 | 左右目标均在各自肩部球面 `arm_reach * margin` 内 | 锁定 | 锁定 |
| 2. 腰+手臂可达 | 目标在 `upper_body_reach * margin` 内，且预测质心投影在支撑域内 | 解锁 | 锁定 |
| 3. 腰+手臂均不可达 | 不满足层级 2；若允许底盘运动则进入全身模式 | 解锁 | 解锁 |

`upper_body_reachable(...)` 的具体判据是“几何包络 + 预测质心”：

1. **几何包络**：左右目标必须位于以底盘原点为球心、半径 `upper_body_reach * margin` 的球内。
2. **预测质心**：使用阻尼最小二乘迭代，仅驱动腰部和双臂关节朝左右目标伸出，预测该构型下底盘坐标系中的质心投影。`com_model` 提供固定底座下的质心计算，底盘三个自由度不改变该投影，因此投影只随 26 个上半身关节变化。
3. **支撑域检查**：预测质心的 `x/y` 投影必须落在支撑矩形 `com_bound_x / com_bound_y` 按 `margin` 收缩后的范围内；默认矩形为 `x ∈ [-0.16, 0.19]`、`y ∈ [-0.15, 0.15]`。

滞回与速度门控参数位于 `wbc/controller.py`：

- 锁定阈值 `ARM_REACH_LOCK_MARGIN = 0.90`。
- 解锁阈值 `ARM_REACH_UNLOCK_MARGIN = 0.95`。
- 腰重锁速度阈值 `WAIST_RELOCK_SPEED = 0.25 rad/s`。
- 底盘重锁线速度 `BASE_RELOCK_LINEAR_SPEED = 0.03 m/s`、角速度 `BASE_RELOCK_YAW_SPEED = 0.05 rad/s`。
- `PinocchioRobot.set_base_motion_enabled(False)` 可禁止自动解锁底盘。
- `manipulation_demo.py` 在关闭自动解锁后，使用右肩到目标夹持点的距离与 `0.85 * arm_reach` 比较；距离过远且底盘尚未到达桌沿前安全站位时，显式进入 `base_approach`，由底盘层独占移动，上半身全部锁定。
- 已锁定或已解锁状态下，若速度仍高于重锁阈值，会先通过控制任务软制动，避免在高速状态下刚性切换产生冲击。

### 3.2 拖拽柔顺层

`wbc/drag_layer.py` 中每侧 TCP 使用一个独立的 `DragLayer`，由三部分组成：

1. **`GeneralizedMomentumObserver`（GMMO）**
   - 基于浮动基座全阶动力学计算广义动量 `p = M(q) v`。
   - 当前实现：

   ```text
   p_hat_dot = tau_cmd + Jc^T f_cmd + C^T v - g + r
   r         += ki * (p - p_hat) * dt
   ```

   - 残差 `r` 写入 `DragState.gmmo_residual` 供观测和调试。

2. **`AdmittanceFilter`（导纳滤波）**
   - 二阶导纳模型：

   ```text
   M_d * x_ddot + B_d * x_dot = F_h
   ```

   - 采用半隐式欧拉积分，带最大速度限制和低速冻结。

3. **`DragModeManager`（模式管理）**
   - 模式：`0 = IDLE`、`1 = DRAGGING`、`2 = HOLDING`。
   - 根据目标速度和力的大小及持续时间判断触发/退出。默认阈值为：`trigger_velocity = 0.06`、`trigger_force = 1.5`、`trigger_time = 0.03 s`；`exit_velocity = 0.02`、`exit_force = 0.5`、`exit_time = 0.15 s`。
   - `IDLE` 或 `HOLDING` 在持续超过触发阈值后重新进入 `DRAGGING`。进入 `HOLDING` 后主循环继续跟踪 `x_drag`；状态机本身不做硬冻结，目标停下后 `f_h` 经低通衰减，`AdmittanceFilter` 在低速低力条件下把速度钳零。

**当前交互实现说明：**

- 任务空间外力当前由 mocap 目标速度代理：

  ```text
  f_h = w_virtual * virtual_gain * target_velocity
  ```

- 构造器中的 `w_gmmo` 已保留，但当前尚未把 GMMO 残差映射并融合进任务空间 `f_h`。
- `main.py` 在拖拽/保持阶段跟踪 `x_drag`，空闲时直接跟踪 mocap 原始目标。
- 左右臂可独立设置柔顺模式：被拖一侧降低末端刚度，另一侧保持高刚度目标，减少相互牵动。
- 当 `DualArmEEInterface.enabled = True` 时，末端目标由路径规划接口接管，主循环关闭拖拽柔顺模式。

### 3.3 Whole-body MPC 监督层

`wbc.mpc.WholeBodyMPC` 在 `N = 6`、`dt = 0.04 s` 的有限时域上求解整条轨迹。优化变量包含每个时域的 `ddq_k`、接触力 `f_k`、状态 `q_k`、`v_k`。

目标函数：

```text
min  sum_k [ w_ee   * ||x_ee(q_k) - x_ee_target||^2
           + w_base * ||q_base,k - base_ref||^2
           + w_reg  * ||ddq_k||^2
           + w_f    * ||f_k||^2 ]
```

- `x_ee` 为左右 TCP 的位置；MPC 代价只包含末端位置项，末端姿态由 IK/WBC 跟踪。
- `q_base = [x, y, yaw]`；`w_base` 是很小的非零权重，使底盘只在确有必要时移动。
- 默认权重：`w_ee = 1.0`、`w_base = 0.02`、`w_reg = 1e-3`、`w_f = 1e-4`。

约束：

1. 初始状态：`q_0 = q0`，`v_0 = v0`。
2. 离散传播：`v_{k+1} = v_k + dt * ddq_k`，`q_{k+1} = q_k + dt * v_k + 0.5 * dt^2 * ddq_k`。
3. 全阶动力学线性化：

   ```text
   tau_k = M(q0) * ddq_k + h(q0, v0) + D * v_k - Jc^T * f_k
   ```

   上半身任务 `tau_k` 保持在 URDF 力矩限位内，底盘三行强制 `tau_base = 0`。
4. 速度限制：上半身关节 `±2.0`，底盘 `[±0.6, ±0.6, ±0.5]`。
5. 接触约束：`f_z >= 0`、`sum f_z = m g`、每个接触点 8 面线性化摩擦锥。

实现细节：

- 每个 MPC 周期围绕当前 `(q0, v0)` 做一次线性化，相当于 RTI 的一次 SQP 迭代。
- OSQP 使用上一周期解做 warm start。
- MPC 内部**没有显式质心硬约束**；质心稳定硬约束由 `WholeBodyIK` 和 `WholeBodyQP` 承担。
- 求解失败时返回保持当前状态的轨迹，并置 `info["failed"] = True`。
- 当前主循环只把 MPC 首步 `q_seq[1], v_seq[1]` 交给 IK，作为全身模式的参考。

### 3.4 Whole-body 速度级 IK

`wbc.ik.WholeBodyIK` 以 29 维关节速度 `qd` 为决策变量：

```text
min   sum_k w_k * ||J_k qd - v_des_k||^2 + w_reg * ||qd||^2
s.t.  q_min[3:] <= q[3:] + qd[3:] * dt <= q_max[3:]
      -v_limit <= qd[3:] <= v_limit
      -base_velocity_limit <= qd[:3] <= base_velocity_limit
      com_min <= com + J_com * qd * h <= com_max
```

- 左右 TCP 的位置和姿态分别通过雅可比映射为期望速度，权重最高。
- 头部、夹爪和躯干有独立姿态保持权重；腰解锁时躯干权重较弱，使腰部参与够取；腰锁定或重锁阶段使用更强的保持/阻尼项。
- 手臂关节限位回避任务通过 TCP 任务的零空间实现，减少冗余自由度顶到限位。
- 关节位置限位只对 26 个上半身关节施加一阶近似约束；底盘 3 个平面自由度没有世界系位置限位，只受速度上限 `[0.6, 0.6, 0.5]` 约束。
- 底盘锁定时把底盘三列从 Cartesian 任务中清零；底盘已接近可达但仍在滑行时也先排除底盘列。
- MPC 关节参考任务只在底盘解锁后的全身模式下生效；底盘锁定时忽略 25 Hz 参考阶跃，避免初始构型抖动。
- 底盘速度上限不回退，始终为 `[0.6, 0.6, 0.5]`。
- OSQP 使用固定稀疏模式与 warm start，时间上限 `4 ms`。

### 3.5 Whole-body WBC 逆动力学 QP

`wbc.controller.WholeBodyQP` 的决策变量为：

```text
z = [ddq (29), tau (29), f (4 * 3)]
    总维度 = 29 + 29 + 12 = 70
```

动力学等式：

```text
M(q) ddq + h(q, v) + D v = tau + Jc^T f
```

- `M` 为复合模型质量矩阵，`h` 为 Pinocchio 非线性项，`D` 为 URDF 关节粘性阻尼对角阵。
- 底盘三行 `tau[:3] = 0`，底盘加速度由四个轮地接触力产生。
- `Jc` 是四个支撑接触点到底盘三个平面自由度的接触雅可比。

代价项包括：

- 左右 TCP 的 6D 位置/姿态任务。
- 头部和夹爪姿态任务；夹爪有独立的高增益开合任务。
- 腰身姿态任务：解锁时弱保持，允许腰部配合手臂转动；锁定时强保持在锁定构型。
- 手臂关节限位零空间任务。
- 拖拽柔顺模式下按左右臂分别降低末端任务增益和权重。
- IK 关节参考 `q_des / qd_des` 跟踪任务。
- 底盘锁定、重锁和速度参考任务。
- `ddq`、关节力矩 `tau`、接触力 `f` 的正则化。

硬约束包括：

- 完整动力学等式与关节力矩上限。
- 一阶积分后的关节速度限制和底盘速度限制。
- 底盘坐标系下预测质心投影落在支撑矩形内。
- 每个接触点 `f_z >= 0`、总法向力等于总重、8 面库仑摩擦锥。

WBC 具有四级回退链，避免偶发不可行直接导致力矩清零：

| 层级 | 关节速度上限 | 质心约束 | 摩擦锥 | 说明 |
| --- | ---: | --- | --- | --- |
| `full` | 2.0 | 保留 | 保留 | 默认完整约束 |
| `relaxed` | 5.0 | 保留 | 保留 | 放宽关节速度 |
| `novel` | 移除 | 保留 | 保留 | 去掉速度限位 |
| `minimal` | 移除 | 移除 | 移除 | 仅保留动力学与力矩限位 |

`solve(q, v)` 返回：

```python
tau, ddq, info = controller.solve(q, v)
```

其中 `tau` 为 29 维广义力矩（前 3 维为 0），`ddq` 为 29 维加速度，`info["f"]` 为 `(4, 3)` 的轮地接触力。主循环用 `tau[3:]` 写 26 个上半身执行器，用底盘 `ddq[:3]` 积分得到底盘速度命令。

## 4. 模块与文件职责

| 路径 | 职责 |
| --- | --- |
| `wbc/controller.py` | `PinocchioRobot` 复合模型、可达性层、`WholeBodyQP` 逆动力学 WBC |
| `wbc/ik.py` | `WholeBodyIK` 速度级全身 IK |
| `wbc/mpc.py` | `WholeBodyMPC` 监督层与 `ReferenceBuffer` |
| `wbc/drag_layer.py` | GMMO、导纳滤波、拖拽模式管理与 `DragLayer` |
| `wbc/ee_interface.py` | `DualArmEEInterface` 双臂笛卡尔目标与夹爪接口 |
| `wbc/chassis.py` | 旧版独立底盘外环 `ChassisController`（兼容接口，未接入主循环） |
| `main.py` | 主仿真循环：mocap 拖拽、拖拽层、MPC、IK/WBC、MuJoCo 写回 |
| `manipulation_demo.py` | 双臂路径规划演示、右臂点击抓取、相机切换、桌面物体交互 |
| `interactive_viewer.py` | 自定义 GLFW MuJoCo 视图：相机、mocap 拖拽、坐标拾取、桌面物体交互 |
| `models/mjcf/luna_molmospaces_scene.xml` | 默认室内场景 |
| `models/mjcf/luna_robot.xml` | 机器人本体、执行器、相机与 mocap 目标 |
| `models/mjcf/wbc_mobile.xml` | 最简裸地面场景 |
| `models/source/gento_luna.urdf` | Pinocchio 与 MJCF 生成使用的源 URDF |
| `config/wbc.yaml` | 参数参考说明，当前没有 Python 代码读取 |
| `scripts/generate_mjcf.py` | URDF → MJCF 生成脚本 |
| `scripts/demo_ik.py` | 无头速度级 IK 示例 |
| `scripts/view_luna_env.py` | 只预览 Luna 与室内环境，不加载控制链 |
| `scripts/view_mjcf.py` | 用执行器滑块预览生成的 MJCF |
| `00_robot_body_viz.py` | 直接从 URDF 生成并预览可视化模型 |

## 5. Python 调用接口

以下接口均从项目根目录导入，依赖 `mujoco`、`pinocchio`、`numpy`、`scipy`、`osqp`。

### 5.1 `PinocchioRobot`

```python
from pathlib import Path
from wbc.controller import (
    BASE_JOINT_NAMES,
    PinocchioRobot,
    WholeBodyQP,
    quat_wxyz_to_rotation,
)

robot = PinocchioRobot(
    Path("models/source/gento_luna.urdf"),
    default_effort=80.0,
)
```

常用属性：

```python
robot.nq, robot.nv          # 29, 29
robot.base_nv               # 3
robot.base_qpos_idx         # array([0, 1, 2])
robot.base_velocity_limit   # [0.6, 0.6, 0.5]
robot.q_min, robot.q_max    # 29 维关节位置限位
robot.effort                # 29 维力矩上限，底盘为 0
robot.damping               # 29 维关节粘性阻尼
robot.total_mass            # 整车总质量
robot.q_ref                 # 默认自然下垂姿态
robot.frame_ids             # {"left_ee": ..., "right_ee": ...}
robot.arm_reach             # 左右单臂最大可达半径
robot.upper_body_reach      # 上半身整体可达半径
robot.allow_base_motion     # 是否允许自动解锁底盘
```

主要方法：

```python
robot.update(q, v)

robot.set_base_motion_enabled(True)
base_ok = robot.allow_base_motion

com_rel, J_com_rel, a_bias_rel, v_com_rel = robot.base_frame_com(q, v)

arm_ok = robot.targets_arm_reachable(
    left_target, right_target, margin=1.0
)

upper_ok = robot.upper_body_reachable(
    q, left_target, right_target,
    margin=1.0,
    com_bound_x=(-0.16, 0.19),
    com_bound_y=(-0.15, 0.15),
)

pred_com = robot.predicted_upper_body_com(
    q, left_target, right_target,
    max_iter=40, tol=1e-3, step_scale=0.4, damping=1e-3,
)

reach = robot.evaluate_reachability(
    q, left_target, right_target,
    waist_locked_prev=False,
    base_locked_prev=False,
    com_bound_x=(-0.16, 0.19),
    com_bound_y=(-0.15, 0.15),
    v=v,
)

# 兼容旧接口，返回 (waist_locked, base_locked)
waist_locked, base_locked = robot.reachability_layer(
    q, left_target, right_target,
    waist_locked_prev=False,
    base_locked_prev=False,
    com_bound_x=(-0.16, 0.19),
    com_bound_y=(-0.15, 0.15),
    v=v,
)
```

`evaluate_reachability()` 返回字典字段：

```text
arm_ok, upper_body_ok,
waist_locked, base_locked,
base_relock_pending, waist_relock_pending,
torso_speed, base_lin_speed, base_yaw_speed
```

### 5.2 `WholeBodyQP`（WBC）

```python
controller = WholeBodyQP(
    robot,
    com_bound_x=(-0.16, 0.19),
    com_bound_y=(-0.15, 0.15),
    com_horizon=0.15,
    velocity_limit=2.0,
    dt=0.005,
    mu=0.8,
    friction_facets=8,
    contact_points=None,
)
```

接口方法：

```python
controller.set_cartesian_targets(
    left_pos, left_quat_wxyz,
    right_pos, right_quat_wxyz,
)
controller.update_targets_from_mocap(...)  # 与上者等价的别名

controller.set_drag_mode(left_active=True, right_active=False)
controller.set_drag_mode(False)  # 左右同时设置

controller.set_base_velocity_reference([vx, vy, omega])
controller.set_base_velocity_reference(None)  # 关闭底盘速度参考

controller.set_joint_reference(q_des, qd_des=None)
controller.set_gripper_targets(left_opening=0.0, right_opening=None)

tau, ddq, info = controller.solve(q, v)
```

约定：

- 位置单位为米，使用世界系；四元数顺序为 `(w, x, y, z)`。
- 拖拽模式支持左右臂分别开启；传一个布尔值时同时设置左右两侧。
- 夹爪开合量范围 `[0, 1]`，`0 = 全开`、`1 = 全闭`。
- `tau` 和 `ddq` 均为 29 维；`tau[:3]` 恒为 0。

`info` 字段：

```text
ee_error, solve_time_ms, status, com_xy, pred_com_xy,
relaxed, tier,
waist_locked, base_locked,
base_relock_pending, waist_relock_pending,
friction_usage, f_total_xy, f_normal_sum, f
```

- `tier` 为 `full / relaxed / novel / minimal`。
- `pred_com_xy` 在没有质心约束的 `minimal` 层为 `None`。
- `friction_usage` 为摩擦锥利用率，接近 1 表示接近打滑边界；`minimal` 层为 `None`。
- `f` 形状为 `(4, 3)`。

### 5.3 `WholeBodyIK`

```python
from wbc.ik import WholeBodyIK

ik = WholeBodyIK(
    robot,
    velocity_limit=2.0,
    com_bound_x=(-0.16, 0.19),
    com_bound_y=(-0.15, 0.15),
    com_horizon=0.15,
    dt=0.005,
)
```

接口方法：

```python
ik.set_cartesian_targets(
    left_pos, left_quat_wxyz,
    right_pos, right_quat_wxyz,
)
ik.update_targets_from_mocap(...)  # 等价别名

ik.set_gripper_targets(left_opening=0.0, right_opening=None)
ik.set_drag_mode(left_active=True, right_active=False)
ik.set_base_velocity_reference([vx, vy, omega])
ik.set_mpc_reference(q_ref, qd_ref=None)

qd, info = ik.solve(q, v=None)
q_next, qd, info = ik.step(q, v=None)
```

`info` 字段：

```text
ee_error, solve_time_ms, status, com_xy,
waist_locked, base_locked,
base_relock_pending, waist_relock_pending
```

### 5.4 `WholeBodyMPC` 与 `ReferenceBuffer`

```python
from wbc.mpc import ReferenceBuffer, WholeBodyMPC

mpc = WholeBodyMPC(
    robot,
    horizon=6,
    dt=0.04,
    w_ee=1.0,
    w_base=0.02,
    w_reg=1e-3,
    w_f=1e-4,
    mu=0.8,
    friction_facets=8,
    contact_points=None,
)

q_seq, v_seq, ddq_seq, info = mpc.solve(
    q0,
    v0,
    left_target,
    right_target,
    base_ref=None,  # None 时使用 q0[:3]
)
```

返回值：

- `q_seq`：`(N + 1, 29)`。
- `v_seq`：`(N + 1, 29)`。
- `ddq_seq`：`(N, 29)`。
- `info`：`solve_time_ms`、`status`、`failed`。

参考缓冲接口：

```python
buffer = ReferenceBuffer(robot.nv)

buffer.set_plan(q_seq, v_seq, ddq_seq, period=0.04)
q, v, ddq = buffer.sample(t)   # t 在 [0, period] 内线性插值
q, v, ddq = buffer.latest()
```

当前主循环会写 buffer，但底层 IK 实际使用 `q_seq[1], v_seq[1]`。

### 5.5 拖拽层及组件

```python
from wbc.drag_layer import (
    AdmittanceFilter,
    DragLayer,
    DragModeManager,
    DragState,
    GeneralizedMomentumObserver,
)

drag_left = DragLayer(
    robot,
    dim=3,
    virtual_gain=40.0,
    mass=3.0,
    damping=60.0,
    w_gmmo=0.0,
    w_virtual=1.0,
)
drag_right = DragLayer(
    robot,
    dim=3,
    virtual_gain=40.0,
    mass=3.0,
    damping=60.0,
    w_gmmo=0.0,
    w_virtual=1.0,
)

drag_left.reset({"left_ee": left_target})
drag_right.reset({"right_ee": right_target})

left_state = drag_left.step(
    q, v,
    tau_cmd, f_cmd,
    left_target,
    frame_name="left_ee",
    dt=0.001,
)
right_state = drag_right.step(
    q, v,
    tau_cmd, f_cmd,
    right_target,
    frame_name="right_ee",
    dt=0.001,
)
```

每个 `DragLayer` 实例只维护单侧 3 维导纳状态，因此左右两侧需要分别创建实例；若省略 `reset()`，首次 `step()` 会用传入的 `target_position` 自动初始化。`step()` 的 `frame_name` 是为调用约定保留的接口参数，当前实现内部没有用它计算任务空间力；当前任务空间外力由 mocap 目标速度生成，GMMO 残差仍以广义力空间保存在 `gmmo_residual` 中。

`DragState` 字段：

```text
active, mode, x_drag, xd_drag, f_h, gmmo_residual
```

`mode` 常量：

```text
DragModeManager.IDLE     = 0
DragModeManager.DRAGGING = 1
DragModeManager.HOLDING  = 2
```

各组件也可单独调用：

```python
gmmo = GeneralizedMomentumObserver(robot, ki=60.0, contact_points=None)
gmmo.reset(q=None, v=None)
r = gmmo.step(q, v, tau_cmd, f_cmd, dt)

admittance = AdmittanceFilter(
    dim=3, mass=3.0, damping=60.0,
    max_speed=1.2, velocity_hold=1e-3,
)
admittance.reset(x)
x_drag, xd_drag = admittance.step(f_h, dt)

manager = DragModeManager(
    trigger_velocity=0.06,
    exit_velocity=0.02,
    trigger_force=1.5,
    exit_force=0.5,
    trigger_time=0.03,
    exit_time=0.15,
)
mode = manager.step(target_velocity, force, dt)
```

### 5.6 `DualArmEEInterface`

路径规划器主要使用这个接口，不需要直接操作底层 QP：

```python
from wbc.ee_interface import DualArmEEInterface

ee = DualArmEEInterface(robot, controller, ik)
```

读取当前 TCP 位姿（调用前应先 `robot.update(q, v)`）：

```python
pos, quat_wxyz = ee.get_pose("left")
pos, quat_wxyz = ee.get_pose("right")
```

设置目标（所有设置方法都返回 `self`，支持链式调用）：

```python
ee.set_pose(side, position, quaternion_wxyz)
ee.set_position(side, position)
ee.set_orientation(side, quaternion_wxyz)

ee.set_both(
    left_position, left_quat_wxyz,
    right_position, right_quat_wxyz,
)
ee.set_both_positions(left_position, right_position)

ee.set_gripper(side, opening)
ee.set_grippers(left_opening, right_opening=None)
ee.open_grippers()
ee.close_grippers()

ee.apply_grippers()  # 不依赖 enabled，立刻下发夹爪参考
ee.enable()          # 接管末端目标
ee.disable()         # 交还 mocap/拖拽目标
ee.apply()           # enabled=True 时把位姿和夹爪下发给 WBC 与 IK
```

- 接口默认 `enabled = False`。
- 位置单位为米，使用世界系；四元数顺序为 `(w, x, y, z)`，接口会自动归一化。
- 夹爪开合量范围 `[0, 1]`，`0 = 全开`、`1 = 全闭`。

### 5.7 `ChassisController`（兼容接口）

`wbc/chassis.py` 中的旧版独立底盘外环当前未被主循环调用，如需单独使用：

```python
from wbc.chassis import ChassisController

chassis = ChassisController(
    upper_body_reach=1.8,
    reach_margin=0.92,
    v_max=0.6,
    a_max=1.5,
    omega_max=0.5,
    alpha_max=1.0,
    kp_xy=1.2,
    kp_yaw=1.5,
    support_x=0.21,
    support_y=0.19,
    safety=0.7,
    gravity=9.81,
    dt=0.005,
    pos_deadzone=0.03,
    yaw_deadzone=0.05,
)

vx, vy, omega, active = chassis.step(
    base_pos, base_yaw, base_vel, base_yaw_rate,
    target_left_world, target_right_world, total_com_base,
)

vx, vy, omega, active = chassis.track_pose(
    base_pos, base_yaw, base_vel, base_yaw_rate,
    x_des, y_des, yaw_des, total_com_base,
)
```

### 5.8 `InteractiveViewer`

`interactive_viewer.py` 替代 `mujoco.viewer.launch_passive`，使用 GLFW 兼容性 OpenGL context，避免 `OpenGL ARB_framebuffer_object required` 错误，需要可用的 X11/Wayland/OpenGL 显示环境。

```python
from interactive_viewer import InteractiveViewer

viewer = InteractiveViewer(
    model,
    data,
    width=1280,
    height=720,
    title="MuJoCo WBC",
    enable_table_objects=False,
)

with InteractiveViewer(model, data, enable_table_objects=True) as viewer:
    while viewer.is_running():
        viewer.sync()
```

公开方法和属性：

```python
viewer.is_running()                 # bool
viewer.sync()                       # 轮询事件并渲染
viewer.close()                      # 关闭窗口
viewer.pop_key_events()             # list[int]，GLFW 键码
viewer.pop_table_pick_requests()    # list[dict]
viewer.is_dragging_table_object()   # bool
viewer.cam                          # mujoco.MjvCamera
```

`enable_table_objects=True` 时，左键点击自由关节物体生成如下请求：

```python
{
    "body_id": int,
    "name": str,
    "center": np.ndarray,      # 物体中心的世界坐标
    "hit": np.ndarray,         # 点击射线命中的表面点
    "half": np.ndarray,        # 物体包围盒半尺寸
    "geom_name": str | None,
}
```

### 5.9 演示脚本与状态映射工具

`main.py` 和 `manipulation_demo.py` 都提供以下状态映射函数：

```python
from main import build_mapping, mujoco_state_to_pin

mapping = build_mapping(model, robot)
qadr, dofadr, actuator_ids = mapping
q, v = mujoco_state_to_pin(data, mapping, robot.base_qpos_idx[2])
```

`manipulation_demo.py` 中的路径规划与抓取状态机：

```python
from manipulation_demo import (
    DualArmRaiseDemo,
    LinearMoveSegment,
    MotionSegment,
    PolylinePath,
    RightArmReachController,
    SimpleDualArmPlanner,
    TrapezoidProfile,
)

profile = TrapezoidProfile(distance, v_max, accel, t_start=0.0)
path = PolylinePath(waypoints)
planner = SimpleDualArmPlanner(
    left_waypoints, right_waypoints,
    v_max=0.15, accel=0.4,
)
segment = MotionSegment(
    left_waypoints, right_waypoints, t_start,
    gripper=0.0, hold=0.0, v_max=0.15, accel=0.4,
)
```

`RightArmReachController`：

```python
reach = RightArmReachController(
    model,
    data,
    idle_right_quat=right_quat0,
    robot=pin_robot,
    table_front_x=table_front_x,
)

started = reach.request_reach(
    t,
    request,
    actual_right_pos,
    q_base,
    current_left_target,
    actual_left_pos=actual_left_pos,
)
started = reach.request_pick(...)  # request_reach 的别名

reach.cancel_for_drag(t, actual_right_pos, idle_right_target)

left_target, right_target, grip_l, grip_r = reach.update(
    t, actual_right_pos, idle_left_target, idle_right_target
)

mpc_base_ref, base_v_ref = reach.update_base_reference(
    q_base,
    base_locked,
    dt,
    base_relock_pending=False,
    v_base=v_base,
)

# base_approach 或右键取消后的减速阶段均保持上身锁定
base_approach_active = reach.base_motion_active
ik.set_base_approach_mode(base_approach_active)
controller.set_base_approach_mode(base_approach_active)
```

### 5.10 最小接入示例

下面的片段展示在已有 MuJoCo `model/data` 的情况下，如何组织 25 Hz MPC + 200 Hz IK/WBC：

```python
import numpy as np

from wbc.controller import PinocchioRobot, WholeBodyQP
from wbc.ee_interface import DualArmEEInterface
from wbc.ik import WholeBodyIK
from wbc.mpc import ReferenceBuffer, WholeBodyMPC

robot = PinocchioRobot("models/source/gento_luna.urdf")
controller = WholeBodyQP(robot)
ik = WholeBodyIK(robot)
mpc = WholeBodyMPC(robot, horizon=6, dt=0.04)
reference_buffer = ReferenceBuffer(robot.nv)
ee = DualArmEEInterface(robot, controller, ik)

# 路径规划器接管末端目标时：
ee.enable()
ee.set_both(left_pos, left_quat_wxyz, right_pos, right_quat_wxyz)
ee.apply()

robot.update(q, v)
left_target = ee.position["left"]
right_target = ee.position["right"]

# 25 Hz：求解 MPC 监督参考
q_seq, v_seq, ddq_seq, mpc_info = mpc.solve(
    q, v, left_target, right_target
)
reference_buffer.set_plan(q_seq, v_seq, ddq_seq, period=0.04)
ik.set_mpc_reference(q_seq[1], v_seq[1])

# 200 Hz：速度级 IK -> 逆动力学 WBC
q_ik, qd_ik, ik_info = ik.step(q, v)
controller.set_joint_reference(q_ik, qd_ik)
tau, ddq, wbc_info = controller.solve(q, v)

# 写回 MuJoCo：上半身写 data.ctrl，底盘速度写 data.qvel
# 具体索引由 build_mapping(model, robot) 生成
```

## 6. 运行入口与交互

### 6.1 环境

当前验证环境为：

```text
/home/yun/Anaconda3/envs/isaaclab/bin/python
```

主要依赖见 `requirements.txt`：`mujoco`、`pin`（Pinocchio）、`numpy`、`scipy`、`osqp`、`PyYAML`。

### 6.2 主仿真：`main.py`

```bash
PYTHONPATH=/home/yun/Project/Robot/luna_wbc \
/home/yun/Anaconda3/envs/isaaclab/bin/python main.py
```

可选参数：

```text
--mjcf PATH     MuJoCo 场景文件，默认 models/mjcf/luna_molmospaces_scene.xml
```

交互：

- 左键拖动绿色 `left_target`、蓝色 `right_target` mocap 球，控制左右 TCP。
- `O`：双爪全开；`C`：双爪全闭。
- `Shift + 左键`：点击任意表面，终端打印世界坐标并显示标记。
- 空白处左键拖动旋转视角，右键拖动平移，滚轮缩放。
- `ESC` 或关闭窗口退出。

### 6.3 双臂演示：`manipulation_demo.py`

带窗口运行（省略 `--duration` 时持续运行）：

```bash
PYTHONPATH=/home/yun/Project/Robot/luna_wbc \
/home/yun/Anaconda3/envs/isaaclab/bin/python manipulation_demo.py
```

命令行参数：

```text
--duration SECONDS
--headless
--mjcf PATH
--pick-object BODY          可重复，需与 --pick-at 成对
--pick-at SECONDS           可重复，需与 --pick-object 成对
--drag-cancel-at SECONDS    可重复，模拟右键拖动取消抓取
```

无头示例：

```bash
PYTHONPATH=/home/yun/Project/Robot/luna_wbc \
/home/yun/Anaconda3/envs/isaaclab/bin/python manipulation_demo.py \
  --headless --duration 15.0 \
  --pick-object obj_cube_red --pick-at 0.5
```

```bash
PYTHONPATH=/home/yun/Project/Robot/luna_wbc \
/home/yun/Anaconda3/envs/isaaclab/bin/python manipulation_demo.py \
  --headless --duration 5.0 \
  --pick-object obj_cube_red --pick-at 0.5 \
  --drag-cancel-at 0.8
```

初始站位与接近策略：

- 初始底盘位姿为 `INITIAL_BASE_X = -0.45 m`、`INITIAL_BASE_Y = 0.0 m`、`INITIAL_BASE_YAW = 0.0 rad`，机器人停在桌子较远处。
- 默认桌面 `table_top` 前沿为 `x = 0.45 m`；按底盘前向几何包络 `0.345 m` 和 `0.06 m` 安全间隙，底盘最大允许站位为 `x = 0.045 m`。
- 左键点击物体后，以目标上方夹持点到右肩的实际距离判断是否在单臂舒适范围内（`0.85 * arm_reach`）。
- 距离过远时进入 `base_approach`：仅底盘按限速、限加速度速度参考移动，腰、头、双臂和夹爪保持接近开始时的构型，左臂也不跟随空闲轨迹漂移。
- 底盘位置、航向和实际速度均进入容差并稳定保持 `0.15 s` 后，才切换到 `pre_reach`，随后执行 `reach -> close -> lift -> hold`。
- 接近途中右键拖动会取消当前目标，底盘在同一速度接口上平滑降到零；取消后的减速阶段继续锁定上身，停稳后恢复空闲控制。

交互：

- 左键点击桌面物体 `obj_cube_red`、`obj_cube_blue`、`obj_ball`、`obj_cup`：打印中心与命中点世界坐标；先判断右肩距离，过远时 `base_approach` 只移动底盘，停稳后右臂依次执行 `pre_reach -> reach -> close -> lift -> hold`，腰部配合够取，左臂保持原目标，左夹爪保持张开。
- 右键按住拖动桌面物体：取消当前接近或抓取；接近途中底盘平滑刹停，抓取阶段张开右夹爪、竖直后撤，再沿桌面 XY 移动物体，并限制在 `table_top` 范围内。
- `Shift + 左键`：拾取任意表面世界坐标。
- `1`：全景；`2`：桌面特写；`3`：俯视；`4`：`waist_depth_cam`；`5`：`wrist_cam_r`；`6`：`wrist_cam_l`。

右臂抓取状态机的主要参数：

```text
INITIAL_BASE_X       = -0.45 m
INITIAL_BASE_Y       = 0.0 m
INITIAL_BASE_YAW     = 0.0 rad
ARM_COMFORT_REACH_FRACTION = 0.85
BASE_TARGET_STANDOFF_X     = 0.55 m
BASE_TARGET_Y_LIMIT        = 0.25 m
BASE_MOVE_MAX_LINEAR       = 0.25 m/s
BASE_MOVE_LINEAR_ACCEL     = 0.45 m/s^2
BASE_POSITION_TOL          = 0.015 m
BASE_STOP_HOLD_TIME        = 0.15 s
REACH_TCP_HEIGHT     = 0.145 m
PRE_REACH_CLEARANCE  = 0.12 m
CLOSE_DURATION       = 0.70 s
CLOSE_HOLD           = 0.25 s
LIFT_HEIGHT          = 0.12 m
LIFT_SPEED           = 0.08 m/s
LIFT_ACCEL           = 0.25 m/s^2
GRASP_YAW_OFFSET     = -21 deg  # 绕世界 Z 轴
```

### 6.4 辅助脚本

```bash
# URDF -> MJCF；--variant 可选 fixed_full/floating_base/upper_body/wbc_fixed/wbc_mobile/all
PYTHONPATH=/home/yun/Project/Robot/luna_wbc \
/home/yun/Anaconda3/envs/isaaclab/bin/python scripts/generate_mjcf.py \
  --urdf models/source/gento_luna.urdf \
  --outdir models/mjcf \
  --variant all

# 无头速度级 IK 示例
PYTHONPATH=/home/yun/Project/Robot/luna_wbc \
/home/yun/Anaconda3/envs/isaaclab/bin/python scripts/demo_ik.py

# 只预览 Luna + 室内场景，不加载控制链
PYTHONPATH=/home/yun/Project/Robot/luna_wbc \
/home/yun/Anaconda3/envs/isaaclab/bin/python scripts/view_luna_env.py

# 用执行器滑块预览某个 MJCF
PYTHONPATH=/home/yun/Project/Robot/luna_wbc \
/home/yun/Anaconda3/envs/isaaclab/bin/python scripts/view_mjcf.py \
  models/mjcf/upper_body.xml
```

`scripts/generate_mjcf.py` 主要参数：

```text
--urdf PATH
--outdir PATH
--variant {fixed_full,floating_base,upper_body,wbc_fixed,wbc_mobile,all}
--max-faces N
--no-actuators
```

## 7. 参数配置与调参位置

> **注意：`config/wbc.yaml` 当前只作为历史参考说明，没有 Python 文件读取它。修改该 yaml 不会改变运行时行为。该文件仍保留“固定底座 upper-body QP + 松耦合底盘外环”的旧版描述，不代表当前 29 DoF 复合刚体实现。**

实际生效的参数位置如下：

| 参数类别 | 修改位置 | 说明 |
| --- | --- | --- |
| 关节力矩上限、位置限位、阻尼 | `models/source/gento_luna.urdf` 及生成的 `models/mjcf/luna_robot.xml` | URDF `<limit>`、`<dynamics>` 是权威来源；重新生成 MJCF 时同步写入 |
| 底盘速度上限、接触点、摩擦系数、锥面数 | `wbc/controller.py` 顶部常量 | `BASE_VELOCITY_LIMIT`、`BASE_CONTACT_POINTS`、`FRICTION_MU`、`FRICTION_FACETS` |
| 可达性滞回与重锁速度 | `wbc/controller.py` 顶部常量 | `ARM_REACH_LOCK_MARGIN`、`ARM_REACH_UNLOCK_MARGIN`、`WAIST_RELOCK_SPEED`、`BASE_RELOCK_*` |
| WBC 任务增益、权重、质心边界、回退层 | `wbc/controller.py` 中 `WholeBodyQP.__init__` 与 `solve()` | 包括 `kp_pos/kd_pos/kp_rot/kd_rot`、`kp_torso/kd_torso/w_torso`、`kp_gripper/kd_gripper/gripper_effort_limit`、`w_ddq/w_base_acc/w_base_hold/base_hold_accel_limit`、`com_bound_*` |
| IK 增益、权重、底盘速度参考权重 | `wbc/ik.py` 中 `WholeBodyIK.__init__` | 包括 `kp_pos/kp_rot`、`kp_torso/w_torso`、`kp_mpc/w_mpc`、`kp_waist_lock/w_waist_lock`、`w_base_hold`、`w_base_velocity_ref` |
| MPC 时域、权重、摩擦参数 | `wbc/mpc.py` 构造参数及 `main.py` / `manipulation_demo.py` 调用处 | `horizon`、`dt`、`w_ee`、`w_base`、`w_reg`、`w_f` |
| 拖拽手感 | `wbc/drag_layer.py` 构造参数 | `virtual_gain`、`mass`、`damping`、模式阈值与时间 |
| 桌面抓取高度、速度、夹爪偏航 | `manipulation_demo.py` 中 `RightArmReachController` 常量 | 如 `REACH_TCP_HEIGHT`、`LIFT_HEIGHT`、`GRASP_YAW_OFFSET` |
| 初始站位、桌面安全距离 | `manipulation_demo.py` 顶部常量 | `INITIAL_BASE_X/Y/YAW`、`BASE_FRONT_EXTENT_X`、`TABLE_CLEARANCE` |
| 距离判据与底盘接近速度 | `manipulation_demo.py` 中 `RightArmReachController` 常量 | `ARM_COMFORT_REACH_FRACTION`、`BASE_TARGET_STANDOFF_X`、`BASE_MOVE_MAX_LINEAR`、`BASE_MOVE_LINEAR_ACCEL`、`BASE_STOP_HOLD_TIME` |
| 场景物体、相机位置、MuJoCo 摩擦 | `models/mjcf/luna_molmospaces_scene.xml`、`luna_robot.xml` | `<option>`、geom 的 `friction/condim/contype/conaffinity`、camera 定义 |

## 8. 已知边界与扩展点

1. 本项目是研究与仿真原型，不应直接用于真实机器人。真实部署还需要状态估计、执行器模型、通信时延处理、力矩限幅/速率限制、接触状态估计、急停与独立安全监控。
2. 底盘是理想速度驱动平面平台：没有独立轮子转动自由度，也没有四轮纯滚动无滑移等式；当前通过四支撑点接触雅可比、库仑摩擦锥和速度上限约束底盘运动。
3. MuJoCo 使用完整椭圆摩擦锥加 noslip 迭代；WBC/MPC 使用 8 面线性化库仑锥，两者不是同一个数值模型，调参时需要同时关注 `models/mjcf` 和 `wbc/controller.py`。
4. MPC 的目标函数只包含末端位置、底盘参考和正则项，不包含末端姿态项，也**没有显式质心硬约束**；姿态与质心约束由下游 IK/WBC 完成。
5. WBC 的 `minimal` 回退层会去掉速度、质心和摩擦锥约束，只保留动力学与力矩限位，用于避免求解器偶发不可行时力矩清零；出现该层时应检查目标是否越界或约束是否过紧。
6. 拖拽层当前使用 mocap 目标速度构造虚拟外力 `f_h`，GMMO 残差仍计算并保存在 `gmmo_residual`，但 `w_gmmo` 尚未融合进控制力。
7. `ReferenceBuffer` 已实现并写入，但当前主循环未从 buffer 采样；MPC 参考通过 `ik.set_mpc_reference(q_seq[1], v_seq[1])` 下发。
8. 可达性评估使用几何包络和预测质心作为判据，并非严格的 IK 可行性证明。若目标在球面内但姿态或方向受限，可进一步引入 IK 残差或完整姿态可行性检查。
9. `wbc/chassis.py` 的 `ChassisController` 保留为旧版兼容外环，与当前 `WholeBodyQP` 内的底盘协同优化不是同一条控制路径。
10. `manipulation_demo.py` 的 `base_approach` 是显式分层仿真接口：物理步内底盘保持静止，步后按状态机速度精确积分底盘位姿，避免直接把速度写入 `qvel` 后轮地接触冲量放大并拖垮上身保持任务。该阶段 WBC/MPC 仍负责上半身保持与约束求解，但底盘轮地接触力不反作用于上身；若需验证真实轮地动力学，应接入轮驱动力矩/轮速执行器。
11. URDF 与 MJCF 的关节顺序、轴方向、原点和惯量必须保持一致；更换模型后应先运行 `scripts/view_luna_env.py` 和 `scripts/demo_ik.py` 检查模型与接口映射。

## 9. 参考资料

- Mastalli et al., *Crocoddyl: An Efficient and Versatile Framework for Multi-Contact Optimal Control*, arXiv:2010.06322. 本项目的 MPC 采用其中全身轨迹优化与接触约束的建模思路，并针对速度接口平面底盘做了简化。
- Keemink et al., *Admittance control for physical human-robot interaction*, 2018. 对应拖拽层中的二阶导纳滤波结构。
