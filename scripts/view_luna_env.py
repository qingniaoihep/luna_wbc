#!/usr/bin/env python3
"""在 MuJoCo 查看器中单独预览“Luna + 室内环境”场景。

默认打开 ``models/mjcf/luna_molmospaces_scene.xml``，只做物理积分与渲染，不加载
Pinocchio/WBC 控制链，方便检查室内几何、桌面物体与机器人的相对位置。

用法:
    python scripts/view_luna_env.py
    python scripts/view_luna_env.py --model models/mjcf/wbc_mobile.xml
    python scripts/view_luna_env.py --no-step   # 只渲染，不推进物理
"""

from __future__ import annotations

import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL = ROOT / "models" / "mjcf" / "luna_molmospaces_scene.xml"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=DEFAULT_MODEL,
        help="MJCF scene to view (default: %(default)s)",
    )
    parser.add_argument(
        "--no-step",
        action="store_true",
        help="render only; do not advance the physics (objects stay frozen)",
    )
    args = parser.parse_args(argv)

    import mujoco
    import mujoco.viewer

    model_path = Path(args.model).resolve()
    if not model_path.is_file():
        raise FileNotFoundError(f"MJCF not found: {model_path}")

    model = mujoco.MjModel.from_xml_path(str(model_path))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    print(
        f"model: {model_path.name}  bodies={model.nbody} joints={model.njnt} "
        f"geoms={model.ngeom} dof={model.nv} actuators={model.nu}"
    )
    print("drag to orbit, right-drag to pan, scroll to zoom, ESC to quit")

    with mujoco.viewer.launch_passive(
        model, data, show_left_ui=False, show_right_ui=True
    ) as viewer:
        viewer.cam.distance = 3.4
        viewer.cam.azimuth = 140
        viewer.cam.elevation = -20
        viewer.cam.lookat[:] = [0.55, 0.0, 0.55]

        while viewer.is_running():
            if not args.no_step:
                mujoco.mj_step(model, data)
            viewer.sync()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
