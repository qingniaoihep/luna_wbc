#!/usr/bin/env python3
"""Open a generated MJCF file in MuJoCo's interactive viewer.

Loads one of the files written by ``scripts/generate_mjcf.py`` and shows it in
the passive viewer. Every actuator appears as a slider in the right-hand panel;
dragging a slider moves the corresponding joint directly, so the controls act
as a simple kinematic pose editor. This is the same interaction model as
``00_robot_body_viz.py``, but it reads the already-converted MJCF instead of
rebuilding the model from the URDF.

Controls: drag to orbit, scroll to zoom, double-click a body to track it.

Usage:
    python scripts/view_mjcf.py                          # fixed_full.xml
    python scripts/view_mjcf.py models/mjcf/upper_body.xml
    python scripts/view_mjcf.py models/mjcf/floating_base.xml
"""

from __future__ import annotations

import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL = ROOT / "models" / "mjcf" / "fixed_full.xml"


def load_model(path: str | Path):
    """Load an MJCF file and return ``(model, data)``."""
    import mujoco

    model_path = Path(path).resolve()
    if not model_path.is_file():
        raise FileNotFoundError(f"MJCF not found: {model_path}")

    model = mujoco.MjModel.from_xml_path(str(model_path))
    data = mujoco.MjData(model)
    data.qpos[:] = model.qpos0
    mujoco.mj_forward(model, data)
    return model, data


def apply_slider_positions(model, data) -> None:
    """Write each actuator's ctrl value to its target joint's qpos."""
    for i in range(model.nu):
        joint_id = model.actuator_trnid[i, 0]
        if joint_id < 0:
            continue
        qpos_adr = model.jnt_qposadr[joint_id]
        data.qpos[qpos_adr] = data.ctrl[i]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "model",
        nargs="?",
        type=Path,
        default=DEFAULT_MODEL,
        help="MJCF file to view (default: %(default)s)",
    )
    args = parser.parse_args(argv)

    import mujoco
    import mujoco.viewer

    model, data = load_model(args.model)
    print(
        f"model: {Path(args.model).name}  bodies={model.nbody} "
        f"joints={model.njnt}  geoms={model.ngeom}  dof={model.nv} "
        f"actuators={model.nu}"
    )

    with mujoco.viewer.launch_passive(
        model, data, show_left_ui=False, show_right_ui=True
    ) as viewer:
        while viewer.is_running():
            # Treat each slider value as the desired joint position so the
            # controls give immediate kinematic feedback.
            apply_slider_positions(model, data)
            mujoco.mj_forward(model, data)
            viewer.sync()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
