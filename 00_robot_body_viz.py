"""Load the robot URDF and show it in MuJoCo's interactive viewer.

MuJoCo's STL decoder rejects meshes with more than 200k faces, and the base
mesh (``base_Link.STL``) has ~538k. A few massless links (gripper finger tips,
small cameras, the eye) also carry collision meshes whose convex hull has no
volume, which makes MuJoCo abort during compilation. This script fixes both
problems on a temporary copy of the URDF and then launches a passive viewer.

Controls: drag to orbit, scroll to zoom, double-click a body to track it, and
use the sliders in the right-side panel to move each joint independently.

Usage:
    python experiments/00_robot_body_viz.py [urdf_path]
"""

from __future__ import annotations

import shutil
import struct
import sys
import tempfile
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np

ROOT = Path(__file__).resolve().parent
DEFAULT_URDF = ROOT / "models" / "source" / "gento_luna.urdf"
print(ROOT)
# Keep the largest meshes under MuJoCo's 200k STL face limit.
MAX_MESH_FACES = 150_000


def _read_binary_stl(path: Path) -> np.ndarray:
    """Return the triangles of a binary STL as an (n, 3, 3) float32 array."""
    raw = path.read_bytes()
    if len(raw) < 84:
        raise ValueError(f"Not a binary STL: {path}")
    count = struct.unpack("<I", raw[80:84])[0]
    if 84 + 50 * count != len(raw):
        raise ValueError(f"Not a binary STL: {path}")
    dtype = np.dtype(
        [
            ("normal", "<f4", (3,)),
            ("v1", "<f4", (3,)),
            ("v2", "<f4", (3,)),
            ("v3", "<f4", (3,)),
            ("attr", "<u2"),
        ]
    )
    arr = np.frombuffer(raw, dtype=dtype, count=count, offset=84)
    return np.stack([arr["v1"], arr["v2"], arr["v3"]], axis=1)


def _write_binary_stl(path: Path, triangles: np.ndarray) -> None:
    """Write triangles (n, 3, 3) to a binary STL, recomputing face normals."""
    triangles = np.asarray(triangles, dtype="<f4")
    n = triangles.shape[0]
    a = triangles[:, 1] - triangles[:, 0]
    b = triangles[:, 2] - triangles[:, 0]
    normals = np.cross(a, b)
    lengths = np.linalg.norm(normals, axis=1, keepdims=True)
    lengths[lengths == 0.0] = 1.0
    normals = (normals / lengths).astype("<f4")

    buffer = bytearray(80)
    buffer += struct.pack("<I", n)
    for normal, tri in zip(normals, triangles):
        buffer += struct.pack("<3f", *normal)
        for vertex in tri:
            buffer += struct.pack("<3f", *vertex)
        buffer += struct.pack("<H", 0)
    path.write_bytes(buffer)


def _patch_meshes(
    root: ET.Element,
    urdf: Path,
    temp_dir: Path,
    max_faces: int,
    rng: np.random.Generator,
) -> None:
    """Decimate oversized meshes and rewrite every mesh path to a valid file."""
    cache: dict[Path, Path] = {}
    for mesh in root.iter("mesh"):
        filename = mesh.get("filename")
        if not filename:
            continue
        source = (urdf.parent / filename).resolve()
        if not source.is_file():
            continue
        if source in cache:
            mesh.set("filename", str(cache[source]))
            continue

        triangles = _read_binary_stl(source)
        if triangles.shape[0] > max_faces:
            keep = rng.choice(triangles.shape[0], max_faces, replace=False)
            destination = temp_dir / (source.stem + ".STL")
            _write_binary_stl(destination, triangles[keep])
            cache[source] = destination
            mesh.set("filename", str(destination))
        else:
            cache[source] = source
            mesh.set("filename", str(source))


def _patch_massless_links(root: ET.Element) -> None:
    """Give massless links valid inertia and drop their degenerate collision."""
    for link in root.findall("link"):
        inertial = link.find("inertial")
        mass = None
        if inertial is not None and inertial.find("mass") is not None:
            mass = float(inertial.find("mass").get("value", "0") or 0)

        if mass is not None and mass > 0:
            continue

        # A zero-volume collision mesh cannot form a convex hull, so MuJoCo
        # aborts with "mesh volume is too small". Drop it and keep the part as
        # a small inertial-only body.
        for collision in link.findall("collision"):
            link.remove(collision)

        if inertial is None:
            inertial = ET.SubElement(link, "inertial")
        mass_el = inertial.find("mass")
        if mass_el is None:
            mass_el = ET.SubElement(inertial, "mass")
        mass_el.set("value", "0.001")

        inertia = inertial.find("inertia")
        if inertia is None:
            inertia = ET.SubElement(inertial, "inertia")
        for key in ("ixx", "iyy", "izz"):
            inertia.set(key, "1e-6")
        for key in ("ixy", "ixz", "iyz"):
            inertia.set(key, "0")


def _add_joint_actuators(spec) -> None:
    """Attach one position actuator per joint so the viewer shows a slider."""
    import mujoco

    for joint in spec.joints:
        actuator = spec.add_actuator()
        actuator.trntype = mujoco.mjtTrn.mjTRN_JOINT
        actuator.target = joint.name
        actuator.ctrlrange = [float(joint.range[0]), float(joint.range[1])]
        actuator.ctrllimited = True
        actuator.name = "ctrl_" + joint.name


def build_model(
    urdf_path: str | Path,
    max_faces: int = MAX_MESH_FACES,
):
    """Compile a viewable MuJoCo model from a URDF path.

    Returns ``(model, data, temp_dir)``; delete ``temp_dir`` once the viewer
    has been closed.
    """
    import mujoco

    urdf = Path(urdf_path).resolve()
    if not urdf.is_file():
        raise FileNotFoundError(f"URDF not found: {urdf}")

    tree = ET.parse(urdf)
    root = tree.getroot()
    temp_dir = Path(tempfile.mkdtemp(prefix="gento_viz_"))
    rng = np.random.default_rng(0)

    _patch_meshes(root, urdf, temp_dir, max_faces, rng)
    _patch_massless_links(root)

    temp_urdf = temp_dir / urdf.name
    tree.write(temp_urdf, encoding="utf-8", xml_declaration=True)

    spec = mujoco.MjSpec.from_file(str(temp_urdf))
    _add_joint_actuators(spec)
    model = spec.compile()
    data = mujoco.MjData(model)
    data.ctrl = model.qpos0.copy()
    return model, data, temp_dir


def main(argv: list[str] | None = None) -> None:
    import mujoco
    import mujoco.viewer

    argv = sys.argv[1:] if argv is None else argv
    urdf = Path(argv[0]).resolve() if argv else DEFAULT_URDF

    model, data, temp_dir = build_model(urdf)
    print(
        f"model: {urdf.name}  bodies={model.nbody}  joints={model.njnt}  "
        f"geoms={model.ngeom}  dof={model.nq}  actuators={model.nu}"
    )
    try:
        with mujoco.viewer.launch_passive(
            model, data, show_left_ui=False, show_right_ui=True
        ) as viewer:
            while viewer.is_running():
                # Treat each actuator's ctrl value as the desired joint
                # position so the sliders give immediate kinematic control.
                data.qpos = data.ctrl.copy()
                mujoco.mj_forward(model, data)
                viewer.sync()
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
