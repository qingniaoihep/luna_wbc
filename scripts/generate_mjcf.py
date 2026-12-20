#!/usr/bin/env python3
"""Generate MuJoCo MJCF XML from the GENTO LUNA URDF.

MuJoCo rejects two things in the source URDF:

  * STL meshes with more than 200k faces (``base_Link.STL`` has ~538k);
  * collision meshes on massless links whose convex hull has no volume.

This script fixes both on an in-memory copy of the URDF, loads the result with
``mujoco.MjSpec``, applies the requested variant, and writes a self-contained
MJCF file. Meshes are referenced relative to the output directory, so the
generated XML can be opened directly from ``models/mjcf/``.

Variants:

  fixed_full     robot welded to the world, with a floor plane
  floating_base  base link attached with a 6-DOF free joint, no floor
  upper_body     wheel joints welded (base locked to the wheels), with floor
  wbc_fixed      wheel joints welded, torque actuators on the upper body,
                 and mocap targets for the two TCP links
  wbc_mobile     planar base (x/y/yaw), wheels welded, torque actuators on the
                 upper body, and mocap targets for the two TCP links

``fixed_full``, ``floating_base`` and ``upper_body`` get one position actuator
per movable joint so the model can be driven from the interactive viewer
sliders; pass ``--no-actuators`` to skip. ``wbc_fixed`` instead gets one torque
actuator per upper-body joint (position actuators are never added for it).
``wbc_mobile`` is like ``wbc_fixed`` but leaves the base as a planar (3-DOF)
body instead of welding it to the world, so the chassis can drive around.

Usage:
    python scripts/generate_mjcf.py                        # all variants
    python scripts/generate_mjcf.py --variant fixed_full
    python scripts/generate_mjcf.py --variant upper_body --no-actuators
"""

from __future__ import annotations

import argparse
import os
import struct
import tempfile
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_URDF = ROOT / "models" / "source" / "gento_luna.urdf"
DEFAULT_OUTDIR = ROOT / "models" / "mjcf"

VARIANTS = ("fixed_full", "floating_base", "upper_body", "wbc_fixed",
            "wbc_mobile")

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


def _patch_meshes(root: ET.Element, urdf: Path, mesh_dir: Path, max_faces: int) -> None:
    """Decimate oversized STLs in place and rewrite every mesh to a real path."""
    decimated_dir = mesh_dir / "decimated"
    rng = np.random.default_rng(0)
    for mesh in root.iter("mesh"):
        filename = mesh.get("filename")
        if not filename:
            continue
        source = (urdf.parent / filename).resolve()
        if not source.is_file():
            continue
        if (source.parent == decimated_dir):
            mesh.set("filename", str(source))
            continue

        triangles = _read_binary_stl(source)
        if triangles.shape[0] > max_faces:
            decimated_dir.mkdir(parents=True, exist_ok=True)
            destination = decimated_dir / (source.stem + ".STL")
            keep = rng.choice(triangles.shape[0], max_faces, replace=False)
            _write_binary_stl(destination, triangles[keep])
            mesh.set("filename", str(destination))
        else:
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


def _patch_urdf(root: ET.Element, urdf: Path, mesh_dir: Path, max_faces: int) -> None:
    """Apply the mesh and inertia fixes needed before MuJoCo can compile."""
    _patch_meshes(root, urdf, mesh_dir, max_faces)
    _patch_massless_links(root)


def _lock_wheels(root: ET.Element) -> None:
    """Weld every wheel joint by converting it to a fixed joint."""
    for joint in root.findall("joint"):
        if "wheel_joint" in joint.get("name", ""):
            joint.set("type", "fixed")


def _joint_effort_limits(root: ET.Element) -> dict[str, float]:
    """Return URDF effort limits for movable joints, dropping zero entries."""
    limits: dict[str, float] = {}
    for joint in root.findall("joint"):
        if joint.get("type", "") == "fixed":
            continue
        limit = joint.find("limit")
        if limit is None:
            continue
        effort = float(limit.get("effort") or 0)
        if effort > 0:
            limits[joint.get("name")] = effort
    return limits


def _add_floor(spec) -> None:
    """Add a concrete ground plane (normal dry-cement friction) to the world."""
    import mujoco

    material = spec.add_material()
    material.name = "concrete"
    material.rgba = np.array([0.55, 0.55, 0.55, 1.0])
    geom = spec.worldbody.add_geom()
    geom.type = mujoco.mjtGeom.mjGEOM_PLANE
    geom.name = "ground"
    geom.size = np.array([10.0, 10.0, 0.05])
    geom.pos = np.array([0.0, 0.0, 0.0])
    geom.material = material.name
    # 滑动摩擦系数 0.8：干燥水泥路面上橡胶轮胎的常见取值（0.7~1.0）。
    geom.friction = np.array([0.8, 0.05, 0.01])


def _add_planar_base(spec) -> None:
    """Attach the base link to the world with a planar x/y/yaw joint triplet."""
    import mujoco

    for body in spec.worldbody.bodies:
        if body.name == "base_Link":
            slide_x = body.add_joint()
            slide_x.name = "base_slide_x"
            slide_x.type = mujoco.mjtJoint.mjJNT_SLIDE
            slide_x.axis = np.array([1.0, 0.0, 0.0])

            slide_y = body.add_joint()
            slide_y.name = "base_slide_y"
            slide_y.type = mujoco.mjtJoint.mjJNT_SLIDE
            slide_y.axis = np.array([0.0, 1.0, 0.0])

            yaw = body.add_joint()
            yaw.name = "base_yaw"
            yaw.type = mujoco.mjtJoint.mjJNT_HINGE
            yaw.axis = np.array([0.0, 0.0, 1.0])
            return
    raise RuntimeError("base_Link not found in the generated model")


def _add_free_base(spec) -> None:
    """Attach the base link to the world with a free joint."""
    for body in spec.worldbody.bodies:
        if body.name == "base_Link":
            body.add_freejoint()
            return
    raise RuntimeError("base_Link not found in the generated model")


def _add_joint_actuators(spec) -> None:
    """Attach one position actuator per movable joint for viewer sliders."""
    import mujoco

    for joint in spec.joints:
        if joint.type == mujoco.mjtJoint.mjJNT_FREE:
            continue
        actuator = spec.add_actuator()
        actuator.trntype = mujoco.mjtTrn.mjTRN_JOINT
        actuator.target = joint.name
        actuator.ctrlrange = np.array(joint.range, dtype=float)
        actuator.ctrllimited = True
        actuator.name = "ctrl_" + joint.name


def _postprocess_wbc_xml(xml: str) -> str:
    """Apply WBC-only edits to the serialized XML.

    This runs after ``spec.to_xml()`` because MuJoCo 3.12 can corrupt a
    URDF-loaded spec when it is mutated before the first serialization.
    """
    import re

    # The URDF has <mimic> joints between the two gripper fingers. Pinocchio
    # ignores them and keeps all four prismatic joints independent, so drop the
    # corresponding MuJoCo equality constraints to keep the two models aligned.
    xml = re.sub(r"\s*<equality>.*?</equality>", "", xml, flags=re.DOTALL)

    # Close contact on every robot mesh except the four outer wheel meshes.
    # Those wheels retain physical wheel-ground contact so MuJoCo resolves the
    # normal and tangential forces used by the 8-facet WBC/MPC friction cone.
    # Non-mesh environment geoms (notably the ground plane) are left untouched.
    wheel_contacts = {
        "front left wheel_Link_2": "front_left_wheel",
        "front right wheel_Link_2": "front_right_wheel",
        "rear left wheel_Link_2": "rear_left_wheel",
        "rear right wheel_Link_2": "rear_right_wheel",
    }

    def _set_attrs(tag: str, attrs: dict[str, str]) -> str:
        for key in attrs:
            tag = re.sub(rf'\s+{key}="[^"]*"', "", tag)
        rendered = "".join(f' {key}="{value}"' for key, value in attrs.items())
        return tag[:5] + rendered + tag[5:]

    def _rewrite_robot_geom(match: "re.Match[str]") -> str:
        tag = match.group(0)
        mesh_match = re.search(r'\bmesh="([^"]+)"', tag)
        if mesh_match is None:
            return tag
        mesh_name = mesh_match.group(1)
        wheel_name = wheel_contacts.get(mesh_name)
        if wheel_name is not None:
            return _set_attrs(
                tag,
                {
                    "name": wheel_name,
                    "contype": "1",
                    "conaffinity": "1",
                    "condim": "4",
                    "friction": "0.8 0.05 0.01",
                },
            )
        return _set_attrs(tag, {"contype": "0", "conaffinity": "0"})

    xml = re.sub(r"<geom\b[^>]*>", _rewrite_robot_geom, xml)
    return xml


def _add_torque_actuators(spec, effort_limits, default_effort=80.0) -> None:
    """Attach one torque actuator per movable joint, bounded by URDF effort."""
    import mujoco

    for joint in spec.joints:
        if joint.type == mujoco.mjtJoint.mjJNT_FREE:
            continue
        # 底盘平面关节（x/y/yaw）不装执行器：底盘由 main.py 直接写 qvel 驱动，
        # 不参与逆动力学 QP 的力矩分配。
        if joint.name.startswith("base_"):
            continue
        limit = effort_limits.get(joint.name, default_effort)
        actuator = spec.add_actuator()
        actuator.trntype = mujoco.mjtTrn.mjTRN_JOINT
        actuator.target = joint.name
        actuator.ctrlrange = np.array([-limit, limit], dtype=float)
        actuator.ctrllimited = True
        actuator.name = "motor_" + joint.name


def _mocap_target_poses(xml: str, compile_dir: Path) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Return initial mocap poses anchored to the left/right wrist bodies.

    The URDF TCP links are massless and connected by fixed joints, so MuJoCo
    welds them into the wrist bodies and they have no body of their own. We
    anchor the spheres to the wrist bodies here; ``main.py`` moves them onto
    the exact Pinocchio TCP frames at startup.

    The XML is compiled from a temporary file inside ``compile_dir`` so the
    relative ``meshdir`` resolves. This must operate on the first serialization
    of the spec: MuJoCo 3.12 mutates a URDF-loaded ``MjSpec`` on the first
    ``to_xml`` call and drops accumulated fixed-joint offsets on later calls.
    """
    import mujoco

    import tempfile

    with tempfile.NamedTemporaryFile(
        "w", suffix=".xml", dir=compile_dir, delete=False, encoding="utf-8"
    ) as handle:
        handle.write(xml)
        tmp_path = Path(handle.name)
    model = mujoco.MjModel.from_xml_path(str(tmp_path))
    tmp_path.unlink(missing_ok=True)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    poses = {}
    for body_name, target_name in (("Link7_L", "left_target"), ("Link7_R", "right_target")):
        body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
        poses[target_name] = data.xpos[body_id].copy(), data.xquat[body_id].copy()
    return poses


def _inject_mocap_xml(xml: str, poses: dict[str, tuple[np.ndarray, np.ndarray]]) -> str:
    """Insert two draggable mocap spheres before ``</worldbody>``."""
    rgba = {"left_target": "0 1 0 0.8", "right_target": "0.2 0.5 1 0.8"}
    bodies = []
    for name, (pos, quat) in poses.items():
        pos_str = " ".join(f"{v:.8g}" for v in pos)
        quat_str = " ".join(f"{v:.8g}" for v in quat)
        bodies.append(
            f'    <body name="{name}" pos="{pos_str}" quat="{quat_str}" mocap="true">\n'
            f'      <geom type="sphere" size="0.025" rgba="{rgba[name]}" '
            f'contype="0" conaffinity="0"/>\n'
            f"    </body>\n"
        )
    # 底盘拖拽标记：一个半透明的扁平黄色盒子，放在底盘原点。用户拖动它时，
    # main.py 会把 x/y/yaw 差值换算成底盘速度命令；不拖时该标记自动贴回底盘。
    bodies.append(
        '    <body name="chassis_target" pos="0 0 0.015" quat="1 0 0 0" mocap="true">\n'
        '      <geom type="box" size="0.30 0.28 0.012" rgba="1 0.85 0 0.35" '
        'contype="0" conaffinity="0"/>\n'
        "    </body>\n"
    )
    marker = "</worldbody>"
    return xml.replace(marker, "".join(bodies) + marker, 1)


def _relink_meshes(spec, mesh_dir: Path, outdir: Path) -> None:
    """Point mesh files at the mesh directory relative to the output dir."""
    for mesh in spec.meshes:
        source = Path(mesh.file).resolve()
        try:
            rel = source.relative_to(mesh_dir)
        except ValueError as exc:
            raise RuntimeError(
                f"mesh {mesh.name!r} is outside {mesh_dir}: {source}"
            ) from exc
        mesh.file = rel.as_posix()
    spec.compiler.meshdir = os.path.relpath(mesh_dir, outdir.resolve())


def build_spec(
    urdf_path: str | Path,
    variant: str,
    outdir: str | Path,
    max_faces: int = MAX_MESH_FACES,
    with_actuators: bool = True,
):
    """Build a MuJoCo spec for ``variant`` from a URDF path."""
    import mujoco

    urdf = Path(urdf_path).resolve()
    outdir = Path(outdir).resolve()
    if not urdf.is_file():
        raise FileNotFoundError(f"URDF not found: {urdf}")

    mesh_dir = (urdf.parent / ".." / "meshes").resolve()
    if not mesh_dir.is_dir():
        raise FileNotFoundError(f"mesh directory not found: {mesh_dir}")

    tree = ET.parse(urdf)
    root = tree.getroot()
    if variant in ("upper_body", "wbc_fixed", "wbc_mobile"):
        _lock_wheels(root)
    _patch_urdf(root, urdf, mesh_dir, max_faces)

    temp_urdf = Path(tempfile.mkdtemp(prefix="gento_mjcf_")) / urdf.name
    tree.write(temp_urdf, encoding="utf-8", xml_declaration=True)

    spec = mujoco.MjSpec.from_file(str(temp_urdf))
    spec.modelname = "gento_luna_" + variant
    spec.modelfiledir = str(outdir)
    _relink_meshes(spec, mesh_dir, outdir)

    if variant == "floating_base":
        _add_free_base(spec)
    elif variant == "wbc_mobile":
        _add_planar_base(spec)
        _add_floor(spec)
    else:
        _add_floor(spec)

    if variant in ("wbc_fixed", "wbc_mobile"):
        effort_limits = _joint_effort_limits(root)
        _add_torque_actuators(spec, effort_limits)
    elif with_actuators:
        _add_joint_actuators(spec)
    return spec


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--urdf", type=Path, default=DEFAULT_URDF,
                        help="source URDF (default: %(default)s)")
    parser.add_argument("--outdir", type=Path, default=DEFAULT_OUTDIR,
                        help="output directory for MJCF files (default: %(default)s)")
    parser.add_argument("--variant", choices=(*VARIANTS, "all"), default="all",
                        help="which variant to generate (default: all)")
    parser.add_argument("--max-faces", type=int, default=MAX_MESH_FACES,
                        help="decimate STLs above this face count (default: %(default)s)")
    parser.add_argument("--no-actuators", action="store_true",
                        help="do not add position actuators for movable joints")
    args = parser.parse_args(argv)

    import mujoco

    outdir = args.outdir.resolve()
    outdir.mkdir(parents=True, exist_ok=True)
    variants = VARIANTS if args.variant == "all" else (args.variant,)

    for variant in variants:
        spec = build_spec(
            args.urdf, variant, outdir, args.max_faces,
            with_actuators=not args.no_actuators,
        )
        out_path = outdir / f"{variant}.xml"
        xml = spec.to_xml()
        if variant in ("wbc_fixed", "wbc_mobile"):
            xml = _postprocess_wbc_xml(xml)
            mocap_poses = _mocap_target_poses(xml, outdir)
            xml = _inject_mocap_xml(xml, mocap_poses)
        out_path.write_text(xml, encoding="utf-8")

        model = mujoco.MjModel.from_xml_path(str(out_path))
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        print(
            f"wrote {out_path.relative_to(ROOT)}  "
            f"bodies={model.nbody} joints={model.njnt} geoms={model.ngeom} "
            f"dof={model.nv} actuators={model.nu}"
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
