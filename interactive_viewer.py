"""A small GLFW viewer for the WBC scene that adds coordinate picking.

``mujoco.viewer.launch_passive`` gives us a window and mocap dragging, but it
does not expose mouse-button callbacks, so there is no clean way to add a
"click to read the world coordinate under the cursor" feature on top of it.
This module replaces the passive viewer with a minimal GLFW loop that keeps the
interactions the WBC demo already relies on and adds one more:

  * left-drag on empty space  : orbit the camera;
  * right-drag                : pan the camera;
  * mouse wheel               : zoom;
  * left-drag on a mocap body : drag that mocap target (unchanged behaviour);
  * Shift + left-click        : print the world coordinate under the cursor
    and drop a small marker there.

When ``enable_table_objects=True`` (used by ``manipulation_demo.py``), the
viewer also treats free-joint tabletop objects as interactive scene objects:

  * left-click on a tabletop object : print and overlay its world position,
    and queue a right-arm grasp-and-lift request for the manipulation controller;
  * right-drag on a tabletop object : move it in XY across the tabletop while
    keeping it at its resting height on the table (right-drag on empty space
    still pans the camera).

The class intentionally mirrors the small surface of ``mujoco.viewer.Handle``
that ``main.py`` uses (``cam``, ``is_running``, ``sync`` and the context
manager protocol) so swapping it in is a one-line change.
"""

from __future__ import annotations

import time

import glfw
import mujoco
import numpy as np
from mujoco import _simulate


# MuJoCo resolves OpenGL entry points through the GLFW dynamic-library handle.
# ``mujoco.viewer`` performs this registration on import, and the passive
# viewer relies on it; without it ``MjrContext`` may query the GL context
# through a mismatched libGL and wrongly report missing framebuffer support.
if not glfw._glfw:
    raise RuntimeError("GLFW dynamic library handle is not available")
_simulate.set_glfw_dlhandle(glfw._glfw._handle)


class InteractiveViewer:
    """GLFW-based MuJoCo viewer with Shift+click coordinate picking."""

    # Re-render at most at this rate; GLFW events are still polled every step.
    _MIN_FRAME_INTERVAL = 1.0 / 60.0

    @staticmethod
    def _detect_camera_move_api() -> bool:
        parts = str(mujoco.__version__).split(".")
        try:
            major, minor = int(parts[0]), int(parts[1])
        except (ValueError, IndexError):
            return False
        return (major, minor) < (3, 11)

    def __init__(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        width: int = 1280,
        height: int = 720,
        title: str = "MuJoCo WBC",
        enable_table_objects: bool = False,
    ):
        self.model = model
        self.data = data
        self._camera_move_needs_scene = self._detect_camera_move_api()
        self._table_objects_enabled = bool(enable_table_objects)

        if not glfw.init():
            raise RuntimeError("Failed to initialize GLFW")

        # Deliberately do NOT request a core-profile context version here.
        # MuJoCo's context setup checks the legacy GL_EXTENSIONS string for
        # GL_ARB_framebuffer_object; that string is empty in a core profile,
        # so ``MjrContext`` would fail with "ARB_framebuffer_object required".
        # Letting GLFW create its default (compatibility) context avoids this.

        self._window = glfw.create_window(width, height, title, None, None)
        if not self._window:
            glfw.terminate()
            raise RuntimeError("Failed to create GLFW window")
        glfw.make_context_current(self._window)
        glfw.swap_interval(0)

        self.cam = mujoco.MjvCamera()
        self.opt = mujoco.MjvOption()
        self.pert = mujoco.MjvPerturb()
        self.scn = mujoco.MjvScene(model, 10000)
        self.context = mujoco.MjrContext(
            model, mujoco.mjtFontScale.mjFONTSCALE_150
        )
        mujoco.mjr_setBuffer(mujoco.mjtFramebuffer.mjFB_WINDOW, self.context)

        # Mouse/perturb state.
        self._button_left = False
        self._button_right = False
        self._button_middle = False
        self._last_x = 0.0
        self._last_y = 0.0
        self._drag_body = -1

        # Tabletop object interaction state (enabled for manipulation_demo).
        self._drag_object_body = -1
        self._drag_object_qposadr = -1
        self._drag_object_dofadr = -1
        self._drag_object_name = ""
        self._drag_object_offset_xy = np.zeros(2)
        self._drag_object_rest_z = 0.0
        self._drag_object_marker_z = 0.02
        self._drag_object_bounds = None
        self._table_geom_id = -1
        if self._table_objects_enabled:
            self._table_geom_id = mujoco.mj_name2id(
                self.model, mujoco.mjtObj.mjOBJ_GEOM, "table_top"
            )

        # Last Shift+click result, drawn as a marker in the scene.
        self._picked_pos = None
        self._picked_text = ""

        self._last_render = 0.0
        self._closed = False
        self._key_events = []
        self._table_pick_requests = []

        glfw.set_cursor_pos_callback(self._window, self._on_cursor_move)
        glfw.set_mouse_button_callback(self._window, self._on_mouse_button)
        glfw.set_scroll_callback(self._window, self._on_scroll)
        glfw.set_key_callback(self._window, self._on_key)
        glfw.set_framebuffer_size_callback(self._window, self._on_resize)

        self.viewport = mujoco.MjrRect(0, 0, width, height)

    # ------------------------------------------------------------------ #
    # Public surface (mirrors the subset of mujoco.viewer.Handle used by  #
    # main.py).                                                          #
    # ------------------------------------------------------------------ #

    def is_running(self) -> bool:
        return not self._closed and not glfw.window_should_close(self._window)

    def sync(self) -> None:
        if not self.is_running():
            return
        glfw.poll_events()
        if self.is_running() and self._should_render():
            self._render()
            glfw.swap_buffers(self._window)
            self._last_render = time.perf_counter()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        glfw.destroy_window(self._window)
        glfw.terminate()

    def pop_key_events(self):
        """Drain and return queued GLFW key-press events, oldest first.

        Each item is the GLFW key code (e.g. ``glfw.KEY_O``).  The main loop
        consumes this once per simulation step so key handling never blocks the
        viewer callback.
        """
        events, self._key_events = self._key_events, []
        return events

    def pop_table_pick_requests(self):
        """Drain and return queued left-click tabletop reach requests."""
        requests, self._table_pick_requests = self._table_pick_requests, []
        return requests

    def is_dragging_table_object(self) -> bool:
        """Whether a tabletop object is currently being right-dragged."""
        return self._drag_object_body >= 0

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()

    # ------------------------------------------------------------------ #
    # Internals.                                                         #
    # ------------------------------------------------------------------ #

    def _should_render(self) -> bool:
        return time.perf_counter() - self._last_render >= self._MIN_FRAME_INTERVAL

    def _cursor_to_viewport(self, x: float, y: float):
        """Convert GLFW cursor (y down) to MuJoCo viewport coords (y up)."""
        width, height = glfw.get_window_size(self._window)
        relx = x / max(width, 1)
        rely = 1.0 - y / max(height, 1)
        fb_width, fb_height = glfw.get_framebuffer_size(self._window)
        aspect = fb_width / max(fb_height, 1)
        return relx, rely, aspect

    def _move_camera(self, action, dx: float, dy: float) -> None:
        """Move the camera, adapting to the MuJoCo version's C signature."""
        if self._camera_move_needs_scene:
            mujoco.mjv_moveCamera(
                self.model, action, dx, dy, self.scn, self.cam
            )
        else:
            mujoco.mjv_moveCamera(self.model, action, dx, dy, self.cam)

    def _on_cursor_move(self, window, xpos: float, ypos: float):
        if self._drag_object_body >= 0:
            self._last_x = xpos
            self._last_y = ypos
            self._drag_object_to(xpos, ypos)
            return

        if not (self._button_left or self._button_right or self._button_middle):
            return

        _, height = glfw.get_window_size(window)
        height = max(height, 1)
        dx = (xpos - self._last_x) / height
        dy = (ypos - self._last_y) / height
        self._last_x = xpos
        self._last_y = ypos

        if self._button_left and self._drag_body >= 0:
            self._drag_mocap(dx, dy)
        elif self._button_left:
            self._move_camera(mujoco.mjtMouse.mjMOUSE_ROTATE_H, dx, 0.0)
            self._move_camera(mujoco.mjtMouse.mjMOUSE_ROTATE_V, 0.0, dy)
        elif self._button_right:
            self._move_camera(mujoco.mjtMouse.mjMOUSE_MOVE_H, dx, 0.0)
            self._move_camera(mujoco.mjtMouse.mjMOUSE_MOVE_V, 0.0, dy)
        else:
            self._move_camera(mujoco.mjtMouse.mjMOUSE_ZOOM, 0.0, dy)

    def _on_mouse_button(self, window, button, action, mods):
        xpos, ypos = glfw.get_cursor_pos(window)
        self._last_x = xpos
        self._last_y = ypos

        if button == glfw.MOUSE_BUTTON_LEFT:
            if action == glfw.PRESS:
                if mods & glfw.MOD_SHIFT:
                    self._pick_coordinates(xpos, ypos)
                    return
                if self._table_objects_enabled:
                    if self._drag_object_body >= 0:
                        self._end_object_drag()
                        self._button_right = False
                    bodyid, selpnt, geomid, _, _ = self._select(xpos, ypos)
                    root_body, _ = self._free_joint_for_body(bodyid)
                    if root_body >= 0:
                        self._pick_table_object(root_body, selpnt, geomid)
                        self._button_left = False
                        self._drag_body = -1
                        return
                self._button_left = True
                self._try_grab_mocap(xpos, ypos)
            elif action == glfw.RELEASE:
                self._button_left = False
                self._drag_body = -1
                self.pert.active = 0
                self.pert.select = 0
        elif button == glfw.MOUSE_BUTTON_RIGHT:
            if action == glfw.PRESS:
                if self._table_objects_enabled:
                    bodyid, _, _, _, _ = self._select(xpos, ypos)
                    root_body, _ = self._free_joint_for_body(bodyid)
                    if root_body >= 0 and self._begin_object_drag(
                        root_body, xpos, ypos
                    ):
                        self._button_right = False
                        return
                self._button_right = True
            elif action == glfw.RELEASE:
                if self._drag_object_body >= 0:
                    self._end_object_drag()
                self._button_right = False
        elif button == glfw.MOUSE_BUTTON_MIDDLE:
            self._button_middle = action == glfw.PRESS

    def _on_scroll(self, window, xoffset: float, yoffset: float):
        self._move_camera(
            mujoco.mjtMouse.mjMOUSE_ZOOM, 0.0, 0.05 * yoffset
        )

    def _on_key(self, window, key, scancode, action, mods):
        if action == glfw.PRESS:
            if key == glfw.KEY_ESCAPE:
                glfw.set_window_should_close(window, True)
            else:
                self._key_events.append(key)

    def _on_resize(self, window, width: int, height: int):
        self.viewport = mujoco.MjrRect(0, 0, width, height)

    def _try_grab_mocap(self, xpos: float, ypos: float):
        """Start dragging a mocap body if one is under the cursor."""
        bodyid, _, _, _, _ = self._select(xpos, ypos)
        if bodyid < 0:
            return
        if self.model.body_mocapid[bodyid] < 0:
            return
        self._drag_body = bodyid
        self.pert.active = int(mujoco.mjtPertBit.mjPERT_TRANSLATE)
        self.pert.select = bodyid
        mujoco.mjv_initPerturb(self.model, self.data, self.scn, self.pert)

    def _drag_mocap(self, dx: float, dy: float):
        mujoco.mjv_movePerturb(
            self.model,
            self.data,
            mujoco.mjtMouse.mjMOUSE_MOVE_H,
            dx,
            0.0,
            self.scn,
            self.pert,
        )
        mujoco.mjv_movePerturb(
            self.model,
            self.data,
            mujoco.mjtMouse.mjMOUSE_MOVE_V,
            0.0,
            dy,
            self.scn,
            self.pert,
        )
        mujoco.mjv_applyPerturbPose(self.model, self.data, self.pert, 0)

    def _select(self, xpos: float, ypos: float):
        """Ray-cast the cursor and return (bodyid, selpnt, geomid, flexid, skinid)."""
        relx, rely, aspect = self._cursor_to_viewport(xpos, ypos)
        mujoco.mjv_updateScene(
            self.model,
            self.data,
            self.opt,
            None,
            self.cam,
            mujoco.mjtCatBit.mjCAT_ALL,
            self.scn,
        )
        selpnt = np.zeros(3)
        geomid = np.array([-1], dtype=np.int32)
        flexid = np.array([-1], dtype=np.int32)
        skinid = np.array([-1], dtype=np.int32)
        bodyid = mujoco.mjv_select(
            self.model,
            self.data,
            self.opt,
            aspect,
            relx,
            rely,
            self.scn,
            selpnt,
            geomid,
            flexid,
            skinid,
        )
        return bodyid, selpnt, int(geomid[0]), int(flexid[0]), int(skinid[0])

    def _free_joint_for_body(self, bodyid: int):
        """Return (root_bodyid, jointid) for a free-joint body under ``bodyid``.

        A ray-cast can hit a child body of a free-joint object. Walk up the
        kinematic tree so the whole object moves together.
        """
        b = int(bodyid)
        while b > 0:
            if self.model.body_mocapid[b] >= 0:
                return -1, -1
            jnt_start = int(self.model.body_jntadr[b])
            jnt_num = int(self.model.body_jntnum[b])
            for j in range(jnt_start, jnt_start + jnt_num):
                if int(self.model.jnt_type[j]) == int(mujoco.mjtJoint.mjJNT_FREE):
                    return b, j
            b = int(self.model.body_parentid[b])
        return -1, -1

    @staticmethod
    def _primitive_world_half_extents(geom_type, size, rot):
        """World-axis half extents of a centered primitive with rotation ``rot``."""
        size = np.asarray(size, dtype=float)
        t = int(geom_type)
        if t == int(mujoco.mjtGeom.mjGEOM_SPHERE):
            r = float(size[0])
            return np.array([r, r, r])
        if t == int(mujoco.mjtGeom.mjGEOM_ELLIPSOID):
            return np.sqrt(np.sum((rot * size[None, :]) ** 2, axis=1))
        if t == int(mujoco.mjtGeom.mjGEOM_BOX):
            local = size
        elif t == int(mujoco.mjtGeom.mjGEOM_CYLINDER):
            local = np.array([size[0], size[0], size[1]])
        elif t == int(mujoco.mjtGeom.mjGEOM_CAPSULE):
            local = np.array([size[0], size[0], size[0] + size[1]])
        elif t == int(mujoco.mjtGeom.mjGEOM_PLANE):
            local = np.array([size[0], size[1], 0.0])
        else:
            r = float(np.max(size))
            return np.array([r, r, r])
        return np.abs(rot) @ local

    def _body_aabb(self, bodyid: int):
        """Return (world AABB center, world AABB half extents) for ``bodyid``."""
        g0 = int(self.model.body_geomadr[bodyid])
        gn = int(self.model.body_geomnum[bodyid])
        if gn <= 0:
            center = np.asarray(self.data.xpos[bodyid], dtype=float).copy()
            return center, np.zeros(3)
        xmin = np.full(3, np.inf)
        xmax = np.full(3, -np.inf)
        for gid in range(g0, g0 + gn):
            rot = np.asarray(self.data.geom_xmat[gid], dtype=float).reshape(3, 3)
            half = self._primitive_world_half_extents(
                int(self.model.geom_type[gid]),
                np.asarray(self.model.geom_size[gid], dtype=float),
                rot,
            )
            pos = np.asarray(self.data.geom_xpos[gid], dtype=float)
            xmin = np.minimum(xmin, pos - half)
            xmax = np.maximum(xmax, pos + half)
        return 0.5 * (xmin + xmax), 0.5 * (xmax - xmin)

    def _table_top_geometry(self):
        """Return tabletop AABB data, or ``None`` if no ``table_top`` geom."""
        gid = self._table_geom_id
        if gid < 0:
            return None
        rot = np.asarray(self.data.geom_xmat[gid], dtype=float).reshape(3, 3)
        half = self._primitive_world_half_extents(
            int(self.model.geom_type[gid]),
            np.asarray(self.model.geom_size[gid], dtype=float),
            rot,
        )
        pos = np.asarray(self.data.geom_xpos[gid], dtype=float)
        return {
            "center": pos,
            "half": half,
            "min_xy": pos[:2] - half[:2],
            "max_xy": pos[:2] + half[:2],
            "top_z": float(pos[2] + half[2]),
        }

    def _ray_from_viewport(self, relx: float, rely: float, aspect: float):
        """Compute a world-space perspective camera ray for a viewport point.

        ``self.scn.camera`` stores a stereo pair even when stereo rendering is
        off; the center camera is the average of the two eye placements, which
        matches the ray that ``mjv_select`` uses.
        """
        c0 = self.scn.camera[0]
        c1 = self.scn.camera[1]
        origin = 0.5 * (
            np.asarray(c0.pos, dtype=float) + np.asarray(c1.pos, dtype=float)
        )
        forward = np.asarray(c0.forward, dtype=float)
        up = np.asarray(c0.up, dtype=float)
        right = np.cross(forward, up)
        right /= max(float(np.linalg.norm(right)), 1e-12)
        up /= max(float(np.linalg.norm(up)), 1e-12)

        # ``frustum_top/bottom`` already include the active camera's field of
        # view, so this works for both the free camera (global fovy) and the
        # model's fixed cameras (which have their own fovy values).
        near = float(c0.frustum_near)
        top = float(c0.frustum_top)
        bottom = float(c0.frustum_bottom)
        if near > 1e-12 and (top - bottom) > 1e-12:
            tan_half = 0.5 * (top - bottom) / near
        else:
            fovy = np.deg2rad(float(self.model.vis.global_.fovy))
            tan_half = np.tan(0.5 * fovy)
        x_ndc = 2.0 * float(relx) - 1.0
        y_ndc = 2.0 * float(rely) - 1.0
        direction = (
            forward
            + right * (x_ndc * tan_half * float(aspect))
            + up * (y_ndc * tan_half)
        )
        direction /= max(float(np.linalg.norm(direction)), 1e-12)
        return origin, direction

    def _ray_plane_z(self, xpos: float, ypos: float, plane_z: float):
        """Intersect the cursor ray with the horizontal plane ``z = plane_z``."""
        relx, rely, aspect = self._cursor_to_viewport(xpos, ypos)
        origin, direction = self._ray_from_viewport(relx, rely, aspect)
        if abs(float(direction[2])) < 1e-8:
            return None
        t = (float(plane_z) - float(origin[2])) / float(direction[2])
        if t <= 0.0:
            return None
        return origin + t * direction

    def _pick_table_object(self, bodyid: int, hit_point, geomid: int):
        """Print/overlay the picked object and queue a grasp-and-lift request."""
        mujoco.mj_kinematics(self.model, self.data)
        center = np.asarray(self.data.xpos[bodyid], dtype=float).copy()
        _, half = self._body_aabb(bodyid)
        name = mujoco.mj_id2name(
            self.model, mujoco.mjtObj.mjOBJ_BODY, bodyid
        ) or f"body_{bodyid}"
        hit = np.asarray(hit_point, dtype=float).copy()
        geom_name = None
        if geomid >= 0:
            geom_name = mujoco.mj_id2name(
                self.model, mujoco.mjtObj.mjOBJ_GEOM, geomid
            ) or f"geom_{geomid}"

        self._table_pick_requests.append({
            "body_id": int(bodyid),
            "name": name,
            "center": center.copy(),
            "hit": hit,
            "half": np.asarray(half, dtype=float).copy(),
            "geom_name": geom_name,
        })

        # Place the marker just above the object so it is not hidden inside it.
        self._picked_pos = center + np.array([0.0, 0.0, float(half[2]) + 0.02])
        self._picked_text = (
            f"{name} center: "
            f"({center[0]:+.3f}, {center[1]:+.3f}, {center[2]:+.3f}) m"
            " -> right-arm grasp"
        )
        print(
            f"Left-click {name} (geom={geom_name}) -> right-arm grasp: "
            f"center=(x={center[0]:+.4f}, y={center[1]:+.4f}, z={center[2]:+.4f}) m | "
            f"hit=(x={hit[0]:+.4f}, y={hit[1]:+.4f}, z={hit[2]:+.4f}) m"
        )

    def _begin_object_drag(self, bodyid: int, xpos: float, ypos: float) -> bool:
        """Prepare right-drag translation of a free-joint tabletop object."""
        root_body, joint_id = self._free_joint_for_body(bodyid)
        if root_body < 0 or joint_id < 0:
            return False

        mujoco.mj_kinematics(self.model, self.data)
        center = np.asarray(self.data.xpos[root_body], dtype=float).copy()
        aabb_center, half = self._body_aabb(root_body)
        aabb_offset = aabb_center - center

        table = self._table_top_geometry()
        if table is not None:
            # Keep the object's lowest point at the tabletop surface.
            rest_z = float(table["top_z"] + half[2] - aabb_offset[2])
            lo = table["min_xy"] + half[:2] - aabb_offset[:2]
            hi = table["max_xy"] - half[:2] - aabb_offset[:2]
            bounds = (lo, hi) if np.all(lo <= hi) else None
        else:
            rest_z = float(center[2])
            bounds = None

        hit = self._ray_plane_z(xpos, ypos, rest_z)
        if hit is None:
            offset_xy = np.zeros(2)
        else:
            offset_xy = center[:2] - hit[:2]

        self._drag_object_body = root_body
        self._drag_object_qposadr = int(self.model.jnt_qposadr[joint_id])
        self._drag_object_dofadr = int(self.model.jnt_dofadr[joint_id])
        self._drag_object_name = (
            mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, root_body)
            or f"body_{root_body}"
        )
        self._drag_object_offset_xy = offset_xy
        self._drag_object_rest_z = rest_z
        self._drag_object_marker_z = float(half[2]) + 0.02
        self._drag_object_bounds = bounds
        self._picked_pos = center + np.array([0.0, 0.0, self._drag_object_marker_z])
        self._picked_text = f"drag {self._drag_object_name} on tabletop"
        return True

    def _drag_object_to(self, xpos: float, ypos: float):
        """Move the grabbed tabletop object inside the tabletop bounds."""
        if self._drag_object_body < 0:
            return
        hit = self._ray_plane_z(xpos, ypos, self._drag_object_rest_z)
        if hit is None:
            return

        target_xy = hit[:2] + self._drag_object_offset_xy
        if self._drag_object_bounds is not None:
            lo, hi = self._drag_object_bounds
            target_xy = np.minimum(np.maximum(target_xy, lo), hi)

        qadr = self._drag_object_qposadr
        self.data.qpos[qadr:qadr + 2] = target_xy
        self.data.qpos[qadr + 2] = self._drag_object_rest_z
        dofadr = self._drag_object_dofadr
        self.data.qvel[dofadr:dofadr + 6] = 0.0
        mujoco.mj_kinematics(self.model, self.data)

        center = np.asarray(
            self.data.xpos[self._drag_object_body], dtype=float
        ).copy()
        self._picked_pos = center + np.array(
            [0.0, 0.0, self._drag_object_marker_z]
        )
        self._picked_text = (
            f"{self._drag_object_name} center: "
            f"({center[0]:+.3f}, {center[1]:+.3f}, {center[2]:+.3f}) m"
        )

    def _end_object_drag(self):
        bodyid = self._drag_object_body
        dofadr = self._drag_object_dofadr
        if bodyid >= 0:
            if dofadr >= 0:
                self.data.qvel[dofadr:dofadr + 6] = 0.0
            center = np.asarray(self.data.xpos[bodyid], dtype=float).copy()
            print(
                f"Right-drag {self._drag_object_name}: "
                f"center=(x={center[0]:+.4f}, y={center[1]:+.4f}, z={center[2]:+.4f}) m"
            )
        self._drag_object_body = -1
        self._drag_object_qposadr = -1
        self._drag_object_dofadr = -1
        self._drag_object_name = ""
        self._drag_object_offset_xy = np.zeros(2)
        self._drag_object_bounds = None

    def _pick_coordinates(self, xpos: float, ypos: float):
        bodyid, selpnt, geomid, _, _ = self._select(xpos, ypos)
        if bodyid < 0:
            self._picked_pos = None
            self._picked_text = "picked: (no body hit)"
            print("Pick: no body hit")
            return

        # ``mjv_select`` fills ``selpnt`` with the intersection point in world
        # coordinates, so it can be printed and marked directly.
        world = np.asarray(selpnt, dtype=float)

        body_name = mujoco.mj_id2name(
            self.model, mujoco.mjtObj.mjOBJ_BODY, bodyid
        )
        geom_name = (
            mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, geomid)
            if geomid >= 0
            else None
        )
        self._picked_pos = world.copy()
        self._picked_text = (
            f"picked {body_name}: "
            f"({world[0]:+.3f}, {world[1]:+.3f}, {world[2]:+.3f})"
        )
        print(
            f"Pick body={body_name} geom={geom_name} geomid={geomid} "
            f"pos=({world[0]:+.4f}, {world[1]:+.4f}, {world[2]:+.4f})"
        )

    def _render(self) -> None:
        mujoco.mjv_updateScene(
            self.model,
            self.data,
            self.opt,
            None,
            self.cam,
            mujoco.mjtCatBit.mjCAT_ALL,
            self.scn,
        )
        if self._picked_pos is not None:
            self._add_marker(self.scn, self._picked_pos)

        fb_width, fb_height = glfw.get_framebuffer_size(self._window)
        viewport = mujoco.MjrRect(0, 0, fb_width, fb_height)
        mujoco.mjr_render(viewport, self.scn, self.context)

        title = (
            "LMB object: grasp + lift | RMB drag object: move | Shift+LMB: coord"
            if self._table_objects_enabled
            else "Shift+click: read coordinate"
        )
        detail = self._picked_text
        if self._table_objects_enabled and not detail:
            detail = (
                "Left-click object: print coord + right-arm grasp and lift | "
                "Right-drag object: move on table"
            )
        if detail:
            mujoco.mjr_overlay(
                mujoco.mjtFont.mjFONT_NORMAL,
                mujoco.mjtGridPos.mjGRID_TOPLEFT,
                viewport,
                title,
                detail,
                self.context,
            )

    @staticmethod
    def _add_marker(scn: mujoco.MjvScene, pos: np.ndarray) -> None:
        if scn.ngeom >= scn.maxgeom:
            return
        geom = scn.geoms[scn.ngeom]
        mujoco.mjv_initGeom(
            geom,
            mujoco.mjtGeom.mjGEOM_SPHERE,
            np.array([0.012, 0.0, 0.0]),
            np.asarray(pos, dtype=float),
            np.eye(3).flatten(),
            np.array([1.0, 0.1, 0.1, 1.0], dtype=np.float32),
        )
        scn.ngeom += 1
