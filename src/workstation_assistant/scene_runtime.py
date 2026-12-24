"""Load the workstation in a USD session layer and initialize its 60 Hz controller."""

import numpy as np


def optical_orientation(position, target, up):
    from scipy.spatial.transform import Rotation

    z = np.asarray(position) - np.asarray(target)
    z = z / np.linalg.norm(z)
    x = np.cross(np.asarray(up, dtype=float), z)
    x = x / np.linalg.norm(x)
    y = np.cross(z, x)
    q = Rotation.from_matrix(np.column_stack([x, y, z])).as_quat()
    return q[[3, 0, 1, 2]]


class SceneRuntime:
    def __init__(
        self,
        app,
        scene,
        dock=(2.3, 1.12),
        resolution=(640, 480),
        local_cup_fixture=False,
        plated_initial=False,
        contact_reports=False,
        filter_fixed_mount_overlap=False,
        preplated_centered=False,
        preplated_x_offset_m=-0.075,
        cup_handle_edge_fixture=False,
    ):
        import omni.usd
        from pxr import Gf, UsdPhysics, UsdShade, UsdGeom, PhysxSchema
        from isaacsim.core.api import World
        from isaacsim.core.prims import SingleArticulation, SingleRigidPrim
        from isaacsim.robot.manipulators.examples.franka.kinematics_solver import (
            KinematicsSolver,
        )
        from .timestamped_camera import TimestampedCamera as Camera

        if not omni.usd.get_context().open_stage(str(scene)):
            raise RuntimeError("Cannot load native scene")
        for _ in range(20):
            app.update()
        self.stage = omni.usd.get_context().get_stage()
        if not self.stage.GetPrimAtPath("/World/OfficialRobot/world"):
            raise RuntimeError(
                "Robot reference unresolved. Mount the RidgebackFranka asset tree as described in scenes/README.md."
            )
        self.stage.SetEditTarget(self.stage.GetSessionLayer())
        self.adaptations = []
        self.deadline = None
        robot_prim = self.stage.GetPrimAtPath("/World/OfficialRobot")
        robot_prim.GetAttribute("xformOp:translate").Set(
            Gf.Vec3d(dock[0], dock[1] - 0.3, 0.0)
        )
        # The asset's virtual world link is floating in the delivered scene.
        # Anchor that link; its native XY/yaw joints then move the real chassis.
        virtual_world = self.stage.GetPrimAtPath("/World/OfficialRobot/world")
        matrix = UsdGeom.XformCache().GetLocalToWorldTransform(virtual_world)
        trans = matrix.ExtractTranslation()
        rot = matrix.ExtractRotationQuat()
        anchor = UsdPhysics.FixedJoint.Define(
            self.stage, "/World/OfficialRobot/world/integration_world_anchor"
        )
        anchor.CreateBody1Rel().SetTargets([virtual_world.GetPath()])
        anchor.CreateLocalPos0Attr(Gf.Vec3f(*trans))
        anchor.CreateLocalPos1Attr(Gf.Vec3f(0, 0, 0))
        anchor.CreateLocalRot0Attr(
            Gf.Quatf(rot.GetReal(), Gf.Vec3f(rot.GetImaginary()))
        )
        anchor.CreateLocalRot1Attr(Gf.Quatf(1.0))
        self.adaptations.append(
            {
                "component": "mobile articulation root",
                "change": "fixed the asset virtual world link to simulation world; native planar joints remain actuated",
                "initial_panda_base_xy": list(dock),
                "reason": "prevent joint motion being absorbed by floating empty root; navigation must move chassis without teleporting",
            }
        )
        # Original back-row items are outside the mobile arm's vertical-grasp
        # workspace. Bring only the banana/plates 17.5 cm towards the table edge.
        for name in ["Banana", "PlateBlue", "PlateWhite"]:
            attr = self.stage.GetPrimAtPath("/World/Props/" + name).GetAttribute(
                "xformOp:translate"
            )
            old = attr.Get()
            new = Gf.Vec3d(old[0], old[1] - 0.175, old[2])
            attr.Set(new)
            self.adaptations.append(
                {
                    "object": name,
                    "old": list(old),
                    "new": list(new),
                    "reason": "reachable top-down grasp; runtime session only",
                }
            )
        if plated_initial:
            plate = (
                self.stage.GetPrimAtPath("/World/Props/PlateBlue")
                .GetAttribute("xformOp:translate")
                .Get()
            )
            attr = self.stage.GetPrimAtPath("/World/Props/Banana").GetAttribute(
                "xformOp:translate"
            )
            old = attr.Get()
            new = Gf.Vec3d(
                plate[0] + preplated_x_offset_m,
                plate[1] + (-0.009 if preplated_centered else 0.025),
                plate[2] + 0.032,
            )
            attr.Set(new)
            self.adaptations.append(
                {
                    "object": "Banana",
                    "old": list(old),
                    "new": list(new),
                    "reason": "pre-plated transport fixture",
                }
            )
        if local_cup_fixture:
            for name, xy in [("MugBlue", (-2.25, 1.25)), ("MugWhite", (-1.75, 1.25))]:
                attr = self.stage.GetPrimAtPath("/World/Props/" + name).GetAttribute(
                    "xformOp:translate"
                )
                old = attr.Get()
                new = Gf.Vec3d(xy[0], xy[1], old[2])
                attr.Set(new)
                self.adaptations.append(
                    {
                        "object": name,
                        "old": list(old),
                        "new": list(new),
                        "reason": "fixed-base local manipulation fixture",
                    }
                )
        if cup_handle_edge_fixture:
            prim = self.stage.GetPrimAtPath("/World/Props/MugBlue")
            attr = prim.GetAttribute("xformOp:translate")
            old = attr.Get()
            new = Gf.Vec3d(old[0], 1.325, old[2])
            attr.Set(new)
            UsdGeom.Xformable(prim).AddRotateZOp().Set(-90.0)
            self.adaptations.append(
                {
                    "object": "MugBlue",
                    "old": list(old),
                    "new": list(new),
                    "initial_yaw_degrees": -90.0,
                    "reason": "initial source-table front-edge staging with handle facing robot; cup body remains fully supported on original source table; no runtime teleport or attachment",
                }
            )
        grip_mat = UsdShade.Material.Define(
            self.stage, "/World/Integration/GripperRubber"
        )
        surface = UsdPhysics.MaterialAPI.Apply(grip_mat.GetPrim())
        surface.CreateStaticFrictionAttr(1.2)
        surface.CreateDynamicFrictionAttr(1.0)
        surface.CreateRestitutionAttr(0.0)
        for prim in self.stage.Traverse():
            path = str(prim.GetPath())
            if path.startswith(
                ("/World/OfficialRobot/", "/World/Props/")
            ) and prim.HasAPI(UsdPhysics.RigidBodyAPI):
                api = PhysxSchema.PhysxRigidBodyAPI.Apply(prim)
                api.CreateSolverPositionIterationCountAttr(32)
                api.CreateSolverVelocityIterationCountAttr(8)
            if (
                path.startswith("/World/Props/")
                or (path.startswith("/World/OfficialRobot/") and "finger" in path)
            ) and prim.HasAPI(UsdPhysics.CollisionAPI):
                api = PhysxSchema.PhysxCollisionAPI.Apply(prim)
                api.CreateContactOffsetAttr(0.001)
                api.CreateRestOffsetAttr(0.0)
            if path.startswith("/World/OfficialRobot/") and "finger" in path:
                if prim.IsA(UsdPhysics.Joint):
                    drive = UsdPhysics.DriveAPI.Get(prim, "linear")
                    if drive:
                        drive.CreateMaxForceAttr(40.0)
                        drive.CreateStiffnessAttr(4000.0)
                        drive.CreateDampingAttr(100.0)
                if prim.HasAPI(UsdPhysics.CollisionAPI):
                    UsdShade.MaterialBindingAPI.Apply(prim).Bind(
                        grip_mat, UsdShade.Tokens.weakerThanDescendants, "physics"
                    )
            if (
                path.startswith("/World/OfficialRobot/")
                and "dummy_base_" in prim.GetName()
                and prim.IsA(UsdPhysics.Joint)
            ):
                axis = "angular" if "revolute" in prim.GetName() else "linear"
                drive = UsdPhysics.DriveAPI.Get(prim, axis)
                if drive:
                    drive.CreateStiffnessAttr(20000.0)
                    drive.CreateDampingAttr(2000.0)
                    drive.CreateMaxForceAttr(20000.0)
        self.adaptations.append(
            {
                "component": "finger actuators and pads",
                "max_force_N": 40,
                "stiffness_N_m": 4000,
                "damping": 100,
                "pad_static_friction": 1.2,
                "pad_dynamic_friction": 1.0,
                "reason": "compliant physical grip; no attachment or disabled object collisions",
            }
        )
        self.adaptations.append(
            {
                "component": "thin-object physical contacts",
                "robot_and_prop_position_solver_iterations": 32,
                "velocity_solver_iterations": 8,
                "finger_and_prop_contact_offset_m": 0.001,
                "rest_offset_m": 0.0,
                "reason": "resolve thin-object contact and gripper settling with finer collision margins; success criteria unchanged",
            }
        )
        self.contact_report_paths = []
        if filter_fixed_mount_overlap:
            from .manipulation_contacts import configure_fixed_mount_filter

            self.adaptations.append(configure_fixed_mount_filter(self.stage))
        if contact_reports:
            from .contact_diagnostics import configure_contact_reporting

            self.contact_report_paths = configure_contact_reporting(self.stage)
        self.world = World(
            physics_dt=1 / 60,
            rendering_dt=1 / 60,
            stage_units_in_meters=1.0,
            physics_prim_path="/World/Physics",
        )
        self.robot = self.world.scene.add(
            SingleArticulation(
                prim_path="/World/OfficialRobot", name="integration_robot"
            )
        )
        self.frame_clock = {}
        self.front = Camera(
            prim_path="/World/Integration/AgentView",
            name="integration_front",
            resolution=resolution,
            frame_clock=self.frame_clock,
        )
        # View from the far side: base +X goes DOWN, base -Y goes LEFT.
        self.point_front_at_table((-2.0, 1.60) if local_cup_fixture else (2.3, 1.60))
        self.wrist = Camera(
            prim_path="/World/OfficialRobot/panda_hand/integration_eye",
            name="integration_wrist",
            resolution=resolution,
            frame_clock=self.frame_clock,
        )
        self.world.reset()
        self.base = SingleRigidPrim(
            "/World/OfficialRobot/panda_link0", name="integration_base_readback"
        )
        self.base.initialize()
        self.solver = KinematicsSolver(self.robot)
        self.sync_base()
        self.front.initialize()
        self.wrist.initialize()
        for _ in range(60):
            self.world.step(render=True)
        self.sync_base()
        self.calibrate_wrist()
        for _ in range(20):
            self.world.step(render=True)

    def sync_base(self):
        p, q = self.base.get_world_pose()
        self.solver.get_kinematics_solver().set_robot_base_pose(p, q)

    def point_front_at_table(self, center_xy):
        center = np.asarray(center_xy, dtype=float)
        pos = np.array([center[0], center[1] + 0.90, 2.35])
        target = np.array([center[0], center[1], 0.78])
        self.front.set_world_pose(
            pos, optical_orientation(pos, target, [0, 0, 1]), camera_axes="usd"
        )
        self.front.prim.GetAttribute("focalLength").Set(18.0)

    def calibrate_wrist(self):
        self.sync_base()
        ee, _ = self.solver.compute_end_effector_pose()
        # A virtual orthographic hand camera removes XY/height parallax. Its near
        # plane excludes the palm/proximal arm while retaining fingertips/table.
        # This is explicitly a simulator inspection camera, with a fixed inspection span.
        pos = ee + np.array([0, 0, 0.50])
        self.wrist.set_world_pose(
            pos, np.array([0.0, 0.0, 0.0, 1.0]), camera_axes="usd"
        )
        self.wrist.prim.GetAttribute("projection").Set("orthographic")
        self.wrist.prim.GetAttribute("horizontalAperture").Set(4.5)
        self.wrist.prim.GetAttribute("verticalAperture").Set(3.375)
        self.wrist.set_clipping_range(0.46, 1000.0)
        self.camera_configuration = {
            "agentview": "far-side perspective, aligned with original primitive image directions",
            "wrist": "robot-attached orthographic virtual inspection camera",
            "wrist_span_m": [0.45, 0.3375],
            "near_clip_m": 0.46,
            "camera_height_above_tcp_m": 0.50,
            "note": "near clipping removes palm self-occlusion from this render only; physical robot/object collisions remain enabled",
        }

    def move_world(self, xyz, quaternion_wxyz=None, steps=180):
        xyz = np.asarray(xyz, dtype=float)
        self.sync_base()
        action, ok = self.solver.compute_inverse_kinematics(
            np.array(xyz, dtype=float),
            quaternion_wxyz,
            position_tolerance=0.003,
            orientation_tolerance=0.06,
        )
        if not ok:
            return {"ik": False, "target": xyz.tolist()}
        self.robot.apply_action(action)
        for _ in range(steps):
            if self.deadline is not None:
                import time

                if time.monotonic() >= self.deadline:
                    raise TimeoutError("Task exceeded deadline during arm motion")
            self.world.step(render=False)
        self.sync_base()
        p, r = self.solver.compute_end_effector_pose()
        return {
            "ik": True,
            "target": xyz.tolist(),
            "actual": p.tolist(),
            "error_m": float(np.linalg.norm(p - xyz)),
        }

    def save_views(self, directory, prefix):
        from PIL import Image

        for _ in range(10):
            self.world.step(render=True)
        for name, cam in [("front", self.front), ("wrist", self.wrist)]:
            rgba = cam.get_rgba()
            if rgba is None or not len(rgba):
                raise RuntimeError("camera not ready: " + name)
            Image.fromarray(np.asarray(rgba, dtype=np.uint8)[:, :, :3]).save(
                directory / (prefix + "_" + name + ".png")
            )

    def move_linear_world(self, xyz, quaternion_wxyz, step_m=0.01):
        self.sync_base()
        start, _ = self.solver.compute_end_effector_pose()
        xyz = np.asarray(xyz, dtype=float)
        count = max(1, int(np.ceil(np.linalg.norm(xyz - start) / step_m)))
        result = None
        for point in np.linspace(start, xyz, count + 1)[1:]:
            result = self.move_world(point, quaternion_wxyz, steps=24)
            if not result.get("ik"):
                return result
        for _ in range(90):
            if self.deadline is not None:
                import time

                if time.monotonic() >= self.deadline:
                    raise TimeoutError("Task exceeded deadline during arm settling")
            self.world.step(render=False)
        self.sync_base()
        actual, _ = self.solver.compute_end_effector_pose()
        return {
            "ik": True,
            "target": xyz.tolist(),
            "actual": actual.tolist(),
            "error_m": float(np.linalg.norm(actual - xyz)),
            "cartesian_waypoints": count,
        }
