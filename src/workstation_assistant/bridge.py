"""Experimental Show-Harness RobotBridge for an already running Isaac Sim world.

This module does not start the simulator or connect a model. Callers must verify
camera views, coordinate conventions and collision safety before running a task.
"""

import time
import numpy as np
from fractions import Fraction
from scipy.spatial.transform import Rotation, Slerp
from .types import RobotState, Observation, Feedback
from isaacsim.core.prims import SingleRigidPrim
from isaacsim.core.utils.types import ArticulationAction


class IsaacSceneBridge:
    def __init__(self, world, robot, solver, front_camera, wrist_camera, deadline=None):
        self.world, self.robot, self.solver = world, robot, solver
        self.front, self.wrist = front_camera, wrist_camera
        self.base = SingleRigidPrim(
            "/World/OfficialRobot/panda_link0", name="bridge_base_readback"
        )
        self.base.initialize()
        self.completed_id = 0
        self.observation_id = 0
        self.video_writer = None
        self.last_camera_frame = -1
        self.deadline = deadline
        self.physics_steps = 0
        self.last_finish_frame = -1
        self.evaluation_hook = None
        self.cartesian_time_profile = "quintic"
        self.cartesian_speed_limit_m_s = 0.04
        self.cartesian_angular_speed_limit_rad_s = 0.1
        self.fingers = np.array(
            [
                robot.dof_names.index("panda_finger_joint1"),
                robot.dof_names.index("panda_finger_joint2"),
            ],
            dtype=np.int32,
        )
        self.arm_joints = np.array(
            [robot.dof_names.index("panda_joint" + str(i)) for i in range(1, 8)],
            dtype=np.int32,
        )
        self.hand_body = SingleRigidPrim(
            "/World/OfficialRobot/panda_hand", name="bridge_gripper_hand_readback"
        )
        self.finger_bodies = [
            SingleRigidPrim(
                "/World/OfficialRobot/panda_" + side + "finger",
                name="bridge_gripper_" + side + "_readback",
            )
            for side in ("left", "right")
        ]
        self.hand_body.initialize()
        for body in self.finger_bodies:
            body.initialize()

    def _base_pose(self):
        p, q = self.base.get_world_pose()
        q = np.asarray(q)
        return np.asarray(p), Rotation.from_quat(q[[1, 2, 3, 0]])

    def _ee_world(self):
        p, r = self._base_pose()
        q = r.as_quat()
        self.solver.get_kinematics_solver().set_robot_base_pose(p, q[[3, 0, 1, 2]])
        xyz, matrix = self.solver.compute_end_effector_pose()
        return np.asarray(xyz), Rotation.from_matrix(matrix)

    def get_robot_state(self):
        bp, br = self._base_pose()
        p, r = self._ee_world()
        local_p = br.inv().apply(p - bp)
        local_q = (br.inv() * r).as_quat()
        raw = np.asarray(self.robot.get_joint_positions()[self.fingers], dtype=float)
        if not np.isfinite(raw).all() or raw.min() < -0.001 or raw.max() > 0.045:
            raise RuntimeError("Invalid physical finger positions: " + repr(raw))
        width = float(np.maximum(raw, 0).sum())
        return RobotState(np.r_[local_p, local_q], width)

    def _tick(self, render=False):
        if self.deadline is not None and time.monotonic() >= self.deadline:
            raise TimeoutError("Episode exceeded 300-second wall-clock deadline")
        record = self.video_writer is not None and (self.physics_steps + 1) % 6 == 0
        self.world.step(render=render or record)
        self.physics_steps += 1
        if self.evaluation_hook is not None and self.physics_steps % 6 == 0:
            self.evaluation_hook()
        if record:
            frame = self.front.get_rgba()
            if frame is not None and len(frame):
                self.video_writer.write(
                    np.asarray(frame, dtype=np.uint8)[:, :, :3][:, :, ::-1].copy()
                )

    @staticmethod
    def _frame(camera):
        frame = camera.get_current_frame().get("rendering_frame", 0)
        if isinstance(frame, dict):
            return Fraction(
                frame["referenceTimeNumerator"], frame["referenceTimeDenominator"]
            )
        return Fraction(frame)

    def get_observation(self):
        # A render update immediately precedes both reads. Do not substitute USD
        # object poses for visual observations.
        barrier = max(
            self._frame(self.front), self._frame(self.wrist), self.last_camera_frame
        )
        render_started_ns = time.monotonic_ns()
        for _ in range(6):
            self._tick(render=True)
        ff = self._frame(self.front)
        wf = self._frame(self.wrist)
        if ff <= barrier or wf <= barrier or ff != wf:
            raise RuntimeError(
                f"Camera frame sync/freshness not verified: front={ff}, wrist={wf}"
            )
        fs = self.front.read_snapshot()
        ws = self.wrist.read_snapshot()
        if fs["frame"] != ff or ws["frame"] != wf:
            raise RuntimeError("Pixels do not belong to the checked rendered frame")
        front = fs["rgb"].copy()
        wrist = ws["rgb"].copy()
        if self._frame(self.front) != ff or self._frame(self.wrist) != wf:
            raise RuntimeError("Camera metadata changed while reading pixel pair")
        self.last_camera_frame = ff
        self.observation_id += 1
        # Both sensors and state belong to one frozen simulation frame. Map that
        # exposure once to monotonic time; pixel delivery times remain separate.
        ft = fs["simulation_frame_monotonic_ns"]
        wt = ws["simulation_frame_monotonic_ns"]
        if ft != wt:
            raise RuntimeError(
                "Same rendered frame has conflicting simulation exposure clocks"
            )
        return Observation(
            self.observation_id,
            ft,
            ft,
            wt,
            self.completed_id,
            front,
            wrist,
            self.get_robot_state(),
        )

    def execute_pose(self, command_id, pose7):
        pose = np.asarray(pose7, dtype=float)
        before = self.get_robot_state().ee_pose.copy()
        bp, br = self._base_pose()
        start_xyz, start_rotation = self._ee_world()
        xyz = bp + br.apply(pose[:3])
        q = (br * Rotation.from_quat(pose[3:])).as_quat()
        # Preserve the commanded Cartesian primitive instead of allowing a large
        # curved joint-space swing near a narrow object.
        distance = float(np.linalg.norm(xyz - start_xyz))
        if self.cartesian_time_profile == "quintic":
            # Same commanded endpoint and straight Cartesian path, with zero
            # endpoint velocity/acceleration instead of 5-mm target jumps.
            rotation_distance = float(
                (start_rotation.inv() * Rotation.from_quat(q)).magnitude()
            )
            linear_limit = float(self.cartesian_speed_limit_m_s)
            angular_limit = float(self.cartesian_angular_speed_limit_rad_s)
            if (
                not np.isfinite([linear_limit, angular_limit]).all()
                or min(linear_limit, angular_limit) <= 0
            ):
                raise ValueError("Cartesian speed limits must be finite and positive")
            duration = max(
                0.4,
                1.875 * distance / linear_limit,
                1.875 * rotation_distance / angular_limit,
            )
            count = max(2, int(np.ceil(duration / self.world.get_physics_dt())))
            u = np.linspace(0.0, 1.0, count + 1)[1:]
            fractions = 10 * u**3 - 15 * u**4 + 6 * u**5
            points = start_xyz + (xyz - start_xyz) * fractions[:, None]
            rotations = Slerp(
                [0.0, 1.0], Rotation.from_quat([start_rotation.as_quat(), q])
            )(fractions).as_quat()
            steps_per_point = 1
            position_tolerance = 0.0002
        elif self.cartesian_time_profile == "linear":
            count = max(1, int(np.ceil(distance / 0.005)))
            points = np.linspace(start_xyz, xyz, count + 1)[1:]
            rotations = np.tile(q, (len(points), 1))
            steps_per_point = 6
            position_tolerance = 0.002
        else:
            raise ValueError("Unknown Cartesian time profile")
        for point, waypoint_q in zip(points, rotations):
            self._ee_world()
            action, ok = self.solver.compute_inverse_kinematics(
                point,
                waypoint_q[[3, 0, 1, 2]],
                position_tolerance=position_tolerance,
                orientation_tolerance=0.06,
            )
            if not ok:
                self.completed_id = command_id
                self.robot.apply_action(
                    ArticulationAction(joint_positions=self.robot.get_joint_positions())
                )
                return Feedback(
                    command_id,
                    "error",
                    time.monotonic_ns(),
                    self.get_robot_state(),
                    "Cartesian waypoint IK did not converge; motion stopped",
                )
            self.robot.apply_action(action)
            for i in range(steps_per_point):
                self._tick(
                    render=self.video_writer is not None
                    and steps_per_point > 1
                    and i == steps_per_point - 1
                )
        settled = 0
        for i in range(180):
            self._tick(render=self.video_writer is not None and i % 6 == 0)
            if i % 6 == 5:
                state = self.get_robot_state()
                error = float(np.linalg.norm(state.ee_pose[:3] - pose[:3]))
                angular = float(
                    (
                        Rotation.from_quat(state.ee_pose[3:]).inv()
                        * Rotation.from_quat(pose[3:])
                    ).magnitude()
                )
                speed = float(
                    np.max(np.abs(self.robot.get_joint_velocities()[self.arm_joints]))
                )
                settled = (
                    settled + 1
                    if error < 0.004 and angular < 0.10 and speed < 0.05
                    else 0
                )
                if settled >= 3:
                    break
        state = self.get_robot_state()
        error = float(np.linalg.norm(state.ee_pose[:3] - pose[:3]))
        angular = float(
            (
                Rotation.from_quat(state.ee_pose[3:]).inv()
                * Rotation.from_quat(pose[3:])
            ).magnitude()
        )
        self.completed_id = command_id
        downward = (
            pose[2] < before[2] - 0.001
            and np.linalg.norm(pose[:2] - before[:2]) < 0.002
        )
        status = "completed" if settled >= 3 else ("blocked" if downward else "error")
        return Feedback(
            command_id,
            status,
            time.monotonic_ns(),
            state,
            f"position error {error:.4f} m, angular error {angular:.3f} rad",
        )

    def execute_gripper(self, command_id, close):
        # ACK means the commanded motion stopped, never that an object was grasped.
        target = 0.0 if close else 0.04
        dt = float(self.world.get_physics_dt())
        if not np.isfinite(dt) or dt <= 0:
            raise RuntimeError("Invalid physics timestep for gripper feedback")
        initial = np.asarray(
            self.robot.get_joint_positions()[self.fingers], dtype=float
        )
        if initial.shape != (2,) or not np.isfinite(initial).all():
            raise RuntimeError("Invalid initial finger joint positions")
        self.last_gripper_samples = []
        window_samples = int(np.ceil(0.3 / dt)) + 1
        settled = False

        def sample(phase):
            q = np.asarray(self.robot.get_joint_positions()[self.fingers], dtype=float)
            hp, hq = self.hand_body.get_world_pose()
            hp, hq = np.asarray(hp, dtype=float), np.asarray(hq, dtype=float)
            if (
                q.shape != (2,)
                or hp.shape != (3,)
                or hq.shape != (4,)
                or not np.isfinite(np.r_[q, hp, hq]).all()
                or np.linalg.norm(hq) < 1e-9
            ):
                raise RuntimeError("Invalid physical gripper pose or joint position")
            inverse = Rotation.from_quat(hq[[1, 2, 3, 0]]).inv()
            finger_world = []
            for body in self.finger_bodies:
                fp, fq = body.get_world_pose()
                fp, fq = np.asarray(fp, dtype=float), np.asarray(fq, dtype=float)
                if (
                    fp.shape != (3,)
                    or fq.shape != (4,)
                    or not np.isfinite(np.r_[fp, fq]).all()
                    or np.linalg.norm(fq) < 1e-9
                ):
                    raise RuntimeError("Invalid physical finger rigid-body pose")
                finger_world.append(fp)
            local = inverse.apply(np.asarray(finger_world) - hp)
            api = np.asarray(
                self.robot.get_joint_velocities()[self.fingers], dtype=float
            )
            if api.shape != (2,):
                raise RuntimeError("Invalid API finger velocity shape")
            row = {
                "physics_step": self.physics_steps,
                "phase": phase,
                "positions_m": q.tolist(),
                "finger_positions_relative_hand_m": local.tolist(),
                "api_velocity_m_s": [float(v) if np.isfinite(v) else None for v in api],
                "width_m": float(np.maximum(q, 0).sum()),
            }
            self.last_gripper_samples.append(row)
            return row

        for i, fraction in enumerate(np.linspace(0, 1, 80)):
            self.robot.apply_action(
                ArticulationAction(
                    joint_positions=initial * (1 - fraction) + target * fraction,
                    joint_indices=self.fingers,
                )
            )
            self._tick(render=self.video_writer is not None and i % 6 == 0)
            sample("command")
        for i in range(300):
            self._tick(render=self.video_writer is not None and i % 6 == 0)
            row = sample("settle")
            window = self.last_gripper_samples[-window_samples:]
            if len(window) < window_samples or any(
                b["physics_step"] - a["physics_step"] != 1
                for a, b in zip(window, window[1:])
            ):
                continue
            q = np.asarray([x["positions_m"] for x in window])
            fingers = np.asarray(
                [x["finger_positions_relative_hand_m"] for x in window]
            )
            q_range = float(np.max(np.ptp(q, axis=0)))
            finger_range = float(
                np.max(
                    np.linalg.norm(
                        fingers[:, None, :, :] - fingers[None, :, :, :], axis=3
                    )
                )
            )
            q_speed = float(np.max(np.abs(np.diff(q, axis=0))) / dt)
            finger_speed = float(
                np.max(np.linalg.norm(np.diff(fingers, axis=0), axis=2)) / dt
            )
            row.update(
                window_sim_s=(window[-1]["physics_step"] - window[0]["physics_step"])
                * dt,
                joint_window_range_m=q_range,
                finger_window_range_m=finger_range,
                joint_max_step_speed_m_s=q_speed,
                finger_max_step_speed_m_s=finger_speed,
            )
            stationary = (
                q_range < 0.0002
                and finger_range < 0.0002
                and q_speed < 0.002
                and finger_speed < 0.002
            )
            if stationary and (close or row["width_m"] >= 0.075):
                settled = True
                break
        state = self.get_robot_state()
        self.completed_id = command_id
        status = "completed" if settled else "error"
        detail = (
            "finger motion stopped; ACK does not establish a grasp"
            if settled
            else "finger motion did not settle within five simulated seconds"
        )
        detail += "; last measured sample=" + repr(
            self.last_gripper_samples[-1] if self.last_gripper_samples else None
        )
        return Feedback(command_id, status, time.monotonic_ns(), state, detail)

    def stop(self):
        current = np.asarray(self.robot.get_joint_positions(), dtype=float)
        self.robot.apply_action(
            ArticulationAction(
                joint_positions=current, joint_velocities=np.zeros_like(current)
            )
        )
        for _ in range(6):
            self.world.step(render=False)
