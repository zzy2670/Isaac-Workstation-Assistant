"""Typed boundary for Isaac Sim callbacks; no Isaac SDK or simulator truth enters the VLM."""

from __future__ import annotations

from dataclasses import dataclass


import numpy as np


class BridgeError(RuntimeError):
    pass


@dataclass(frozen=True)
class RobotState:
    ee_pose: np.ndarray  # robot BASE frame, metres, quaternion xyzw
    gripper_width: float  # full finger opening in metres

    def validate(self):
        p = np.asarray(self.ee_pose, dtype=float)
        if p.shape != (7,) or not np.isfinite(p).all():
            raise BridgeError("ee_pose must be seven finite numbers")
        if abs(np.linalg.norm(p[3:]) - 1) > 1e-3:
            raise BridgeError("ee_pose quaternion must be normalized xyzw")
        if not np.isfinite(self.gripper_width) or self.gripper_width < 0:
            raise BridgeError("gripper_width must be finite nonnegative metres")


@dataclass(frozen=True)
class Observation:
    observation_id: int
    captured_ns: int  # time.monotonic_ns, same process clock as executor
    agentview_ns: int
    wrist_ns: int
    completed_command_id: int
    agentview: np.ndarray  # RGB uint8 HWC
    wrist: np.ndarray
    state: RobotState
    agentview_hd: np.ndarray | None = None
    wrist_hd: np.ndarray | None = None


@dataclass(frozen=True)
class Feedback:
    command_id: int
    status: str  # completed | blocked | timeout | error
    finished_ns: int
    state: RobotState
    detail: str = ""
