"""Associate actual Isaac NEW_FRAME callbacks with the pixels they deliver."""

import time
import numpy as np
from fractions import Fraction
from isaacsim.sensors.camera import Camera


class TimestampedCamera(Camera):
    def __init__(self, *args, frame_clock=None, **kwargs):
        self.ready_snapshot = None
        self.frame_clock = frame_clock if frame_clock is not None else {}
        super().__init__(*args, **kwargs)

    def _data_acquisition_callback(self, event):
        event_ns = time.monotonic_ns()
        old = repr(self.get_current_frame().get("rendering_frame", 0))
        super()._data_acquisition_callback(event)
        raw = self.get_current_frame().get("rendering_frame", 0)
        if repr(raw) == old:
            return
        rgba = self.get_rgba()
        if rgba is None or not len(rgba):
            return
        frame = (
            Fraction(raw["referenceTimeNumerator"], raw["referenceTimeDenominator"])
            if isinstance(raw, dict)
            else Fraction(raw)
        )
        pixels = np.asarray(rgba, dtype=np.uint8)[:, :, :3].copy()
        exposure_ns = self.frame_clock.setdefault(frame, event_ns)
        self.ready_snapshot = {
            "frame": frame,
            "simulation_frame_monotonic_ns": exposure_ns,
            "ready_ns": time.monotonic_ns(),
            "rgb": pixels,
        }
        if len(self.frame_clock) > 256:
            for key in sorted(self.frame_clock)[:-128]:
                self.frame_clock.pop(key, None)

    def read_snapshot(self):
        if self.ready_snapshot is None:
            raise RuntimeError("No timestamped camera frame available")
        return self.ready_snapshot
