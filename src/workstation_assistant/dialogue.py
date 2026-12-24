"""One dialogue per delivery. Only the latest ready revision can be consumed."""

from copy import deepcopy
from threading import RLock

from .planner import resolve_turn, SCHEMA
from .validation import validate_decision


class Dialogue:
    def __init__(self, slots=("target_kind", "target_color", "destination")):
        self.slots = tuple(slots)
        if not self.slots or not set(self.slots) <= set(SCHEMA["properties"]):
            raise ValueError("Expected decision slot names")
        self._history = []
        self._lock = RLock()
        self._locked = False

    @property
    def history(self):
        with self._lock:
            return deepcopy(self._history)

    def turn(self, client, text, front, wrist):
        with self._lock:
            history = self.history
            decision = resolve_turn(
                client,
                text,
                front,
                wrist,
                history,
                history[-1]["model_decision"] if history else None,
            )
            self.record(text, decision)
            return decision

    def record(self, text, decision):
        with self._lock:
            d = deepcopy(validate_decision(decision, SCHEMA))
            if self._locked or not text.strip():
                raise ValueError("Locked task or empty transcript")
            if d["revision"] < 0 or (d["should_execute"] and d["status"] != "ready"):
                raise ValueError("Invalid execution request")
            if self._history:
                prev = self._history[-1]["model_decision"]
                # Clarification fills a slot within the same revision. A
                # correction to an executable request must invalidate its ticket.
                if d["revision"] < prev["revision"] + int(prev["status"] == "ready"):
                    raise ValueError("Stale revision")
            self._history.append({"recognized_text": text, "model_decision": d})

    def recall(self, slot="target_color"):
        """Read pending memory without acquiring permission to move."""
        with self._lock:
            return self._history[-1]["model_decision"][slot] if self._history else ""

    def dispatch(self, revision, executor):
        with self._lock:
            if self._locked or not self._history or type(revision) is not int:
                raise ValueError("No eligible task")
            d = self._history[-1]["model_decision"]
            if (
                d["revision"] != revision
                or d["status"] != "ready"
                or not d["should_execute"]
                or not all(isinstance(d[k], str) and d[k].strip() for k in self.slots)
            ):
                raise ValueError("Task incomplete or superseded")
            self._locked = True
        result = executor(deepcopy(d))
        return isinstance(result, dict) and result.get("physical_success") is True
