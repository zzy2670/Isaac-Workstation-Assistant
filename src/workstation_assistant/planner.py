"""Language interaction before the original manipulation runner is dispatched.

The VLM sees live RGB, the actual ASR text and dialogue history. No USD object
identity, object pose, expected test answer or scorer output enters its prompt.
"""

import json
from .validation import validate_decision

SCHEMA = {
    "type": "object",
    "properties": {
        "status": {
            "type": "string",
            "enum": ["needs_clarification", "ready", "not_found", "wait", "cancelled"],
        },
        "intent": {"type": "string"},
        "target_kind": {"type": "string"},
        "target_color": {"type": "string"},
        "container_color": {"type": "string"},
        "destination": {"type": "string"},
        "revision": {"type": "integer"},
        "assistant_message": {"type": "string"},
        "should_execute": {"type": "boolean"},
    },
    "required": [
        "status",
        "intent",
        "target_kind",
        "target_color",
        "container_color",
        "destination",
        "revision",
        "assistant_message",
        "should_execute",
    ],
    "additionalProperties": False,
}


def resolve_turn(client, transcript, front, wrist, history, previous=None):
    prompt = """You are the language interface of a human-robot workstation assistant.
Use the two CURRENT camera images and the ACTUAL speech-recognition transcript.
Image A shows the table, Image B is a robot-attached inspection camera.
Resolve the current user's request in the ongoing dialogue, preserving its intent.
If a required choice is ambiguous, ask one concise clarification in Chinese and do not execute.
If the requested object cannot be identified in the current images, use not_found,
explain that it is not currently visible, and never silently substitute another object.
Do not claim any task has already been performed. A ready decision only authorizes
dispatch to the manipulation controller; physical completion is checked separately.
Before the executor locks a task, a user correction replaces the pending target and
increments revision. A color answer applies to the slot asked in the prior question.
Use empty strings for unresolved slots. Destination D means the marked delivery area
when the user asks for an item at their desk. An assemble-and-deliver request means
put the banana into the specified plate first, then deliver the LOADED plate together.
Do not infer successful obstacle removal from the user's words; wait for visual recheck.
Return JSON only matching this schema:\n""" + json.dumps(
        SCHEMA, ensure_ascii=False
    )
    prompt += "\nDialogue history: " + json.dumps(history, ensure_ascii=False)
    prompt += "\nPrevious pending task: " + json.dumps(previous, ensure_ascii=False)
    prompt += "\nLatest actual ASR transcript: " + transcript
    response = client.complete_json(
        prompt, front, wrist_image=wrist, schema=SCHEMA, max_tokens=1024, temperature=0
    )
    decision = response.payload["json"]
    validate_decision(decision, SCHEMA)
    if decision["should_execute"] and decision["status"] != "ready":
        raise RuntimeError(
            "Inconsistent HRI decision: execution requested before ready"
        )
    return decision
