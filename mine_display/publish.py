"""Small producer-side helpers. No dependency on the display server or ML packages."""
import json
import math
import tempfile
from pathlib import Path


def agent_node(tunnel_id, node_id, readings, *steps):
    """Join AgentBase.step outputs for one acquisition, retaining raw measurements."""
    if not steps:
        raise ValueError("At least one agent step is required")
    stamp = steps[0]["timestamp"]
    predictions, alerts = {}, []
    for step in steps:
        if step["timestamp"] != stamp:
            raise ValueError("Pass the same acquisition timestamp to each agent for this node")
        for name, value in step["inference"].items():
            # These can be filled from defaults inside perceive(). Use the raw
            # values or the display's complete-array clearance calculation.
            if name in ("ultrasonic_distance", "vibration_pulses", "min_distance"):
                continue
            if name in predictions and predictions[name] != value:
                raise ValueError(f"Conflicting agent outputs for {name}")
            predictions[name] = value
        action = step.get("action", "")
        if action.startswith("ALERT:"):
            alerts.append(dict(key=step["agent"], title=step["agent"], severity=action[6:]))
    return dict(tunnel_id=tunnel_id, node_id=node_id, timestamp=stamp,
                readings=readings, predictions=predictions, alerts=alerts)


def _json_values(value):
    """Convert NumPy scalars/arrays and turn non-finite samples into explicit gaps."""
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, dict):
        return {k: _json_values(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_values(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def publish_snapshot(path, nodes, system=None):
    """Atomically replace a snapshot in an existing directory. Use one writer."""
    path = Path(path)
    data = {"nodes": list(nodes), "system": system or {}}
    body = json.dumps(_json_values(data), allow_nan=False, separators=(",", ":"))
    tmp = tempfile.NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf8", delete=False)
    try:
        with tmp:
            tmp.write(body)
        Path(tmp.name).replace(path)
    finally:
        Path(tmp.name).unlink(missing_ok=True)
