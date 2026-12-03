"""Read the settings used by the archived experiments."""
import json
from pathlib import Path

# The configuration uses the JSON subset of YAML 1.2.
_SETTINGS = json.loads(
    (Path(__file__).resolve().parents[1] / "config/thresholds.yaml").read_text()
)


def value(name):
    return _SETTINGS[name]["value"]
