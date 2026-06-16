"""Register custom attention modules into the Ultralytics namespace so the
YAML parser can resolve them by class name.

Ultralytics' parse_model() looks up module classes via the globals() of
`ultralytics.nn.tasks`. The cleanest, non-invasive way to add our SE / ECA /
CBAM / CoordAtt classes is to set them as attributes on that module before
loading any model YAML that references them.

Import this module (or call `register()` explicitly) before constructing
a YOLO model from any of our custom YAMLs:

    from src.utils.ultralytics_integration import register
    register()
    model = YOLO("configs/models/yolov8s_ca.yaml")
"""
from __future__ import annotations

import ultralytics.nn.tasks as _tasks

from src.attention import SEAttention, ECAAttention, CBAM, CoordAtt


_REGISTERED = False


def register() -> None:
    """Idempotently inject custom attention classes into ultralytics.nn.tasks."""
    global _REGISTERED
    if _REGISTERED:
        return
    for cls in (SEAttention, ECAAttention, CBAM, CoordAtt):
        setattr(_tasks, cls.__name__, cls)
    _REGISTERED = True


# Auto-register on import — safe because import side effects are limited
# to attribute assignment on an already-imported module.
register()
