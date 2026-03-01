from __future__ import annotations

import json
from ..config import Settings

def append_event(settings: Settings, event: dict) -> None:
    try:
        settings.events_path.parent.mkdir(parents=True, exist_ok=True)
        with settings.events_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(event, ensure_ascii=False) + "\n")
    except Exception:
        return
