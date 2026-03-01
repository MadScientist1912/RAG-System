from __future__ import annotations

import time
from pathlib import Path

from watchdog.events import FileSystemEventHandler
from watchdog.observers import Observer

from ..config import Settings
from .pipeline import ingest_incremental

class _DebouncedHandler(FileSystemEventHandler):
    def __init__(self, settings: Settings, source: Path, debounce_s: float = 1.0):
        self.settings = settings
        self.source = source
        self.debounce_s = debounce_s
        self._last = 0.0

    def on_any_event(self, event):
        if getattr(event, "is_directory", False):
            return
        now = time.time()
        if now - self._last < self.debounce_s:
            return
        self._last = now
        ingest_incremental(self.settings, self.source)

def watch_source(settings: Settings, source: Path | None = None) -> None:
    source = (source or settings.source_path).resolve()
    handler = _DebouncedHandler(settings, source)
    obs = Observer()
    obs.schedule(handler, str(source), recursive=True)
    obs.start()
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        pass
    finally:
        obs.stop()
        obs.join()
