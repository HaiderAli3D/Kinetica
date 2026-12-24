"""The Kinetica window: one pywebview window showing the local server's page."""
from __future__ import annotations

import sys
from pathlib import Path

TITLE = "Kinetica (SIMULATED)"
BACKGROUND = "#0b0c0e"
ICON = Path(__file__).resolve().parents[1] / "assets" / "kinetica.ico"


def run_window(url: str) -> None:
    """Open the window and block until it is closed. Must be called from the main thread."""
    import webview          # here so the server and the tests need no display

    if sys.platform == "win32":
        import ctypes       # its own taskbar button and icon, not Python's
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("Kinetica.Simulation")
    webview.settings["OPEN_EXTERNAL_LINKS_IN_BROWSER"] = True
    webview.settings["ALLOW_DOWNLOADS"] = True         # exports; it asks where to save
    webview.create_window(TITLE, url, width=1500, height=940, min_size=(1000, 660), background_color=BACKGROUND)
    webview.start(icon=str(ICON) if ICON.is_file() else None)
