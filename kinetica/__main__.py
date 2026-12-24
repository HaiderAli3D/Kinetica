"""Start Kinetica.

    python -m kinetica                 open the window
    python -m kinetica --browser       open the default browser instead
    python -m kinetica --no-window     serve only (tests, or another browser)
    python -m kinetica --port 8140     use this port (default: a free one)
    python -m kinetica --data DIR      keep user files and saved hits under DIR (default: kinetica/user and kinetica/hits)

The server listens on this computer only (127.0.0.1). Every number it shows is simulated.
Each launch makes a new key. Only a window opened from the launch address (it ends in
?key=..., printed at start) may change anything; another tab can look but not run or edit.
"""
from __future__ import annotations

import argparse
import secrets
import socket
import sys
import threading
import time
import webbrowser

HOST = "127.0.0.1"


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind((HOST, 0))
        return int(s.getsockname()[1])


def port_in_use(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.3)
        return s.connect_ex((HOST, port)) == 0


def main(argv=None) -> int:
    # Started without a console (pythonw, a desktop shortcut): there is no stdout or stderr,
    # and the server's logging fails on that. Send both to nowhere.
    import os
    for name in ("stdout", "stderr"):
        if getattr(sys, name) is None:
            setattr(sys, name, open(os.devnull, "w"))
    ap = argparse.ArgumentParser(prog="python -m kinetica", description="Kinetica: live simulation of the boxing arm.")
    ap.add_argument("--browser", action="store_true", help="open the default browser instead of the window")
    ap.add_argument("--no-window", action="store_true", help="serve only, open nothing")
    ap.add_argument("--port", type=int, default=0, help="port to listen on (default: a free one)")
    ap.add_argument("--data", default=None, metavar="DIR",
                    help="keep user files and saved hits in DIR/user and DIR/hits (a fresh start, a test)")
    a = ap.parse_args(argv)
    if a.port and not 1 <= a.port <= 65535:
        print(f"kinetica: port {a.port} is not between 1 and 65535", file=sys.stderr)
        return 2
    if a.port and port_in_use(a.port):
        print(f"kinetica: port {a.port} is already in use. Pick another with --port or leave it out.", file=sys.stderr)
        return 2
    port = a.port or free_port()
    url = f"http://{HOST}:{port}/"
    key = secrets.token_urlsafe(32)
    launch = f"{url}?key={key}"           # the server keeps the key in a cookie and redirects to url

    import uvicorn

    from .engine.throttle import no_power_throttling
    from .server.app import create_app

    no_power_throttling()
    server = uvicorn.Server(uvicorn.Config(create_app(data_dir=a.data, key=key), host=HOST, port=port, log_level="warning",
                                           ws_per_message_deflate=False, timeout_graceful_shutdown=2))
    print(f"Kinetica (SIMULATED) at {url}", flush=True)
    print(f"Open this address to use it: {launch}", flush=True)
    if a.no_window:
        server.run()
        return 0

    thread = threading.Thread(target=server.run, daemon=True, name="kinetica-server")
    thread.start()
    deadline = time.monotonic() + 15.0
    while not server.started and thread.is_alive() and time.monotonic() < deadline:
        time.sleep(0.05)
    if not server.started:
        print("kinetica: the server did not start", file=sys.stderr)
        return 1
    try:
        if a.browser:
            webbrowser.open(launch)
            print("Press Ctrl+C to stop.", flush=True)
            while thread.is_alive():
                time.sleep(0.2)
        else:
            from .desktop.main import run_window
            run_window(launch)
    except KeyboardInterrupt:
        pass
    finally:
        server.should_exit = True
        thread.join(5.0)
    return 0


if __name__ == "__main__":
    sys.exit(main())
