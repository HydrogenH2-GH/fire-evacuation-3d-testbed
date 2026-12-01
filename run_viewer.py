"""Launch the interactive 3D Fire Evacuation Studio (Frontend + Live Simulation Backend)."""
from __future__ import annotations

import argparse
from pathlib import Path

from evacuation.server import start_server


def main() -> None:
    parser = argparse.ArgumentParser(description="Start Interactive 3D Fire Evacuation Studio")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()

    root = Path(__file__).resolve().parent
    start_server(root=root, host=args.host, port=args.port, open_browser=not args.no_browser)


if __name__ == "__main__":
    main()
