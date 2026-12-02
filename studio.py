"""Launch miniGPT Studio desktop application."""
from __future__ import annotations

import os
import sys

REPO_DIR = os.path.dirname(os.path.abspath(__file__))
if REPO_DIR not in sys.path:
    sys.path.insert(0, REPO_DIR)


def main() -> int:
    try:
        from PySide6.QtWidgets import QApplication
    except ImportError:
        print(
            "PySide6 is required for miniGPT Studio.\n"
            "Install it with:  pip install -r requirements-gui.txt\n"
            "Or double-click launch_studio.bat on Windows.",
            file=sys.stderr,
        )
        return 1

    from studio_app.config import load_settings
    from studio_app.main_window import MainWindow
    from studio_app.theme import apply_theme

    app = QApplication(sys.argv)
    app.setApplicationName("miniGPT Studio")
    apply_theme(app, load_settings().get("theme", "windows"))

    win = MainWindow()
    win.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
