"""Save a picture of the chat window and the training field.

Run under a display (Xvfb is enough). This types into Stylus's own widgets
and then asks scrot for the screen. It does not inject input into other
programs. Pillow, if installed, crops the capture to the window.
"""

from __future__ import annotations

import subprocess
import sys
import tempfile
import time
from pathlib import Path

from stylus.config import load_config
from stylus.gui import StylusApp
from stylus.session import Session


def main() -> int:
    if len(sys.argv) != 2:
        print("usage: screenshot_gui.py OUTPUT.png", file=sys.stderr)
        return 2
    output = Path(sys.argv[1])
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        config = load_config(Path(tmp))
        session = Session(config)
        app = StylusApp(session, config)
        app.root.geometry("980x720+0+0")
        app.entry.insert(0, "Where is the export button in this window?")
        app._on_send()
        app._rating.set("less_good")
        app.training_text.insert(
            "1.0",
            "You recorded the question, but you have not looked at the screen yet.",
        )
        app.root.update_idletasks()
        app.root.update()
        time.sleep(0.2)
        capture = Path(tmp) / "screen.png"
        subprocess.run(["scrot", "--overwrite", str(capture)], check=True)
        app.close()
        try:
            from PIL import Image
        except ImportError:
            capture.replace(output)
        else:
            Image.open(capture).crop((0, 0, 980, 720)).save(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
