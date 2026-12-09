"""Optional hook for the MIT-licensed ``arc-agi`` package.

That package is the ARC-AGI-3 interactive-game toolkit. Importing it is
optional. JSON grid solving does not import it and does not open a network
connection. Competition mode of the toolkit talks to the ARC API; this
function refuses to do that.
"""

from __future__ import annotations

import importlib.util


def toolkit_status() -> str:
    spec = importlib.util.find_spec("arc_agi")
    if spec is None:
        spec = importlib.util.find_spec("arcagi")
    if spec is None:
        return (
            "arc-agi is not installed. JSON tasks still solve offline. "
            "The package is MIT-licensed and targets ARC-AGI-3 games. "
            "Install it with pip install 'stylus[arc]'. Do not set a mode that calls the hosted API."
        )
    return (
        f"arc-agi is importable from {spec.origin}. "
        "Stylus does not open a scorecard and does not call the hosted API. "
        "Game files, once cached by the toolkit, are the offline path."
    )
