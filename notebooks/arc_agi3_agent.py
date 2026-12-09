"""A CPU agent sketch for ARC-AGI-3. It does not play unless you wire it.

The 2026 interactive track scores Relative Human Action Efficiency. Extra
actions lower the score, so this sketch refuses to invent a stream of random
moves. The MIT-licensed ``arc-agi`` package is imported only inside
``describe_runtime``. Solving JSON tasks does not import it.

Stylus will not call the hosted ARC API and will not submit this file.
"""

from __future__ import annotations


def describe_runtime() -> str:
    try:
        import arc_agi  # type: ignore
    except ImportError:
        arc_agi = None
    if arc_agi is None:
        return (
            "arc-agi is not installed. ARC-AGI-3 games are not loaded. "
            "Install the MIT package with pip install 'stylus[arc]' and cache "
            "the game files with the toolkit before an offline run. "
            "Do not set a mode that calls the hosted API."
        )
    return (
        f"arc-agi imported from {getattr(arc_agi, '__file__', 'unknown')}. "
        "Stylus still does not open a scorecard. Plug choose_action into the "
        "ARC-AGI-3 starter's MyAgent yourself. Random actions score about 0 "
        "because unfinished levels do not score and wasted actions are penalized."
    )


def choose_action_name() -> str:
    """No action. Returning a real game action requires the cached environment."""

    return "none"
