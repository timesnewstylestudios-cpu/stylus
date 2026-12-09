"""Command line entry. The default action opens the desktop window."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from stylus import __version__
from stylus.config import load_config
from stylus.session import Session


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="stylus",
        description=(
            "CPU-only desktop assistant. Observes and writes files. "
            "Does not move the pointer, press keys, or edit code. "
            "License: CC0 1.0 Universal."
        ),
    )
    parser.add_argument("--version", action="version", version=f"stylus {__version__}")
    parser.add_argument(
        "--root",
        type=Path,
        default=None,
        help="Workspace directory (default: STYLUS_ROOT or the current directory).",
    )
    sub = parser.add_subparsers(dest="command")
    sub.add_parser("gui", help="Open the chat window and the training field.")
    chat = sub.add_parser("chat", help="Record one chat turn and print the reply.")
    chat.add_argument("text", help="Message to record.")
    feedback = sub.add_parser("feedback", help="Record a training rating and a reason.")
    feedback.add_argument("--rating", required=True, help="good, less good, or bad.")
    feedback.add_argument("--why", required=True, help="Why this rating is fair.")
    observe = sub.add_parser("observe", help="Capture one screen (or one image file) and store it.")
    observe.add_argument(
        "--image",
        type=Path,
        default=None,
        help="Read this image instead of the live screen. Tests and headless runs use this.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    config = load_config(args.root)
    session = Session(config)
    command = args.command or "gui"
    if command == "gui":
        from stylus.gui import launch_gui

        launch_gui(session, config)
        return 0
    if command == "chat":
        try:
            reply = session.submit_chat(args.text)
        except ValueError as exc:
            print(str(exc), file=sys.stderr)
            return 2
        print(reply)
        return 0
    if command == "feedback":
        try:
            item = session.submit_feedback(args.rating, args.why)
        except ValueError as exc:
            print(str(exc), file=sys.stderr)
            return 2
        print(f"recorded {item.rating} {item.id}")
        return 0
    if command == "observe":
        from stylus.perception.pipeline import observe_once

        try:
            observation = observe_once(config, image_path=args.image)
        except Exception as exc:
            print(str(exc), file=sys.stderr)
            return 1
        print(
            f"{observation.id} ocr_available={observation.ocr_available} "
            f"elements={len(observation.elements)} chars={len(observation.ocr_text)}"
        )
        return 0
    parser.error(f"unknown command {command}")
    return 2
