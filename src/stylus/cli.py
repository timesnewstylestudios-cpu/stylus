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
    suggest = sub.add_parser("suggest", help="Write a code suggestion. Does not modify the file.")
    suggest.add_argument("path", type=Path)
    document = sub.add_parser("document", help="Write desktop steps that will not be performed.")
    document.add_argument("task")
    video = sub.add_parser("video", help="Write short mp4 illustrations. Does not perform the actions.")
    video.add_argument("task")
    video.add_argument(
        "--category",
        choices=["1_known", "2_unseen_feasible", "3_speculative", "4_self_review", "all"],
        default="all",
    )
    ingest = sub.add_parser("ingest", help="Recognize one of Stylus's own files and review it.")
    ingest.add_argument("path", type=Path)
    ingest.add_argument("--rating", default=None)
    ingest.add_argument("--why", default="")
    profile = sub.add_parser("profile", help="Profile a file and write a report. Does not modify it.")
    profile.add_argument("path", type=Path)
    profile.add_argument("--function", default=None)
    arc = sub.add_parser("arc", help="Solve local ARC-AGI JSON tasks. No network.")
    arc_sub = arc.add_subparsers(dest="arc_command")
    arc_score = arc_sub.add_parser("score", help="Score a directory of JSON tasks with two attempts.")
    arc_score.add_argument("tasks", type=Path)
    arc_score.add_argument("--seconds", type=float, default=0.5)
    arc_sub.add_parser("toolkit", help="Say whether the optional ARC-AGI-3 package is installed.")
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
    if command == "suggest":
        from stylus.outputs.suggest import suggest_file

        if not args.path.is_file():
            print(f"not a file: {args.path}", file=sys.stderr)
            return 2
        before = args.path.read_bytes()
        suggestion = suggest_file(config, args.path)
        if args.path.read_bytes() != before:
            print("refusing to continue: the source file changed", file=sys.stderr)
            return 1
        print(suggestion.path)
        return 0
    if command == "document":
        from stylus.outputs.actions import latest_observation_text, write_action_doc

        ocr_text, elements = latest_observation_text(config)
        path = write_action_doc(config, args.task, elements, ocr_text)
        print(path)
        return 0
    if command == "video":
        from stylus.outputs.video import generate_all, generate_video, load_recent_frames

        if args.category == "all":
            paths = generate_all(config, args.task)
            for category, path in paths.items():
                print(f"{category} {path}")
            return 0
        path = generate_video(
            config,
            args.category,
            args.task,
            real_frames=load_recent_frames(config) if args.category == "1_known" else [],
        )
        print(path)
        return 0
    if command == "ingest":
        from stylus.learning.trainer import Trainer
        from stylus.provenance.review import ingest_shown_path

        trainer = getattr(session.responder, "trainer", None) or Trainer(config)
        text = ingest_shown_path(config, trainer, args.path, rating=args.rating, why=args.why)
        if text is None:
            print("not a Stylus output", file=sys.stderr)
            return 2
        print(text)
        return 0
    if command == "profile":
        from stylus.optimize.report import write_profile_report

        if not args.path.is_file():
            print(f"not a file: {args.path}", file=sys.stderr)
            return 2
        before = args.path.read_bytes()
        written = write_profile_report(config, args.path, function=args.function)
        if args.path.read_bytes() != before:
            print("refusing to continue: the source file changed", file=sys.stderr)
            return 1
        print(written)
        return 0
    if command == "arc":
        from stylus.arc.score import score_tasks
        from stylus.arc.tasks import load_tasks
        from stylus.arc.toolkit import toolkit_status

        if args.arc_command == "toolkit":
            print(toolkit_status())
            return 0
        if args.arc_command == "score":
            tasks = load_tasks(args.tasks)
            if not tasks:
                print(f"no JSON tasks in {args.tasks}", file=sys.stderr)
                return 2
            report = score_tasks(tasks, seconds_per_task=args.seconds)
            print(report.as_text())
            return 0
        parser.error("arc needs 'score' or 'toolkit'")
        return 2
    parser.error(f"unknown command {command}")
    return 2
