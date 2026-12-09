"""Chat transcript and training feedback.

The training field is separate from chat on purpose. A rating plus a reason
is supervision. A chat message is something to answer and, later, to learn
from. This module records both. It does not train a network; the learning
package does that once it is installed on top of this session.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Protocol

from stylus.config import Config

RATINGS = ("good", "less_good", "bad")

_RATING_ALIASES = {
    "good": "good",
    "bad": "bad",
    "less_good": "less_good",
    "less good": "less_good",
    "less-good": "less_good",
    "lessgood": "less_good",
}


def normalize_rating(rating: str) -> str:
    key = " ".join(rating.strip().lower().split())
    try:
        return _RATING_ALIASES[key]
    except KeyError as exc:
        allowed = "good, less good, bad"
        raise ValueError(f"rating must be one of: {allowed}") from exc


def utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


@dataclass
class ChatMessage:
    id: str
    role: str
    text: str
    created: str

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False)


@dataclass
class Feedback:
    id: str
    rating: str
    why: str
    created: str
    chat_message_id: str | None

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False)


class Responder(Protocol):
    def reply(self, session: "Session", user_text: str) -> str:
        """Return the assistant text for one user message."""


class RecordingResponder:
    """Honest stand-in used before the local network is wired in.

    It records the turn and refuses to invent a fluent answer. Later builds
    replace this with a responder that decomposes the task and, once the
    local network has actually been trained, shows a labeled continuation.
    """

    def reply(self, session: "Session", user_text: str) -> str:
        del session
        count = len(user_text)
        return (
            "I recorded your message. No language model is loaded, so this is "
            "not a generated answer.\n\n"
            f"Stored characters: {count}.\n"
            "Use the training field (not this chat) to mark the exchange "
            "good, less good, or bad, and say why."
        )


def build_responder(config: Config) -> Responder:
    """Use the learning responder when that package exists, else record only."""

    try:
        from stylus.learning.respond import LearningResponder
    except ImportError:
        return RecordingResponder()
    return LearningResponder(config)


class Session:
    """Append-only chat and feedback logs for one workspace."""

    def __init__(self, config: Config, responder: Responder | None = None) -> None:
        self.config = config
        self.responder = responder if responder is not None else build_responder(config)
        self.messages: list[ChatMessage] = []
        self.feedback: list[Feedback] = []
        self.status_provider: Callable[[], str] | None = None
        self.on_feedback: Callable[[Feedback, Session], None] | None = None
        attach = getattr(self.responder, "attach", None)
        if attach is not None:
            attach(self)
        config.ensure_dirs()
        self._load()

    @property
    def chat_path(self) -> Path:
        return self.config.data_dir / "chat.jsonl"

    @property
    def feedback_path(self) -> Path:
        return self.config.data_dir / "feedback.jsonl"

    def submit_chat(self, text: str) -> str:
        body = text.strip()
        if not body:
            raise ValueError("chat text is empty")
        user = ChatMessage(
            id=_new_id(),
            role="user",
            text=body,
            created=utc_now(),
        )
        self.messages.append(user)
        self._append(self.chat_path, user.to_json())
        reply = self.responder.reply(self, body)
        assistant = ChatMessage(
            id=_new_id(),
            role="stylus",
            text=reply,
            created=utc_now(),
        )
        self.messages.append(assistant)
        self._append(self.chat_path, assistant.to_json())
        return reply

    def submit_feedback(self, rating: str, why: str) -> Feedback:
        reason = why.strip()
        if not reason:
            raise ValueError("feedback needs a reason")
        last = self.latest_stylus_message()
        item = Feedback(
            id=_new_id(),
            rating=normalize_rating(rating),
            why=reason,
            created=utc_now(),
            chat_message_id=last.id if last else None,
        )
        self.feedback.append(item)
        self._append(self.feedback_path, item.to_json())
        if self.on_feedback is not None:
            self.on_feedback(item, self)
        return item

    def latest_stylus_message(self) -> ChatMessage | None:
        for message in reversed(self.messages):
            if message.role == "stylus":
                return message
        return None

    def status_line(self) -> str:
        line = (
            f"workspace: {self.config.root}   "
            f"messages: {len(self.messages)}   feedback: {len(self.feedback)}"
        )
        if self.status_provider is not None:
            extra = self.status_provider().strip()
            if extra:
                line = f"{line}   {extra}"
        return line

    def _load(self) -> None:
        self.messages = [_message_from_json(line) for line in _read_jsonl(self.chat_path)]
        self.feedback = [_feedback_from_json(line) for line in _read_jsonl(self.feedback_path)]

    @staticmethod
    def _append(path: Path, line: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")


def _new_id() -> str:
    return uuid.uuid4().hex


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _message_from_json(row: dict) -> ChatMessage:
    return ChatMessage(
        id=str(row["id"]),
        role=str(row["role"]),
        text=str(row["text"]),
        created=str(row["created"]),
    )


def _feedback_from_json(row: dict) -> Feedback:
    return Feedback(
        id=str(row["id"]),
        rating=str(row["rating"]),
        why=str(row["why"]),
        created=str(row["created"]),
        chat_message_id=row.get("chat_message_id"),
    )
