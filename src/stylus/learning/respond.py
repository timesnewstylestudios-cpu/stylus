"""Chat replies: an explicit task tree, then a sample only after real training.

A fresh network is not asked to talk. The reply says the continuation was
withheld and why.
"""

from __future__ import annotations

from stylus.config import Config
from stylus.learning.decompose import classify_domain, decompose, render_tree
from stylus.learning.trainer import Trainer
from stylus.session import Session


class LearningResponder:
    def __init__(self, config: Config, trainer: Trainer | None = None) -> None:
        self.trainer = trainer if trainer is not None else Trainer(config)

    def attach(self, session: Session) -> None:
        session.on_feedback = self._on_feedback

    def reply(self, session: Session, user_text: str) -> str:
        del session
        domain = classify_domain(user_text)
        self.trainer.observe(user_text, domain=domain, kind="chat", priority=1.0)
        tree = render_tree(decompose(user_text))
        self.trainer.request_burst()
        lines = [
            f"Domain guess: {domain}.",
            "",
            "Task tree (written by the planner, not sampled from the network):",
            tree,
            "",
            "Planner confidence is a fixed prior from how specific the wording is. It is not a probability from the network.",
            "",
            self._assumption_lines(user_text),
            "",
            self._model_note(domain, user_text),
        ]
        from stylus.outputs.dispatch import produce

        notes = produce(self.trainer.config, user_text)
        if notes:
            lines.extend(["", notes])
        return "\n".join(lines)

    def _assumption_lines(self, user_text: str) -> str:
        from stylus.assumptions.book import AssumptionBook

        book = AssumptionBook(self.trainer.config.assumptions_dir)
        book.load_all()
        hits = book.relevant(user_text)
        if not hits:
            return "Assumptions: none matched this message."
        lines = ["Assumptions consulted (a user edit overrides a learned belief):"]
        for item in hits:
            state = "locked by user edit" if item.locked else item.source
            first = item.body.splitlines()[0] if item.body else ""
            lines.append(f"- {item.aspect} ({state}, confidence {item.confidence:.2f}): {first[:180]}")
        return "\n".join(lines)

    def _model_note(self, domain: str, user_text: str) -> str:
        trainer = self.trainer
        loss = "none yet" if trainer.last_loss is None else f"{trainer.last_loss:.3f}"
        header = (
            f"Learning: backend {trainer.backend_name}, {trainer.param_count} parameters, "
            f"{trainer.examples_seen} examples, {trainer.steps} train steps, last loss {loss}."
        )
        ready = (
            trainer.steps >= 30
            and trainer.last_loss is not None
            and trainer.last_loss < 2.5
            and trainer.examples_seen >= 8
        )
        if not ready:
            return (
                header
                + "\nModel continuation withheld: the network has not been trained enough "
                "on text it was shown. A sample now would be noise from random weights."
            )
        sketch = trainer.generate(user_text, domain=domain, max_new=24).strip()
        if not sketch:
            return header + "\nModel continuation was empty."
        return (
            header
            + "\nModel continuation (local weights, trained only on text this process was shown):\n"
            + sketch
        )

    def _on_feedback(self, item, session: Session) -> None:
        stylus_text = None
        user_text = None
        if item.chat_message_id:
            for index, message in enumerate(session.messages):
                if message.id == item.chat_message_id:
                    stylus_text = message.text
                    if index > 0 and session.messages[index - 1].role == "user":
                        user_text = session.messages[index - 1].text
                    break
        self.trainer.observe_feedback(
            item.rating,
            item.why,
            user_text=user_text,
            stylus_text=stylus_text,
            source_id=item.id,
        )
        shown = getattr(self.trainer, "last_shown", None)
        if shown is not None:
            from stylus.provenance.review import review_output

            review_output(self.trainer, shown, item.rating, item.why)
            self.trainer.last_shown = None
        self.trainer.request_burst()
