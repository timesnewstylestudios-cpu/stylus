"""Desktop window: a chat transcript and a separate training field.

Tkinter is the only GUI dependency. The window never synthesizes input for
other programs. Bindings in this file apply only to Stylus's own widgets.
"""

from __future__ import annotations

import sys
import tkinter as tk
from tkinter import ttk

from stylus.config import Config
from stylus.runtime import start_services
from stylus.session import RATINGS, Session

_RATING_LABELS = (
    ("good", "Good"),
    ("less_good", "Less good"),
    ("bad", "Bad"),
)


def _font(size: int, weight: str = "normal") -> tuple[str, int] | tuple[str, int, str]:
    family = "Segoe UI" if sys.platform == "win32" else "DejaVu Sans"
    if weight == "normal":
        return (family, size)
    return (family, size, weight)


class StylusApp:
    """Chat on top, training feedback underneath, status along the bottom."""

    def __init__(self, session: Session, config: Config) -> None:
        self.session = session
        self.config = config
        self.services = start_services(config, session)
        self.root = tk.Tk()
        self.root.title("Stylus")
        self.root.geometry("980x720")
        self.root.minsize(760, 640)
        self.root.configure(bg="#1e1f22")
        self._rating = tk.StringVar(value="good")
        self._build()
        self._reload_transcript()
        self._refresh_status()
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self.root.after(1000, self._poll_status)

    def _build(self) -> None:
        outer = tk.Frame(self.root, bg="#1e1f22", padx=14, pady=12)
        outer.pack(fill="both", expand=True)
        # Chat absorbs extra height. Training keeps a readable multi-line field.
        outer.rowconfigure(1, weight=1, minsize=260)
        outer.rowconfigure(3, weight=0, minsize=210)
        outer.columnconfigure(0, weight=1)

        header = tk.Frame(outer, bg="#1e1f22")
        header.grid(row=0, column=0, sticky="ew", pady=(0, 8))
        tk.Label(
            header,
            text="Stylus",
            bg="#1e1f22",
            fg="#f2f3f5",
            font=_font(18, "bold"),
        ).pack(side="left")
        tk.Label(
            header,
            text="observes and suggests  ·  does not type, click, or edit code",
            bg="#1e1f22",
            fg="#9aa0a6",
            font=_font(10),
        ).pack(side="left", padx=(12, 0), pady=(6, 0))

        chat_box = tk.LabelFrame(
            outer,
            text=" Chat ",
            bg="#2b2d31",
            fg="#d0d4dc",
            font=_font(11, "bold"),
            padx=8,
            pady=8,
        )
        chat_box.grid(row=1, column=0, sticky="nsew")
        chat_box.rowconfigure(0, weight=1)
        chat_box.columnconfigure(0, weight=1)

        self.chat_log = tk.Text(
            chat_box,
            wrap="word",
            bg="#232428",
            fg="#e8e8e8",
            insertbackground="#e8e8e8",
            relief="flat",
            padx=10,
            pady=8,
            font=_font(11),
            height=12,
            state="disabled",
        )
        scroll = ttk.Scrollbar(chat_box, command=self.chat_log.yview)
        self.chat_log.configure(yscrollcommand=scroll.set)
        self.chat_log.grid(row=0, column=0, sticky="nsew")
        scroll.grid(row=0, column=1, sticky="ns")
        self.chat_log.tag_configure("role_user", foreground="#7aa2f7", font=_font(10, "bold"))
        self.chat_log.tag_configure("role_stylus", foreground="#9ece6a", font=_font(10, "bold"))
        self.chat_log.tag_configure("body", foreground="#e6e6e6", spacing3=10)

        composer = tk.Frame(outer, bg="#1e1f22")
        composer.grid(row=2, column=0, sticky="ew", pady=8)
        composer.columnconfigure(0, weight=1)
        self.entry = tk.Entry(
            composer,
            bg="#313338",
            fg="#f2f3f5",
            insertbackground="#f2f3f5",
            relief="flat",
            font=_font(12),
        )
        self.entry.grid(row=0, column=0, sticky="ew", ipady=6, padx=(0, 8))
        self.entry.bind("<Return>", self._on_send_event)
        send = tk.Button(
            composer,
            text="Send",
            command=self._on_send,
            bg="#7aa2f7",
            fg="#1a1b1e",
            activebackground="#9ab6f5",
            relief="flat",
            padx=16,
            pady=6,
            font=_font(11, "bold"),
        )
        send.grid(row=0, column=1)

        train = tk.LabelFrame(
            outer,
            text=" Training feedback ",
            bg="#2b2d31",
            fg="#d0d4dc",
            font=_font(11, "bold"),
            padx=8,
            pady=8,
        )
        train.grid(row=3, column=0, sticky="nsew", pady=(4, 8))
        train.rowconfigure(2, weight=1)
        train.columnconfigure(0, weight=1)

        tk.Label(
            train,
            text="This field teaches Stylus. It is not sent as chat. Say whether the last reply was good, less good, or bad, and why.",
            bg="#2b2d31",
            fg="#b8bec8",
            font=_font(10),
            anchor="w",
            justify="left",
        ).grid(row=0, column=0, sticky="ew", pady=(0, 6))

        radios = tk.Frame(train, bg="#2b2d31")
        radios.grid(row=1, column=0, sticky="w", pady=(0, 6))
        for value, label in _RATING_LABELS:
            tk.Radiobutton(
                radios,
                text=label,
                value=value,
                variable=self._rating,
                bg="#2b2d31",
                fg="#e6e6e6",
                selectcolor="#1e1f22",
                activebackground="#2b2d31",
                activeforeground="#ffffff",
                font=_font(11),
            ).pack(side="left", padx=(0, 16))

        self.training_text = tk.Text(
            train,
            height=5,
            width=60,
            wrap="word",
            bg="#232428",
            fg="#f2f3f5",
            insertbackground="#f2f3f5",
            relief="flat",
            padx=8,
            pady=6,
            font=_font(11),
        )
        self.training_text.grid(row=2, column=0, sticky="nsew")

        submit = tk.Button(
            train,
            text="Submit feedback",
            command=self._on_feedback,
            bg="#e0af68",
            fg="#1a1b1e",
            activebackground="#f0c98a",
            relief="flat",
            padx=12,
            pady=6,
            font=_font(11, "bold"),
        )
        submit.grid(row=3, column=0, sticky="e", pady=(8, 0))

        self.status = tk.Label(
            outer,
            text="",
            bg="#1e1f22",
            fg="#9aa0a6",
            font=_font(10),
            anchor="w",
        )
        self.status.grid(row=4, column=0, sticky="ew")

        self.error = tk.Label(
            outer,
            text="",
            bg="#1e1f22",
            fg="#f7768e",
            font=_font(10),
            anchor="w",
        )
        self.error.grid(row=5, column=0, sticky="ew")

    def _reload_transcript(self) -> None:
        self.chat_log.configure(state="normal")
        self.chat_log.delete("1.0", "end")
        for message in self.session.messages:
            self._append_message(message.role, message.text)
        self.chat_log.configure(state="disabled")

    def _append_message(self, role: str, text: str) -> None:
        label = "You" if role == "user" else "Stylus"
        tag = "role_user" if role == "user" else "role_stylus"
        self.chat_log.insert("end", label + "\n", tag)
        self.chat_log.insert("end", text + "\n\n", "body")
        self.chat_log.see("end")

    def _on_send_event(self, _event: tk.Event) -> str:
        self._on_send()
        return "break"

    def _on_send(self) -> None:
        text = self.entry.get()
        self.error.configure(text="")
        try:
            reply = self.session.submit_chat(text)
        except ValueError as exc:
            self.error.configure(text=str(exc))
            return
        self.entry.delete(0, "end")
        self.chat_log.configure(state="normal")
        self._append_message("user", text.strip())
        self._append_message("stylus", reply)
        self.chat_log.configure(state="disabled")
        self._refresh_status()

    def _on_feedback(self) -> None:
        why = self.training_text.get("1.0", "end")
        self.error.configure(text="")
        try:
            item = self.session.submit_feedback(self._rating.get(), why)
        except ValueError as exc:
            self.error.configure(text=str(exc))
            return
        self.training_text.delete("1.0", "end")
        self._refresh_status()
        self.error.configure(fg="#9ece6a", text=f"Recorded training feedback: {item.rating.replace('_', ' ')}.")
        self.root.after(2500, lambda: self.error.configure(text="", fg="#f7768e"))

    def _refresh_status(self) -> None:
        self.status.configure(text=self.session.status_line())

    def _poll_status(self) -> None:
        try:
            if not int(self.root.winfo_exists()):
                return
            self._refresh_status()
            self.root.after(1000, self._poll_status)
        except tk.TclError:
            return

    def close(self) -> None:
        for service in self.services:
            service.stop()
        trainer = getattr(self.session.responder, "trainer", None)
        if trainer is not None:
            trainer.save()
        self.root.destroy()

    def run(self) -> None:
        self.root.mainloop()


def launch_gui(session: Session, config: Config) -> None:
    StylusApp(session, config).run()


# Re-exported so tests can confirm the three legal ratings without importing session.
VISIBLE_RATINGS = RATINGS
