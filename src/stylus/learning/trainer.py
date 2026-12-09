"""Online trainer. Short bursts, one example at a time, under a RAM ceiling.

The language loss is not applied to examples the user marked bad. Those
update only the quality head, so a rejected reply is not imitated.
"""

from __future__ import annotations

import json
import random
import time
from collections import Counter
from pathlib import Path

import numpy as np

from stylus.config import Config
from stylus.cpuflags import has_avx
from stylus.learning.model import PARAM_COUNT
from stylus.learning.replay import ReplayBuffer
from stylus.learning.tokenize import encode
from stylus.persist import atomic_savez, atomic_write_text
from stylus.resources import rss_mb

_RATING_INDEX = {"good": 0, "less_good": 1, "bad": 2}


def choose_backend() -> str:
    """``torch`` only when AVX is present and PyTorch imports. Otherwise NumPy."""

    import os

    forced = os.environ.get("STYLUS_BACKEND", "").strip().lower()
    if forced in {"numpy", "torch"}:
        return forced
    if not has_avx():
        return "numpy"
    try:
        import torch  # noqa: F401
    except Exception:
        return "numpy"
    return "torch"


class Trainer:
    def __init__(self, config: Config, backend: str | None = None, seed: int = 0) -> None:
        self.config = config
        self.backend_name = backend or choose_backend()
        self.buffer = ReplayBuffer(path=config.data_dir / "replay.jsonl")
        self.rng = random.Random(seed)
        self.steps = 0
        self.last_loss: float | None = None
        self.examples_seen = 0
        self.domain_steps: Counter[str] = Counter()
        self.pending = False
        self.background = False
        self.last_skip = ""
        self.last_shown = None
        self._backend = _TorchBox(seed) if self.backend_name == "torch" else _NumpyBox(seed)
        self.param_count = PARAM_COUNT
        self._load()

    def observe(
        self,
        text: str,
        domain: str,
        kind: str,
        priority: float = 1.0,
        rating: str | None = None,
        source_id: str = "",
    ) -> None:
        body = text.strip()
        if not body:
            return
        self.buffer.add(body, domain, kind, priority=priority, rating=rating, source_id=source_id)
        self.examples_seen += 1
        self._save_state()

    def observe_feedback(
        self,
        rating: str,
        why: str,
        user_text: str | None,
        stylus_text: str | None,
        source_id: str = "",
    ) -> None:
        """Bad replies are not stored as text the language head should copy."""

        domain_source = " ".join(part for part in (user_text, why) if part)
        from stylus.learning.decompose import classify_domain

        domain = classify_domain(domain_source or rating)
        if rating == "bad":
            self.observe(why or "bad reply", domain, "feedback", priority=3.0, rating="bad", source_id=source_id)
            return
        combined = "\n".join(part for part in (user_text, stylus_text, why) if part)
        priority = 3.0 if rating == "good" else 2.0
        self.observe(combined, domain, "feedback", priority=priority, rating=rating, source_id=source_id)

    def request_burst(self) -> dict | None:
        self.pending = True
        if self.background:
            return None
        stats = self.burst(seconds=min(0.35, self.config.train_burst_seconds), max_steps=2)
        self.pending = False
        return stats

    def burst(self, seconds: float | None = None, max_steps: int = 40) -> dict:
        if self._over_budget():
            self.last_skip = "ram budget"
            return self._stats(0, skipped=self.last_skip)
        limit = self.config.train_burst_seconds if seconds is None else seconds
        start = time.perf_counter()
        done = 0
        losses: list[float] = []
        skips = 0
        while done < max_steps and (time.perf_counter() - start) < limit:
            if self._over_budget():
                self.last_skip = "ram budget"
                break
            domain = self._next_domain()
            if domain is None:
                break
            batch = self.buffer.sample_domain(domain, 1, self.rng)
            if not batch:
                break
            example = batch[0]
            rating = example.rating if example.kind == "feedback" else None
            ids = encode(example.text, example.domain, rating)[: self.config.max_sequence_length]
            if len(ids) < 2:
                skips += 1
                if skips > 5:
                    break
                continue
            loss = self._backend.loss_and_step(ids, _RATING_INDEX.get(rating or ""), example.rating != "bad")
            losses.append(loss)
            done += 1
            self.steps += 1
            self.domain_steps[domain] += 1
        if losses:
            self.last_loss = losses[-1]
            self.save()
        else:
            self._save_state()
        return self._stats(done, skipped=self.last_skip if done == 0 else "")

    def generate(self, prompt: str, domain: str = "other", max_new: int = 24) -> str:
        from stylus.learning.tokenize import EOS, decode

        ids = encode(prompt, domain)[:-1]
        produced = self._backend.greedy(ids, max_new=max_new, eos=EOS)
        return decode(produced[len(ids) :])

    def _next_domain(self) -> str | None:
        domains = self.buffer.domains()
        if not domains:
            return None
        return min(domains, key=lambda name: (self.domain_steps[name], name))

    def _over_budget(self) -> bool:
        rss = rss_mb()
        if rss is None:
            return False
        return rss > self.config.max_ram_mb

    def _stats(self, steps: int, skipped: str) -> dict:
        return {
            "steps": steps,
            "loss": self.last_loss,
            "backend": self.backend_name,
            "examples": self.examples_seen,
            "skipped": skipped,
            "param_count": self.param_count,
            "domain_steps": dict(self.domain_steps),
        }

    def _checkpoint(self) -> Path:
        name = "model.pt" if self.backend_name == "torch" else "model.npz"
        return self.config.data_dir / name

    def _state_path(self) -> Path:
        return self.config.data_dir / "trainer_state.json"

    def save(self) -> None:
        """Write the buffer, the counters, and the weights. Each file is replaced atomically."""

        self.buffer.save()
        self._save_state()
        self._backend.save(self._checkpoint(), self.steps)

    def _save_state(self) -> None:
        version, internal, gauss = self.rng.getstate()
        payload = {
            "steps": self.steps,
            "examples_seen": self.examples_seen,
            "last_loss": self.last_loss,
            "domain_steps": dict(self.domain_steps),
            "rng": {"version": version, "internal": list(internal), "gauss": gauss},
        }
        atomic_write_text(self._state_path(), json.dumps(payload, ensure_ascii=False) + "\n")

    def _load(self) -> None:
        self._load_state()
        path = self._checkpoint()
        if path.is_file():
            model_steps = self._backend.load(path)
            if not self._state_path().is_file():
                self.steps = model_steps

    def _load_state(self) -> None:
        path = self._state_path()
        if not path.is_file():
            if self.buffer.items and self.examples_seen == 0:
                self.examples_seen = len(self.buffer.items)
            return
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError, TypeError):
            return
        self.steps = int(payload.get("steps", self.steps))
        self.examples_seen = int(payload.get("examples_seen", len(self.buffer.items)))
        loss = payload.get("last_loss")
        self.last_loss = None if loss is None else float(loss)
        self.domain_steps = Counter({str(key): int(value) for key, value in payload.get("domain_steps", {}).items()})
        rng = payload.get("rng")
        if isinstance(rng, dict) and "internal" in rng:
            self.rng.setstate((int(rng["version"]), tuple(rng["internal"]), rng.get("gauss")))


class _NumpyBox:
    def __init__(self, seed: int) -> None:
        from stylus.learning.model_numpy import NumpyLM

        self.model = NumpyLM(seed=seed)

    def loss_and_step(self, ids: list[int], rating_index: int | None, learn_lm: bool) -> float:
        if not learn_lm and rating_index is None:
            return 0.0
        return self.model.loss_and_step(ids, rating_index, learn_lm)

    def greedy(self, ids: list[int], max_new: int, eos: int) -> list[int]:
        from stylus.learning.tokenize import VOCAB

        out = list(ids)
        for _ in range(max_new):
            window = out[-self._limit() :]
            logits = self.model.logits(window)[-1]
            logits = logits.copy()
            logits[0] = -1e9  # never emit <pad>
            nxt = int(np.argmax(logits[:VOCAB]))
            if nxt == eos:
                break
            out.append(nxt)
        return out

    def _limit(self) -> int:
        return 96

    def save(self, path: Path, steps: int) -> None:
        payload = {name: getattr(self.model, name) for name in self.model._names()}
        payload["steps"] = np.asarray([steps], dtype=np.int64)
        atomic_savez(path, **payload)

    def load(self, path: Path) -> int:
        data = np.load(path)
        for name in self.model._names():
            setattr(self.model, name, data[name])
        return int(data["steps"][0])


class _TorchBox:
    def __init__(self, seed: int) -> None:
        import torch

        torch.set_num_threads(1)
        self.torch = torch
        from stylus.learning.model import build_torch_model

        self.model = build_torch_model(seed)
        self.opt = torch.optim.AdamW(self.model.parameters(), lr=3e-4)

    def loss_and_step(self, ids: list[int], rating_index: int | None, learn_lm: bool) -> float:
        if not learn_lm and rating_index is None:
            return 0.0
        torch = self.torch
        self.model.train()
        tokens = torch.tensor(ids, dtype=torch.long).unsqueeze(0)
        logits, quality = self.model(tokens)
        loss = logits.new_zeros(())
        if learn_lm:
            loss = loss + torch.nn.functional.cross_entropy(
                logits[:, :-1, :].reshape(-1, logits.size(-1)),
                tokens[:, 1:].reshape(-1),
            )
        if rating_index is not None:
            target = torch.tensor([rating_index], dtype=torch.long)
            loss = loss + torch.nn.functional.cross_entropy(quality, target)
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        self.opt.step()
        return float(loss.detach())

    def greedy(self, ids: list[int], max_new: int, eos: int) -> list[int]:
        torch = self.torch
        self.model.eval()
        out = list(ids)
        with torch.no_grad():
            for _ in range(max_new):
                tokens = torch.tensor(out[-96:], dtype=torch.long).unsqueeze(0)
                logits, _quality = self.model(tokens)
                row = logits[0, -1].clone()
                row[0] = -1e9
                nxt = int(torch.argmax(row).item())
                if nxt == eos:
                    break
                out.append(nxt)
        return out

    def save(self, path: Path, steps: int) -> None:
        import os

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(path.name + ".tmp")
        self.torch.save({"state": self.model.state_dict(), "steps": steps}, temporary)
        with temporary.open("rb") as handle:
            os.fsync(handle.fileno())
        os.replace(temporary, path)

    def load(self, path: Path) -> int:
        blob = self.torch.load(path, map_location="cpu", weights_only=True)
        self.model.load_state_dict(blob["state"])
        return int(blob["steps"])
