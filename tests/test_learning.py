"""The local network, replay, and the explicit task tree."""

from pathlib import Path

import numpy as np
import pytest

from stylus.config import load_config
from stylus.cpuflags import has_avx
from stylus.learning.decompose import classify_domain, decompose, render_tree
from stylus.learning.ingest import ingest_observation
from stylus.learning.model import PARAM_COUNT, build_torch_model
from stylus.learning.replay import ReplayBuffer
from stylus.learning.tokenize import VOCAB, encode
from stylus.learning.trainer import Trainer


def test_param_count_stays_small() -> None:
    assert 100_000 < PARAM_COUNT < 1_000_000
    assert PARAM_COUNT == 326_865


def test_task_tree_splits_a_compound_request() -> None:
    tree = decompose("speed up the loop in parser.py and write the docs")
    text = render_tree(tree)
    assert len(tree.children) == 2
    assert classify_domain(tree.children[0].title) == "python_opt"
    assert "Measure the current code" in text
    assert "planner confidence" in text
    assert tree.confidence <= 0.6


def test_replay_keeps_a_high_priority_older_example() -> None:
    buffer = ReplayBuffer(capacity=8)
    buffer.add("OLD-UNIQUE", "english", "chat", priority=5.0)
    for index in range(20):
        buffer.add(f"flood {index}", "english", "chat", priority=0.2)
    assert any(item.text == "OLD-UNIQUE" for item in buffer.items)
    assert len(buffer.items) == 8


def test_numpy_loss_decreases(tmp_path: Path) -> None:
    trainer = Trainer(load_config(tmp_path), backend="numpy", seed=0)
    text = "the cat sat on the mat. " * 3
    trainer.observe(text, "english", "chat")
    first = trainer.burst(seconds=30, max_steps=1)["loss"]
    trainer.burst(seconds=60, max_steps=25)
    assert first is not None and trainer.last_loss is not None
    assert first > 4.0  # near uniform over 270 tokens, not a shipped checkpoint
    assert trainer.last_loss < first - 0.2


def test_two_domains_both_receive_steps(tmp_path: Path) -> None:
    trainer = Trainer(load_config(tmp_path), backend="numpy", seed=1)
    trainer.observe("optimize the slow loop", "python_opt", "chat")
    trainer.observe("the grammar of this sentence", "english", "chat")
    trainer.burst(seconds=30, max_steps=4)
    assert trainer.domain_steps["english"] > 0
    assert trainer.domain_steps["python_opt"] > 0


def test_bad_feedback_is_not_imitated(tmp_path: Path) -> None:
    trainer = Trainer(load_config(tmp_path), backend="numpy", seed=0)
    trainer.observe_feedback(
        "bad",
        "too vague",
        user_text="hello",
        stylus_text="UNIQUE-STYLUS-REPLY",
    )
    assert all("UNIQUE-STYLUS-REPLY" not in item.text for item in trainer.buffer.items)
    assert any(item.rating == "bad" for item in trainer.buffer.items)


def test_ram_budget_skips_the_burst(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("stylus.learning.trainer.rss_mb", lambda: 900.0)
    trainer = Trainer(load_config(tmp_path), backend="numpy", seed=0)
    trainer.observe("hello there friend", "english", "chat")
    stats = trainer.burst(seconds=5, max_steps=4)
    assert stats["steps"] == 0
    assert stats["skipped"] == "ram budget"


def test_self_output_is_not_training_text(tmp_path: Path) -> None:
    trainer = Trainer(load_config(tmp_path), backend="numpy", seed=0)

    class Obs:
        ocr_text = "Export the report"
        self_output = False
        id = "obs"

    assert ingest_observation(trainer, Obs()) is True
    Obs.self_output = True
    Obs.ocr_text = "SHOULD-NOT-ENTER"
    assert ingest_observation(trainer, Obs()) is False
    assert all("SHOULD-NOT-ENTER" not in item.text for item in trainer.buffer.items)
    assert any(item.kind == "ocr" for item in trainer.buffer.items)


def test_checkpoint_roundtrip(tmp_path: Path) -> None:
    config = load_config(tmp_path)
    trainer = Trainer(config, backend="numpy", seed=2)
    trainer.observe("the cat sat on the mat.", "english", "chat")
    trainer.burst(seconds=20, max_steps=2)
    saved = trainer._backend.model.embed.copy()
    again = Trainer(config, backend="numpy", seed=99)
    assert again.steps == trainer.steps
    assert np.allclose(again._backend.model.embed, saved)


def test_int8_head_stays_close(tmp_path: Path) -> None:
    trainer = Trainer(load_config(tmp_path), backend="numpy", seed=0)
    hidden = np.random.default_rng(0).standard_normal(trainer._backend.model.hidden).astype(np.float32)
    full = trainer._backend.model.W_head @ hidden + trainer._backend.model.b_head
    approx = trainer._backend.model.quantized_head(hidden)
    cosine = float(np.dot(full, approx) / (np.linalg.norm(full) * np.linalg.norm(approx)))
    assert cosine > 0.98


def test_reply_withholds_an_untrained_sample(tmp_path: Path) -> None:
    from stylus.learning.respond import LearningResponder
    from stylus.session import Session

    config = load_config(tmp_path)
    trainer = Trainer(config, backend="numpy", seed=0)
    session = Session(config, responder=LearningResponder(config, trainer))
    reply = session.submit_chat("speed up the loop and explain the menu")
    assert "Task tree" in reply
    assert "withheld" in reply
    assert "Measure the current code" in reply
    assert trainer.examples_seen >= 1


@pytest.mark.skipif(not has_avx(), reason="PyTorch CPU wheels need AVX; NumPy covers this CPU")
def test_torch_matches_numpy_and_learns(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    from stylus.learning.model_numpy import NumpyLM

    torch.manual_seed(0)
    module = build_torch_model(0)
    numpy_model = NumpyLM.from_torch(module)
    ids = encode("the cat sat.", "english")
    with torch.no_grad():
        logits, _quality = module(torch.tensor([ids], dtype=torch.long))
    assert np.allclose(logits[0].numpy(), numpy_model.logits(ids), atol=1e-4)

    module.zero_grad(set_to_none=True)
    tokens = torch.tensor([ids], dtype=torch.long)
    logits, _quality = module(tokens)
    loss = torch.nn.functional.cross_entropy(
        logits[:, :-1, :].reshape(-1, VOCAB),
        tokens[:, 1:].reshape(-1),
    )
    loss.backward()
    numpy_model.backward(ids, None, True)
    assert np.allclose(module.gru.weight_ih_l0.grad.numpy(), numpy_model.d_W_ih, atol=1e-4)

    from stylus.config import Config

    wide = Config(root=tmp_path / "torch", max_ram_mb=8192)
    wide.ensure_dirs()
    trainer = Trainer(wide, backend="torch", seed=0)
    trainer.observe("the cat sat on the mat. " * 3, "english", "chat")
    first = trainer.burst(seconds=30, max_steps=1)["loss"]
    trainer.burst(seconds=60, max_steps=20)
    assert first is not None and trainer.last_loss is not None
    assert trainer.last_loss < first - 0.2


def test_dynamic_int8_linear_stays_in_a_subprocess() -> None:
    """A bad quantized kernel must not kill the rest of the suite."""

    if not has_avx():
        pytest.skip("PyTorch CPU wheels need AVX; NumPy covers this CPU")
    pytest.importorskip("torch")
    import subprocess
    import sys

    script = """
import torch
from stylus.learning.model import build_torch_model, quantize_linear
from stylus.learning.tokenize import encode
torch.manual_seed(0)
module = build_torch_model(0)
tokens = torch.tensor([encode("the cat sat.", "english")], dtype=torch.long)
quantized = quantize_linear(module)
quantized.eval()
with torch.no_grad():
    logits, quality = quantized(tokens)
assert tuple(logits.shape)[:1] == (1,) and logits.shape[-1] > 0
assert quality.shape[-1] == 3
print("ok")
"""
    completed = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=False,
    )
    if completed.returncode == 0 and "ok" in completed.stdout:
        return
    blob = f"{completed.stdout}\n{completed.stderr}".lower()
    illegal_codes = {132, -4, 3221225501, -1073741795}
    illegal = completed.returncode in illegal_codes or "illegal instruction" in blob or "0xc000001d" in blob
    if illegal:
        pytest.skip("PyTorch dynamic int8 linear hit an illegal instruction on this CPU")
    pytest.fail(blob[-2000:])


def test_linux_avx_flag_matches_proc() -> None:
    cpuinfo = Path("/proc/cpuinfo")
    if not cpuinfo.is_file():
        pytest.skip("no /proc/cpuinfo")
    flags = ""
    for line in cpuinfo.read_text(encoding="utf-8").splitlines():
        if line.lower().startswith("flags"):
            flags = line
            break
    assert has_avx() is ("avx" in flags.split())
