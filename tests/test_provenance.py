"""Own outputs are recognized and reviewed, not learned as new outside text."""

from pathlib import Path

import imageio.v2 as imageio
from PIL import Image

from stylus.config import load_config
from stylus.learning.ingest import ingest_observation
from stylus.learning.trainer import Trainer
from stylus.outputs.provenance import write_stamped
from stylus.outputs.video import VideoSpec, generate_video
from stylus.perception.pipeline import PerceptionPipeline
from stylus.perception.types import OCRResult
from stylus.provenance.mark import embed_mark, read_mark
from stylus.provenance.recognize import match_text
from stylus.provenance.review import ingest_shown_path, review_output


def test_header_roundtrip_and_not_external_text(tmp_path: Path) -> None:
    config = load_config(tmp_path)
    path = write_stamped(config, "docs/note.txt", "Export steps that were not performed.\n", "action_doc")
    text = path.read_text(encoding="utf-8")
    match = match_text(text, config)
    assert match is not None
    assert match.sha_ok is True
    assert match.kind == "action_doc"
    trainer = Trainer(config, backend="numpy", seed=0)

    class Obs:
        ocr_text = text
        self_output = True
        id = "screen"

    assert ingest_observation(trainer, Obs()) is False
    review = review_output(trainer, match, "bad", "the steps were vague")
    assert "not new external data" in review
    assert "vague" in review
    assert "Most important" in review
    assert any(item.kind == "self_review" and "vague" in item.text for item in trainer.buffer.items)
    assert all(item.kind != "ocr" for item in trainer.buffer.items)


def test_watermark_survives_the_mp4(tmp_path: Path) -> None:
    config = load_config(tmp_path)
    path = generate_video(
        config,
        "3_speculative",
        "maybe later",
        spec=VideoSpec(width=320, height=176, fps=4, seconds=1),
    )
    note = path.with_suffix(".txt").read_text(encoding="utf-8")
    ident = match_text(note, config).ident
    reader = imageio.get_reader(path)
    try:
        frame = Image.fromarray(reader.get_data(0))
    finally:
        reader.close()
    assert read_mark(frame) == ident[:8]


def test_lossless_mark_roundtrip() -> None:
    image = Image.new("RGB", (320, 180), (20, 30, 40))
    ident = "ab" * 16
    assert read_mark(embed_mark(image, ident)) == ident[:8]


def test_pipeline_flags_a_shown_output(tmp_path: Path) -> None:
    config = load_config(tmp_path)
    path = write_stamped(config, "docs/again.txt", "A long enough body that the hash is checked properly.\n", "action_doc")
    shown = path.read_text(encoding="utf-8")

    class Reader:
        def read(self, _image):
            return OCRResult(text=shown, words=[], available=True, engine="fake", note="")

    class Grab:
        def grab(self):
            return type("F", (), {"image": Image.new("RGB", (80, 60), "white")})()

    observation = PerceptionPipeline(config, grabber=Grab(), ocr=Reader()).once()
    assert observation.self_output is True


def test_ingest_command_reviews_a_file(tmp_path: Path, capsys) -> None:
    from stylus.cli import main

    config = load_config(tmp_path)
    path = write_stamped(config, "code/idea.suggestion.txt", "Join the pieces instead of adding strings.\n", "code_suggestion")
    code = main(
        ["--root", str(tmp_path), "ingest", str(path), "--rating", "less_good", "--why", "the diff was too broad"]
    )
    assert code == 0
    printed = capsys.readouterr().out
    assert "not new external data" in printed
    assert "too broad" in printed
    trainer = Trainer(config, backend="numpy", seed=1)
    # A fresh trainer does not see the review the CLI stored on its own trainer,
    # but the file is still recognizable.
    assert ingest_shown_path(config, trainer, path, rating="good", why="clear")
    assert any(item.kind == "self_review" for item in trainer.buffer.items)
