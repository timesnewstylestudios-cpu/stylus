"""Four video categories. Imagined frames are marked. Clips stay short."""

from pathlib import Path

import imageio.v2 as imageio
from PIL import Image

from stylus.config import load_config
from stylus.outputs.video import (
    VideoSpec,
    classify_video,
    frame_is_marked_imagined,
    generate_all,
    generate_video,
    imagined_frame,
    real_frame,
)


def test_defaults_are_720p_low_fps_and_under_a_minute() -> None:
    spec = VideoSpec()
    assert (spec.width, spec.height) == (1280, 720)
    assert spec.fps <= 8
    assert spec.frame_count / spec.fps <= 60


def test_categories_follow_evidence() -> None:
    assert classify_video("export the report", has_observation=True) == "1_known"
    assert classify_video("speed up parser.py carefully", has_observation=False) == "2_unseen_feasible"
    assert classify_video("go", has_observation=False) == "3_speculative"


def test_imagined_banner_is_visible_and_captures_are_not() -> None:
    size = (320, 180)
    imagined = imagined_frame(size, "A drawn cursor. Not performed.", cursor=[(40, 60), (100, 80)])
    assert frame_is_marked_imagined(imagined)
    capture = Image.new("RGB", (200, 100), (20, 80, 200))
    real = real_frame(capture, size, "Stored capture.")
    assert frame_is_marked_imagined(real) is False


def test_mp4_roundtrip_and_duration(tmp_path: Path) -> None:
    config = load_config(tmp_path)
    spec = VideoSpec(width=320, height=176, fps=4, seconds=1)
    capture = Image.new("RGB", (160, 90), (30, 90, 200))
    paths = generate_all(
        config,
        "open the export menu",
        spec=spec,
        real_frames=[capture],
        review_notes=[
            "Most important: the last reply was marked bad because it skipped the screen.",
            "Less important: wording of a caption nobody complained about.",
        ],
    )
    assert set(paths) == {"1_known", "2_unseen_feasible", "3_speculative", "4_self_review"}
    for category, path in paths.items():
        assert path.parent.name == category
        assert path.stat().st_size > 500
        reader = imageio.get_reader(path)
        try:
            frame = reader.get_data(0)
            count = reader.count_frames()
        finally:
            reader.close()
        assert count / spec.fps < 60
        image = Image.fromarray(frame)
        if category == "1_known":
            assert frame_is_marked_imagined(image) is False
        else:
            assert frame_is_marked_imagined(image) is True
    known = imageio.get_reader(paths["1_known"])
    try:
        last = Image.fromarray(known.get_data(known.count_frames() - 1))
    finally:
        known.close()
    # The known clip ends on the imagined cursor path.
    assert frame_is_marked_imagined(last) is True
    note = paths["4_self_review"].with_suffix(".txt")
    assert note.is_file()
    assert note.read_text(encoding="utf-8").startswith("# stylus-output-v1")


def test_single_category_file_lands_in_its_folder(tmp_path: Path) -> None:
    config = load_config(tmp_path)
    path = generate_video(
        config,
        "3_speculative",
        "maybe",
        spec=VideoSpec(width=320, height=176, fps=4, seconds=1),
    )
    assert path.parent.name == "3_speculative"
    assert path.suffix == ".mp4"
