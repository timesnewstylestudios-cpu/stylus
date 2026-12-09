"""Short mp4 illustrations in four categories.

Default geometry is 1280x720 at 4 fps. A clip stays under 60 seconds. Real
frames are stored captures, letterboxed. Everything drawn on top of a blank
canvas is an imagined frame: a red banner reads "IMAGINED FRAME — NOT A
CAPTURE" and a red border stays up for the whole frame. Stylus does not
perform the cursor motion it draws.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import uuid

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw

from stylus.config import Config
from stylus.learning.decompose import decompose, planner_confidence
from stylus.outputs.provenance import write_stamped
from stylus.provenance.mark import embed_mark
from stylus.perception.store import ObservationStore

CATEGORIES = (
    "1_known",
    "2_unseen_feasible",
    "3_speculative",
    "4_self_review",
)

_IMAGINED_BANNER = "IMAGINED FRAME — NOT A CAPTURE"


@dataclass(frozen=True)
class VideoSpec:
    width: int = 1280
    height: int = 720
    fps: int = 4
    seconds: float = 8.0

    def __post_init__(self) -> None:
        if self.fps < 1 or self.fps > 8:
            raise ValueError("fps must be from 1 to 8")
        if self.seconds <= 0 or self.seconds > 45:
            raise ValueError("seconds must be in (0, 45] so the file stays under 60s")
        if self.width % 2 or self.height % 2:
            raise ValueError("width and height must be even")

    @property
    def frame_count(self) -> int:
        return max(2, int(self.fps * self.seconds))


def classify_video(task: str, *, has_observation: bool) -> str:
    """Pick the primary category. Self-review is always generated separately."""

    if has_observation:
        return "1_known"
    if planner_confidence(task) >= 0.4:
        return "2_unseen_feasible"
    return "3_speculative"


def generate_video(
    config: Config,
    category: str,
    task: str,
    *,
    spec: VideoSpec | None = None,
    real_frames: list[Image.Image] | None = None,
    notes: list[str] | None = None,
) -> Path:
    if category not in CATEGORIES:
        raise ValueError(f"unknown category {category}")
    spec = spec or VideoSpec()
    frames = _storyboard(category, task, spec, real_frames or [], notes or [])
    if len(frames) > spec.frame_count:
        frames = frames[: spec.frame_count]
    ident = uuid.uuid4().hex
    frames = [embed_mark(frame, ident) for frame in frames]
    folder = config.videos_dir / category
    folder.mkdir(parents=True, exist_ok=True)
    # The mp4 itself is binary. A sibling text file carries the provenance header.
    slug = _slug(task, category)
    note_path = write_stamped(
        config,
        f"videos/{category}/{slug}.txt",
        _note_body(category, task, spec, len(frames)),
        kind="video_note",
        ident=ident,
    )
    video_path = note_path.with_suffix(".mp4")
    _write_mp4(video_path, frames, spec.fps, comment=f"stylus-output-v1 id={ident}")
    return video_path


def generate_all(
    config: Config,
    task: str,
    *,
    spec: VideoSpec | None = None,
    real_frames: list[Image.Image] | None = None,
    review_notes: list[str] | None = None,
) -> dict[str, Path]:
    real_frames = real_frames if real_frames is not None else load_recent_frames(config)
    primary = classify_video(task, has_observation=bool(real_frames))
    paths = {}
    for category in CATEGORIES:
        notes = review_notes if category == "4_self_review" else []
        # The primary category is the one that uses real frames. The others
        # are illustrations and must not pretend the capture was theirs.
        frames = real_frames if category == "1_known" else []
        if category != "1_known" and category != primary and category != "4_self_review":
            notes = [f"Primary category for this task was {primary}."]
        paths[category] = generate_video(
            config,
            category,
            task,
            spec=spec,
            real_frames=frames,
            notes=notes,
        )
    return paths


def load_recent_frames(config: Config, limit: int = 3) -> list[Image.Image]:
    images = []
    for observation in ObservationStore(config).latest(limit):
        if not observation.frame_path:
            continue
        path = Path(observation.frame_path)
        if path.is_file():
            images.append(Image.open(path).convert("RGB"))
    return images


def imagined_frame(size: tuple[int, int], caption: str, cursor: list[tuple[int, int]] | None = None) -> Image.Image:
    width, height = size
    image = Image.new("RGB", size, (32, 34, 40))
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, width - 1, height - 1), outline=(210, 40, 40), width=8)
    draw.rectangle((0, 0, width, 36), fill=(176, 28, 28))
    draw.text((12, 10), _IMAGINED_BANNER, fill=(255, 255, 255))
    draw.rectangle((64, 72, width - 64, height - 80), outline=(210, 210, 210), width=2)
    if cursor and len(cursor) >= 2:
        draw.line(cursor, fill=(255, 90, 90), width=3)
        tip_x, tip_y = cursor[-1]
        draw.polygon([(tip_x, tip_y), (tip_x + 16, tip_y + 6), (tip_x + 5, tip_y + 16)], fill=(255, 220, 60))
    _caption_bar(draw, size, caption)
    return _shade_caption(image)


def real_frame(capture: Image.Image, size: tuple[int, int], caption: str) -> Image.Image:
    width, height = size
    canvas = Image.new("RGB", size, (12, 12, 14))
    image = capture.convert("RGB")
    image.thumbnail((width - 16, height - 96), Image.Resampling.BILINEAR)
    canvas.paste(image, ((width - image.width) // 2, 40 + max(0, (height - 96 - image.height) // 2)))
    draw = ImageDraw.Draw(canvas)
    draw.rectangle((0, 0, 150, 28), fill=(16, 40, 24))
    draw.text((8, 6), "CAPTURE", fill=(190, 230, 190))
    _caption_bar(draw, size, caption)
    return _shade_caption(canvas)


def frame_is_marked_imagined(image: Image.Image) -> bool:
    """True when the top banner is the red imagined marker, not a capture chip."""

    pixel = image.convert("RGB").getpixel((4, 4))
    red, green, blue = pixel[:3]
    return red > 140 and red > green + 60 and red > blue + 60


def _caption_bar(draw: ImageDraw.ImageDraw, size: tuple[int, int], caption: str) -> None:
    width, height = size
    draw.rectangle((0, height - 44, width, height), fill=(0, 0, 0))
    draw.text((12, height - 30), caption[:140], fill=(235, 235, 235))


def _shade_caption(image: Image.Image) -> Image.Image:
    """Run the caption band through the hot-path blender. Alpha is small so the text stays readable."""

    import numpy as np

    from stylus.native import blend_bar

    array = np.asarray(image).copy()
    height = array.shape[0]
    blend_bar(array, height - 44, height, 0, 0, 0, 0.15)
    return Image.fromarray(array)


def _storyboard(category: str, task: str, spec: VideoSpec, real_frames: list[Image.Image], notes: list[str]) -> list[Image.Image]:
    size = (spec.width, spec.height)
    frames: list[Image.Image] = []
    if category == "1_known":
        if real_frames:
            for image in real_frames:
                frames.append(real_frame(image, size, f"Stored capture for: {task}"))
            frames.append(
                imagined_frame(
                    size,
                    "A person might move the pointer along this path. Not performed.",
                    cursor=[(80, 120), (180, 160), (280, 200)],
                )
            )
        else:
            frames.append(imagined_frame(size, f"No stored capture matches '{task}'. Nothing here is known footage."))
    elif category == "2_unseen_feasible":
        frames.append(imagined_frame(size, f"Not seen on screen. The planner thinks the pieces of '{task}' are available."))
        frames.append(imagined_frame(size, "Illustrated steps only. Stylus will not click.", cursor=[(90, 140), (220, 180)]))
    elif category == "3_speculative":
        frames.append(imagined_frame(size, f"Speculative. Planner confidence for '{task}' is low."))
        frames.append(imagined_frame(size, "This drawing is a guess, not a capture and not a plan with evidence."))
    else:
        if not notes:
            notes = [
                "Self review: no bad feedback is stored yet.",
                "Most important so far: do not imitate a reply the user marks bad.",
                "Less important so far: polish on replies nobody has rated.",
            ]
        for note in notes:
            frames.append(imagined_frame(size, note))
    while len(frames) < spec.frame_count:
        frames.append(frames[-1].copy())
    return frames


def _write_mp4(path: Path, frames: list[Image.Image], fps: int, comment: str = "") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    params = ["-pix_fmt", "yuv420p", "-crf", "18"]
    if comment:
        params.extend(["-metadata", f"comment={comment}"])
    writer = imageio.get_writer(
        path,
        fps=fps,
        codec="libx264",
        macro_block_size=1,
        ffmpeg_params=params,
    )
    try:
        for frame in frames:
            writer.append_data(np.asarray(frame.convert("RGB")))
    finally:
        writer.close()


def _note_body(category: str, task: str, spec: VideoSpec, n_frames: int) -> str:
    seconds = n_frames / spec.fps
    tree = decompose(task)
    return (
        f"category: {category}\n"
        f"task: {task}\n"
        f"size: {spec.width}x{spec.height}\n"
        f"fps: {spec.fps}\n"
        f"frames: {n_frames}\n"
        f"seconds: {seconds:.2f}\n"
        "Imagined frames carry a red banner reading "
        f"'{_IMAGINED_BANNER}'. Captured frames are labeled CAPTURE and have no red banner.\n"
        "No action in this video was performed.\n\n"
        f"planner confidence: {tree.confidence:.2f}\n"
    )


def _slug(task: str, category: str) -> str:
    words = "".join(ch if ch.isalnum() else "_" for ch in task.lower())
    while "__" in words:
        words = words.replace("__", "_")
    words = words.strip("_")[:40] or "task"
    return f"{category}_{words}"
