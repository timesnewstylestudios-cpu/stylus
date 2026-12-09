"""A small DSL of grid transforms.

Each operation is total on a valid grid or returns None when the result
would be empty or larger than 30 on a side. Programs are sequences of these
operations. Shorter sequences are tried first.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from stylus.arc.tasks import Grid

OpFn = Callable[[Grid], Grid | None]


@dataclass(frozen=True)
class Op:
    name: str
    fn: OpFn

    def __call__(self, grid: Grid) -> Grid | None:
        return self.fn(grid)


def height(grid: Grid) -> int:
    return len(grid)


def width(grid: Grid) -> int:
    return len(grid[0]) if grid else 0


def _ok(grid: Grid) -> Grid | None:
    if not grid or not grid[0]:
        return None
    if height(grid) > 30 or width(grid) > 30:
        return None
    return grid


def rot90(grid: Grid) -> Grid | None:
    return _ok(tuple(tuple(grid[height(grid) - 1 - row][col] for row in range(height(grid))) for col in range(width(grid))))


def rot180(grid: Grid) -> Grid | None:
    return _ok(tuple(tuple(reversed(row)) for row in reversed(grid)))


def rot270(grid: Grid) -> Grid | None:
    once = rot90(grid)
    return None if once is None else rot180(once)


def flip_h(grid: Grid) -> Grid | None:
    return _ok(tuple(tuple(reversed(row)) for row in grid))


def flip_v(grid: Grid) -> Grid | None:
    return _ok(tuple(reversed(grid)))


def transpose(grid: Grid) -> Grid | None:
    return _ok(tuple(tuple(grid[row][col] for row in range(height(grid))) for col in range(width(grid))))


def background(grid: Grid) -> int:
    counts: dict[int, int] = {}
    for row in grid:
        for cell in row:
            counts[cell] = counts.get(cell, 0) + 1
    return max(counts, key=lambda color: (counts[color], -color))


def crop_content(grid: Grid) -> Grid | None:
    bg = background(grid)
    rows = [index for index, row in enumerate(grid) if any(cell != bg for cell in row)]
    cols = [index for index in range(width(grid)) if any(grid[row][index] != bg for row in range(height(grid)))]
    if not rows or not cols:
        return None
    cropped = tuple(tuple(grid[row][col] for col in range(cols[0], cols[-1] + 1)) for row in range(rows[0], rows[-1] + 1))
    if cropped == grid:
        return None
    return _ok(cropped)


def _gravity(grid: Grid, axis: str) -> Grid | None:
    bg = background(grid)
    h, w = height(grid), width(grid)
    canvas = [[bg for _ in range(w)] for _ in range(h)]
    if axis == "down":
        for col in range(w):
            cells = [grid[row][col] for row in range(h) if grid[row][col] != bg]
            for offset, cell in enumerate(cells):
                canvas[h - len(cells) + offset][col] = cell
    elif axis == "up":
        for col in range(w):
            cells = [grid[row][col] for row in range(h) if grid[row][col] != bg]
            for offset, cell in enumerate(cells):
                canvas[offset][col] = cell
    elif axis == "left":
        for row in range(h):
            cells = [cell for cell in grid[row] if cell != bg]
            for offset, cell in enumerate(cells):
                canvas[row][offset] = cell
    else:
        for row in range(h):
            cells = [cell for cell in grid[row] if cell != bg]
            for offset, cell in enumerate(cells):
                canvas[row][w - len(cells) + offset] = cell
    result = tuple(tuple(row) for row in canvas)
    if result == grid:
        return None
    return result


def replace_color(source: int, target: int) -> OpFn:
    def _apply(grid: Grid) -> Grid | None:
        if source == target or not any(cell == source for row in grid for cell in row):
            return None
        return tuple(tuple(target if cell == source else cell for cell in row) for row in grid)

    return _apply


def scale2(grid: Grid) -> Grid | None:
    if height(grid) * 2 > 30 or width(grid) * 2 > 30:
        return None
    rows = []
    for row in grid:
        wide = tuple(cell for cell in row for _ in range(2))
        rows.append(wide)
        rows.append(wide)
    return _ok(tuple(rows))


def colors_in(grid: Grid) -> list[int]:
    found: set[int] = set()
    for row in grid:
        found.update(row)
    return sorted(found)


def geometric_ops() -> list[Op]:
    return [
        Op("rot90", rot90),
        Op("rot180", rot180),
        Op("rot270", rot270),
        Op("flip_h", flip_h),
        Op("flip_v", flip_v),
        Op("transpose", transpose),
        Op("crop", crop_content),
        Op("gravity_down", lambda grid: _gravity(grid, "down")),
        Op("gravity_up", lambda grid: _gravity(grid, "up")),
        Op("gravity_left", lambda grid: _gravity(grid, "left")),
        Op("gravity_right", lambda grid: _gravity(grid, "right")),
        Op("scale2", scale2),
    ]


def color_ops(grids: list[Grid]) -> list[Op]:
    present: set[int] = set()
    for grid in grids:
        present.update(colors_in(grid))
    ops = []
    for source in sorted(present):
        for target in range(10):
            if source == target:
                continue
            ops.append(Op(f"replace_{source}_{target}", replace_color(source, target)))
    return ops


def apply_program(grid: Grid, program: tuple[Op, ...]) -> Grid | None:
    current: Grid | None = grid
    for op in program:
        if current is None:
            return None
        current = op(current)
    return current
