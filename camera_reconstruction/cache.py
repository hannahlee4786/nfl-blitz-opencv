"""Load the integrated field tracker cache for camera reconstruction."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from .types import FieldCache

VALID_STATUSES = frozenset(("fresh", "chained", "stale"))

# The player pipeline reports x from the goal line. Camera geometry uses the
# complete 120-yard field, whose left end-zone boundary is x=0.
WORLD_TO_FIELD = np.asarray(
    ((1.0, 0.0, 10.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
    dtype=np.float64,
)


def _validate(matrices: NDArray[np.float64], statuses: tuple[str, ...]) -> None:
    if matrices.ndim != 3 or matrices.shape[1:] != (3, 3):
        raise ValueError(
            "Field cache A must have shape (frames, 3, 3); "
            f"received {matrices.shape}."
        )
    if len(matrices) != len(statuses):
        raise ValueError("Field cache A and status must contain the same number of frames.")
    if not np.isfinite(matrices).all():
        raise ValueError("Field cache homographies must contain only finite values.")
    if any(status not in VALID_STATUSES for status in statuses):
        unknown = sorted(set(statuses) - VALID_STATUSES)
        raise ValueError(f"Field cache contains an unknown status: {unknown}.")
    determinants = np.linalg.det(matrices)
    if np.any(np.abs(determinants) < 1e-12):
        raise ValueError("Field cache contains a singular homography.")


def load_field_cache(
    path: Path,
    expected_frames: int | None = None,
) -> FieldCache:
    """Return a validated cache written by ``pipeline/track_clip4.py``."""

    with np.load(path, allow_pickle=False) as data:
        if "A" not in data or "status" not in data:
            raise ValueError("Field cache must contain A and status arrays.")
        matrices = np.asarray(data["A"], dtype=np.float64).copy()
        statuses = tuple(str(value) for value in np.asarray(data["status"]).tolist())

    _validate(matrices, statuses)
    if expected_frames is not None and len(matrices) != expected_frames:
        raise ValueError(
            f"Video has {expected_frames} frames but field cache contains {len(matrices)}."
        )
    matrices.setflags(write=False)
    return FieldCache(matrices, statuses)


def world_to_field_homographies(cache: FieldCache) -> NDArray[np.float64]:
    """Convert image-to-player-world matrices into full-field-to-image matrices."""

    image_to_field = WORLD_TO_FIELD[None, :, :] @ cache.homographies
    field_to_image = np.linalg.inv(image_to_field)
    field_to_image /= field_to_image[:, 2:3, 2:3]
    field_to_image.setflags(write=False)
    return field_to_image
