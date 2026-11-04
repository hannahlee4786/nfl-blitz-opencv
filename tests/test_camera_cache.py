from pathlib import Path

import numpy as np
import pytest

from camera_reconstruction.cache import (
    load_field_cache,
    world_to_field_homographies,
)


def _write_cache(
    path: Path,
    matrices: np.ndarray,
    statuses: tuple[str, ...] = ("fresh", "chained"),
) -> None:
    np.savez(path, A=matrices, status=np.asarray(statuses), stamp=1.0)


def test_loads_cache_and_converts_goal_line_world_to_full_field(tmp_path):
    path = tmp_path / "field.npz"
    matrices = np.stack((np.eye(3), np.diag((2.0, 3.0, 1.0))))
    _write_cache(path, matrices)

    cache = load_field_cache(path, expected_frames=2)
    homographies = world_to_field_homographies(cache)

    assert cache.statuses == ("fresh", "chained")
    assert not cache.homographies.flags.writeable
    assert np.allclose(
        homographies[0],
        np.array(((1.0, 0.0, -10.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))),
    )
    assert np.allclose(
        homographies[1],
        np.array(((0.5, 0.0, -5.0), (0.0, 1 / 3, 0.0), (0.0, 0.0, 1.0))),
    )


@pytest.mark.parametrize(
    ("matrices", "statuses", "message"),
    [
        (np.zeros((2, 2, 2)), ("fresh", "chained"), "shape"),
        (
            np.array((np.eye(3), np.full((3, 3), np.nan))),
            ("fresh", "chained"),
            "finite",
        ),
        (
            np.array((np.eye(3), np.zeros((3, 3)))),
            ("fresh", "chained"),
            "singular",
        ),
        (np.array((np.eye(3), np.eye(3))), ("fresh", "mystery"), "status"),
        (np.array((np.eye(3), np.eye(3))), ("fresh",), "same number"),
    ],
)
def test_rejects_invalid_field_caches(tmp_path, matrices, statuses, message):
    path = tmp_path / "field.npz"
    _write_cache(path, matrices, statuses)

    with pytest.raises(ValueError, match=message):
        load_field_cache(path)


def test_rejects_cache_with_wrong_video_frame_count(tmp_path):
    path = tmp_path / "field.npz"
    _write_cache(path, np.array((np.eye(3), np.eye(3))))

    with pytest.raises(ValueError, match="3.*2"):
        load_field_cache(path, expected_frames=3)


def test_rejects_cache_missing_required_arrays(tmp_path):
    path = tmp_path / "field.npz"
    np.savez(path, unrelated=np.eye(3))

    with pytest.raises(ValueError, match="A.*status"):
        load_field_cache(path)
