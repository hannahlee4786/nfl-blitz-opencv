"""Immutable records exchanged by reverse-camera stages."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class FieldCache:
    """Validated image-to-player-world homographies and their fit status."""

    homographies: NDArray[np.float64]
    statuses: tuple[str, ...]
