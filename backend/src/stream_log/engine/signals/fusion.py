"""Voice energy ("arousal") from the audio signals."""

from __future__ import annotations

import numpy as np

from stream_log.engine.signals.common import nan0, robust_z, smooth


def arousal(signals: dict[str, np.ndarray]) -> np.ndarray:
    """Voice energy: loudness + pitch movement while someone is talking."""
    z = 0.6 * nan0(robust_z(signals["loudness"])) + 0.4 * nan0(robust_z(signals["pitch_std"]))
    return smooth(np.where(signals["speech"] > 0.2, z, np.minimum(z, 0)), 5)
