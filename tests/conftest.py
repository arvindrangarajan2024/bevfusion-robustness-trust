"""Make the ROS-free modules importable without building the ROS 2 workspace."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
for pkg in ("fault_injector", "trust_monitor", "bev_perception"):
    sys.path.insert(0, str(ROOT / "ros2_ws" / "src" / pkg))
sys.path.insert(0, str(ROOT))


@pytest.fixture
def img():
    """Synthetic textured frame: gradient plus checkerboard, so it has both brightness and edges."""
    rng = np.random.default_rng(0)
    h, w = 450, 800
    yy, xx = np.mgrid[0:h, 0:w]
    base = (xx / w * 120 + 60).astype(np.float32)
    checker = (((yy // 25) + (xx // 25)) % 2) * 60
    noise = rng.normal(0, 5, (h, w))
    grey = np.clip(base + checker + noise, 0, 255).astype(np.uint8)
    return np.stack([grey] * 3, axis=-1)
