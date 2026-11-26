import numpy as np
import pytest
from PIL import Image

from videoanalyser.frames import Frame


@pytest.fixture
def make_frame():
    def _make(i: int, w: int = 224, h: int = 126, ts: float | None = None) -> Frame:
        img = Image.fromarray(np.zeros((h, w, 3), dtype=np.uint8))
        return Frame(index=i, timestamp=i * 0.5 if ts is None else ts, image=img)

    return _make
