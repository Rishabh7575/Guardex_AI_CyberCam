"""Stage 1 smoke tests for environment inspection and preview helpers."""

import numpy as np

from main import check_environment, draw_preview_overlay


def test_check_environment_returns_expected_keys():
    info = check_environment()
    assert "python_version" in info
    assert "opencv_version" in info
    assert "numpy_version" in info
    assert "opencv_cuda_devices" in info
    assert "torch_cuda_available" in info


def test_draw_preview_overlay_preserves_shape():
    blank = np.zeros((480, 640, 3), dtype=np.uint8)
    out = draw_preview_overlay(blank, fps=30.0, camera_index=0, backend_name="CAP_DSHOW")
    assert out.shape == blank.shape
    assert np.count_nonzero(out) > 0
