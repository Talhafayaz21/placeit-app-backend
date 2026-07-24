import numpy as np

from app.ai.sam2.segmenter import _mask_to_rle


def _decode_rle(rle) -> np.ndarray:
    """Reference decoder used only by this test, mirroring COCO's
    column-major RLE convention, to verify _mask_to_rle's output
    actually reconstructs the original mask."""
    h, w = rle.size
    flat = np.zeros(h * w, dtype=bool)
    pos = 0
    value = False
    for count in rle.counts:
        if value:
            flat[pos : pos + count] = True
        pos += count
        value = not value
    return flat.reshape((w, h)).T


def test_rle_roundtrip_simple_mask() -> None:
    mask = np.zeros((5, 5), dtype=bool)
    mask[1:3, 1:3] = True
    assert np.array_equal(mask, _decode_rle(_mask_to_rle(mask)))


def test_rle_roundtrip_random_mask() -> None:
    rng = np.random.default_rng(0)
    mask = rng.random((20, 30)) > 0.5
    assert np.array_equal(mask, _decode_rle(_mask_to_rle(mask)))


def test_rle_roundtrip_all_false() -> None:
    mask = np.zeros((4, 4), dtype=bool)
    assert np.array_equal(mask, _decode_rle(_mask_to_rle(mask)))


def test_rle_roundtrip_all_true() -> None:
    mask = np.ones((4, 4), dtype=bool)
    assert np.array_equal(mask, _decode_rle(_mask_to_rle(mask)))
