"""Test module for openslide utils."""

import numpy as np

from vetr_ai.utils import pad


def test_pad_square_mask():
    square_mask = np.ones((10, 10))
    padded_mask = pad(square_mask, 0)
    np.testing.assert_equal(padded_mask, square_mask)


def test_pad_nonsquare_mask():
    square_mask = np.ones((10, 9))
    padded_mask = pad(square_mask, 0)
    assert padded_mask.shape == (10, 10)
    np.testing.assert_equal(padded_mask[:, :9], square_mask)
    np.testing.assert_equal(padded_mask[:, 9:], np.zeros((10, 1)))


def test_pad_nonsquare_mask2():
    square_mask = np.ones((9, 10))
    padded_mask = pad(square_mask, 0)
    assert padded_mask.shape == (10, 10)
    np.testing.assert_equal(padded_mask[:9, :], square_mask)
    np.testing.assert_equal(padded_mask[9:, :], np.zeros((1, 10)))


def test_pad_square_image():
    square_mask = np.ones((10, 10, 3))
    padded_mask = pad(square_mask, 0xFF)
    np.testing.assert_equal(padded_mask, square_mask)


def test_pad_nonsquare_image():
    square_mask = np.ones((10, 9, 3))
    padded_mask = pad(square_mask, 255)
    assert padded_mask.shape == (10, 10, 3)
    np.testing.assert_equal(padded_mask[:, :9], square_mask)
    np.testing.assert_equal(padded_mask[:, 9:], np.ones((10, 1, 3)) * 255)


def test_pad_nonsquare_image2():
    square_mask = np.ones((9, 10, 3))
    padded_mask = pad(square_mask, 255)
    assert padded_mask.shape == (10, 10, 3)
    np.testing.assert_equal(padded_mask[:9, :], square_mask)
    np.testing.assert_equal(padded_mask[9:, :], np.ones((1, 10, 3)) * 255)
