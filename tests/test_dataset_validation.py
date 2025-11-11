from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from vetr_ai.dataset.validation import check_slide, read_train_csv, split_patients


@pytest.fixture
def dataset_path() -> Path:
    """Path of the dummy panda-like dataset used for testing."""
    return Path(__file__).parent / "panda"


def test_read_train_csv(dataset_path: Path):
    """
    The dataset has 4 rows and 4 columns.

    Ensure that no other rows/columns are added.
    """
    csv_dataset = read_train_csv(dataset_path)
    assert csv_dataset.shape == (5, 4)


def test_check_slide_correct(dataset_path: Path):
    is_valid, has_image, size = check_slide(dataset_path / "train_images" / "0001a.tiff")
    assert is_valid
    assert has_image
    assert size == (25, 20)


def test_check_slide_nonexisting(dataset_path: Path):
    is_valid, has_image, size = check_slide(dataset_path / "train_images" / "0001b.tiff")
    assert not is_valid
    assert not has_image
    assert np.isnan(size)


def test_check_slide_nontiff(tmp_path: Path):
    tiff_path = tmp_path / "temp.tiff"
    tiff_path.write_text("Not a tiff file.")
    is_valid, has_image, size = check_slide(tiff_path)
    assert not is_valid
    assert has_image
    assert np.isnan(size)


def test_split_patients(dataset_path: Path):
    csv_dataset = read_train_csv(dataset_path)
    valid_df, invalid_df = split_patients(csv_dataset, dataset_path)
    pd.testing.assert_frame_equal(valid_df, csv_dataset.loc[[0, 4]])  # only two valid patients
    assert invalid_df.shape == (3, 8)  # three invalid patients
    pd.testing.assert_frame_equal(
        invalid_df.iloc[:, :4], csv_dataset.iloc[1:4].reset_index(drop=True)
    )
