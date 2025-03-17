from pathlib import Path
import tempfile

import numpy as np
import pandas as pd

from vetr_ai.dataset.validation import read_train_csv, split_patients, check_slide

TEST_DATASET_PATH = Path(__file__).parent / "panda"


def test_read_train_csv():
    """
    The dataset has 4 rows and 4 columns.

    Ensure that no other rows/columns are added.
    """
    csv_dataset = read_train_csv(TEST_DATASET_PATH)
    assert csv_dataset.shape == (4, 4)


def test_check_slide_correct():
    is_valid, has_image, size = check_slide(TEST_DATASET_PATH / "train_images" / "0001a.tiff")
    assert is_valid
    assert has_image
    assert size == (25, 20)


def test_check_slide_nonexisting():
    is_valid, has_image, size = check_slide(TEST_DATASET_PATH / "train_images" / "0001b.tiff")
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


def test_split_patients():
    csv_dataset = read_train_csv(TEST_DATASET_PATH)
    valid_df, invalid_df = split_patients(csv_dataset, TEST_DATASET_PATH)
    pd.testing.assert_frame_equal(valid_df, csv_dataset.loc[[0]])  # only one valid patient
    assert invalid_df.shape == (3, 8)  # three invalid patients
    pd.testing.assert_frame_equal(
        invalid_df.iloc[:, :4], csv_dataset.iloc[1:].reset_index(drop=True)
    )
