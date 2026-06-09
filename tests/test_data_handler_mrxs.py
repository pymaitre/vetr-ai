from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pytest
from PIL import Image

from vetr_ai.dataset import GeojsonTile, Region
from vetr_ai.utils import Instance, get_array_from_slide_region


@pytest.fixture
def image_path() -> Path:
    """Path of the image used by this test module."""
    return Path(__file__).parent / "mrxs" / "train_images" / "CMU-1-Saved-1_16.mrxs"


@pytest.fixture
def expected_image_path() -> Path:
    """Path of the image with segmentation used by this test module."""
    return Path(__file__).parent / "mrxs" / "expected_segmentation.png"


def test_tile_image(image_path: Path, expected_image_path: Path, tmp_path: Path):
    region_size = (7436, 15494)
    out_size = (1859, 3873)
    tile = GeojsonTile(
        name=image_path.stem,
        file_format=".mrxs",
        tile_number=0,
        base_dir=image_path.parents[1],
        instance=Instance.segmentation,
        region=Region(origin=(0, 0), size=region_size, out_size=out_size),
    )
    tile.read_data()

    rescale_factor = np.array(region_size) / np.array(out_size)
    plot_segmentation = tile.segmentations[0]
    plot_segmentation = plot_segmentation.scale(*rescale_factor, origin=(-0.5, -0.5))
    segmentation_bounds = np.array(
        (*plot_segmentation.array.min(axis=0), *plot_segmentation.array.max(axis=0)),
        dtype=int,
    )
    generated_segmentation_path = tmp_path / "new_expected_img.png"
    plt.imshow(
        get_array_from_slide_region(
            tile.image_slide,
            region=(*segmentation_bounds[:2], *(segmentation_bounds[2:] - segmentation_bounds[:2])),
            slide_level=0,
        )
    )
    plt.plot(*(plot_segmentation.array - segmentation_bounds[:2]).T)
    plt.savefig(generated_segmentation_path, dpi=200)

    expected_image = Image.open(expected_image_path)
    generated_image = Image.open(generated_segmentation_path)
    assert expected_image.size == generated_image.size
    assert list(expected_image.getdata()) == list(generated_image.getdata())
