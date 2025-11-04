import warnings
from pathlib import Path

import geopandas as gpd
import shapely
from openslide import open_slide
from tqdm import tqdm

from vetr_ai import get_array_from_slide_region

from .yolo_predictor import YoloPredictor


class YoloSegmPredictor(YoloPredictor):
    def __init__(
        self,
        *args,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)

    def predict(self, destination_path: Path):
        """Generate prediction and save it to a TIFF file."""
        slide = open_slide(self.image_path)
        rows = {
            "geometry": [],
            "name": [],
        }
        for coord in tqdm(self.tile_coordinates, initial=1):
            tile = get_array_from_slide_region(slide=slide, region=coord)
            with warnings.catch_warnings():
                warnings.simplefilter(action="ignore", category=FutureWarning)
                results = self.model(tile)
            if not results[0].masks:
                continue
            for cont in results[0].masks.xy:
                poly = shapely.Polygon(cont + coord[:2])
                rows["geometry"].append(poly)
                rows["name"].append("tissue")
        df = gpd.GeoDataFrame(rows)
        result = []
        for n in df["name"].unique():
            polygon_union = shapely.unary_union(
                [shapely.make_valid(x) for x in df.loc[df["name"] == n, "geometry"]]
            )
            for poly in polygon_union.geoms:
                if isinstance(poly, shapely.Polygon):
                    result.append(
                        {
                            "name": n,
                            "geometry": poly,
                        }
                    )
        df = gpd.GeoDataFrame(result)

        if destination_path.suffix == "":
            destination_path = destination_path / f"{self.image_path.stem}.geojson"
        destination_path.parent.mkdir(parents=True, exist_ok=True)
        with open(destination_path.parent / f"{destination_path.stem}.geojson", "w") as f:
            f.write(df.to_json(na="drop"))
