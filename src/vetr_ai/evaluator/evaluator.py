import logging
import os
from pathlib import Path

import geopandas as gpd
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import openslide
import pandas as pd
from shapely.affinity import scale, translate
from shapely.geometry import MultiPolygon, Polygon
from shapely.ops import unary_union

from vetr_ai.contours import get_multipolygon_from_mask_slide

logger = logging.getLogger(__name__)


def load_geojson_geometry(geojson_path: Path, label_names: list[str] | None = None):
    """
    Load GeoJSON with GeoPandas and return a single (Multi)Polygon union.

    Args:
        geojson_path (Path): Path to the .geojson file.
        label_names (list[str]|None): Names to retain for the
            evaluator comparison.
    """
    if geojson_path.suffix.lower() != ".geojson":
        raise ValueError(f"Expected GeoJSON, got {geojson_path.suffix}: {geojson_path}")

    geo_df = gpd.read_file(geojson_path)

    if label_names is None:
        logger.warning(
            "Label_names is None: no filter applied, unioning all geometries in %s.",
            geojson_path.name,
        )
    else:
        geo_df = geo_df.loc[geo_df["name"].isin(label_names)]

    if geo_df.empty:
        logger.warning(
            "No geometries found in %s after filtering, returning None.", geojson_path.name
        )
        return None

    return unary_union(geo_df["geometry"].values.tolist())


class Evaluator:
    """
    Evaluates the similarity between ground truth and predicted masks using
    Intersection over Union (IoU) and DICE coefficient.

    Args:
        mask_gt (string): path to Ground truth mask.
        mask_pred (string): path to predicted mask.
        CSV_path (Path or None): Optional path to save evaluation metrics.
    """

    def __init__(
        self,
        mask_gt: str | Path,
        mask_pred: str | Path,
        label_names_gt: list[str] | None = None,
        label_names_pred: list[str] | None = None,
        CSV_path: Path = None,
    ):
        mask_gt = Path(mask_gt)
        if mask_gt.suffix == ".geojson":
            self.poly_gt = load_geojson_geometry(mask_gt, label_names=label_names_gt)
        elif mask_gt.suffix == ".tiff":
            slide_gt = openslide.open_slide(mask_gt)
            self.poly_gt = unary_union(get_multipolygon_from_mask_slide(slide_gt, class_id=0))
        else:
            raise ValueError("Invalid ground truth mask format")
        self.poly_pred = load_geojson_geometry(Path(mask_pred), label_names=label_names_pred)
        self.dice = None
        self.iou = None
        self._csv_path = CSV_path

    def __repr__(self):
        return f"DICE: {self.dice:.6f}\nIOU: {self.iou:.6f}"

    def calculate_IoU(self) -> float:
        """
        Calculates the Intersection over Union (IoU) score between ground truth and predicted polygons.

        Returns:
            float: IoU score between 0 and 1.
        """
        intersection = self.poly_gt.intersection(self.poly_pred).area
        union = self.poly_gt.union(self.poly_pred).area
        if union == 0:
            self.iou = 0.0
        else:
            self.iou = intersection / union
        return self.iou

    def calculate_DICE(self) -> float:
        """
        Calculates the DICE score between ground truth and predicted polygons.

        Returns:
            float: DICE score
        """
        iou = self.calculate_IoU()
        self.dice = (2 * iou) / (1 + iou)
        return self.dice

    def save_metrics(self, folder_path: str):
        """
        Write DICE and IOU scores to a csv file named "evaluator_results.csv"

        Args:
            string: folder path where to save csv report.
        """
        os.makedirs(folder_path, exist_ok=True)
        df = pd.DataFrame([{"DICE": self.dice, "IOU": self.iou}])
        file_path = os.path.join(folder_path, "evaluator_results.csv")
        df.to_csv(file_path, index=False)

    def _plot_geom(self, ax, geom, **kwargs):
        """
        Internal helper method to plot Polygon or MultiPolygon outlines on a Matplotlib axis.

        Args:
            ax (matplotlib.axes.Axes): Matplotlib axis to plot on.
            geom (shapely.geometry.Polygon or MultiPolygon): Geometry to plot.
            **kwargs: Additional keyword arguments to pass to ax.plot (e.g., color, linewidth).
        """
        if isinstance(geom, Polygon):
            x, y = geom.exterior.xy
            ax.plot(x, y, **kwargs)
            for interior in geom.interiors:
                xi, yi = interior.xy
                ax.plot(xi, yi, **kwargs)
        elif isinstance(geom, MultiPolygon):
            for g in geom.geoms:
                self._plot_geom(ax, g, **kwargs)
        else:
            try:
                x, y = geom.xy
                ax.plot(x, y, **kwargs)
            except Exception:
                pass

    def plot_overlay(self, wsi_path, max_w=8000, out_path=None):
        """
        Plot an overlay visualization of the ground truth and predicted segmentations on the WSI thumbnail.
        Displays or saves the plot as a PNG.

        Args:
            wsi_path (str): Path to the Whole Slide Image file.
            max_w (int, optional): Maximum width for the thumbnail to scale visualization. Default is 8000.
            out_path (str or None, optional): Directory path to save the overlay PNG. If None, displays the plot.
        """
        slide = openslide.OpenSlide(wsi_path)
        w, h = slide.dimensions
        xoff = int(slide.properties.get("openslide.bounds-x", 0))
        yoff = int(slide.properties.get("openslide.bounds-y", 0))

        thumb_w = min(max_w, w)
        thumb_h = int(h * (thumb_w / w))
        thumb = slide.get_thumbnail((thumb_w, thumb_h)).convert("RGB")
        down = w / thumb.size[0]

        poly_gt_s = scale(
            translate(self.poly_gt, xoff=xoff, yoff=yoff),
            xfact=1 / down,
            yfact=1 / down,
            origin=(0, 0),
        )
        poly_pred_s = scale(
            translate(self.poly_pred, xoff=xoff, yoff=yoff),
            xfact=1 / down,
            yfact=1 / down,
            origin=(0, 0),
        )

        fig, ax = plt.subplots()
        ax.imshow(thumb, origin="upper")
        gpd.GeoSeries([poly_gt_s]).plot(
            ax=ax, facecolor=(0, 1, 0, 0.15), edgecolor="green", linewidth=1
        )
        gpd.GeoSeries([poly_pred_s]).plot(
            ax=ax, facecolor=(1, 0, 0, 0.20), edgecolor="red", linewidth=1
        )
        handles = [
            mpatches.Patch(facecolor=(0, 1, 0, 0.25), edgecolor="green", label="GT"),
            mpatches.Patch(facecolor=(1, 0, 0, 0.25), edgecolor="red", label="Prediction"),
        ]
        ax.legend(
            handles=handles,
            loc="upper right",
            fontsize=8,
            markerscale=0.8,
            handlelength=1.0,
            handleheight=0.8,
            handletextpad=0.4,
            labelspacing=0.25,
            borderpad=0.25,
            columnspacing=0.6,
            frameon=True,
            framealpha=0.6,
        )
        ax.set_axis_off()

        if out_path != None:
            if os.path.isdir(out_path) == False:
                os.mkdir(out_path)
            path = out_path + "/segmentation_overlay.png"
            fig.savefig(path, dpi=200, bbox_inches="tight", pad_inches=0)
            plt.close(fig)
        else:
            plt.show()
