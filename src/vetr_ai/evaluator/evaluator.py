from pathlib import Path
import os, gzip, json
from vetr_ai.contours import get_multipolygon_from_mask_slide
from shapely.geometry import shape, Polygon, MultiPolygon
from shapely.ops import unary_union
from shapely.validation import make_valid
import pandas as pd
import openslide
import matplotlib.pyplot as plt
import geopandas as gpd
from shapely.affinity import scale
import matplotlib.patches as mpatches

def _read_text_any(p: Path) -> str:
    for enc in ("utf-8", "utf-8-sig", "latin-1"):
        try: return p.read_text(encoding=enc)
        except UnicodeDecodeError: pass
    try:
        with gzip.open(p, "rt", encoding="utf-8") as f:
            return f.read()
    except Exception:
        pass
    raise UnicodeDecodeError("utf-8", b"", 0, 1, f"Cannot decode {p}")

def load_geojson_geometry(geojson_path: str):
    p = Path(geojson_path)
    if p.suffix.lower() not in {".geojson", ".json", ".jsonl", ".gz"}:
        raise ValueError(f"Expected GeoJSON, got {p.suffix}: {p}")
    data = json.loads(_read_text_any(p))
    geoms = []
    t = data.get("type")
    if t == "FeatureCollection":
        for feat in data.get("features", []):
            geoms.append(make_valid(shape(feat["geometry"])))
    elif t == "Feature":
        geoms.append(make_valid(shape(data["geometry"])))
    elif t in {"Polygon", "MultiPolygon"}:
        geoms.append(make_valid(shape(data)))
    else:
        raise ValueError(f"Unsupported GeoJSON type: {t}")
    return unary_union(geoms) if geoms else None

class Evaluator():
    """
    Evaluates the similarity between ground truth and predicted masks using
    Intersection over Union (IoU) and DICE coefficient.

    Args:
        poly_gt (shapely.geometry.BaseGeometry): Ground truth polygon/multipolygon geometry.
        poly_pred (shapely.geometry.BaseGeometry): Predicted polygon/multipolygon geometry.
        dice (float): DICE coefficient score.
        iou (float): Intersection over Union score.
        w (int): Width of the ground truth slide.
        h (int): Height of the ground truth slide.
        _csv_path (Path or None): Optional path to save evaluation metrics.
    """
    def __init__(self, mask_gt: str, mask_pred: str, CSV_path: Path = None):
        slide_gt = openslide.open_slide(mask_gt)
        self.poly_gt = unary_union(get_multipolygon_from_mask_slide(slide_gt))
        self.poly_pred = load_geojson_geometry(mask_pred)
        self.dice = None
        self.iou = 0.0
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
            float: IoU score between 0 and 1.
        """
        iou = self.calculate_IoU()
        self.dice = (2 * iou) / (1 + iou) if (1 + iou) != 0 else 0.0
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

        thumb_w = min(max_w, w)
        thumb_h = int(h * (thumb_w /w))
        thumb = slide.get_thumbnail((thumb_w, thumb_h)).convert("RGB")
        down = w / thumb.size[0]

        poly_gt_s   = scale(self.poly_gt, xfact=1/down, yfact=1/down, origin=(0, 0))
        poly_pred_s = scale(self.poly_pred, xfact=1/down, yfact=1/down, origin=(0, 0))

        fig, ax = plt.subplots()
        ax.imshow(thumb, origin="upper")
        gpd.GeoSeries([poly_gt_s]).plot(ax=ax, facecolor=(0,1,0,0.15), edgecolor="green", linewidth=1)
        gpd.GeoSeries([poly_pred_s]).plot(ax=ax, facecolor=(1,0,0,0.20), edgecolor="red", linewidth=1)
        handles = [
            mpatches.Patch(facecolor=(0,1,0,0.25), edgecolor="green", label="GT"),
            mpatches.Patch(facecolor=(1,0,0,0.25), edgecolor="red",   label="Prediction"),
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
            path = out_path+"/segmentation_overlay.png"
            fig.savefig(path, dpi=200, bbox_inches="tight", pad_inches=0)
            plt.close(fig)
        else:
            plt.show()


            

        