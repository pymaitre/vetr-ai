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
def _ensure_dir(d: str):
    Path(d).mkdir(parents=True, exist_ok=True)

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
    def __init__(self, mask_gt: str, mask_pred: str, CSV_path: Path = None):
        slide_gt = openslide.open_slide(mask_gt)
        self.W, self.H = slide_gt.dimensions
        self.poly_gt = unary_union(get_multipolygon_from_mask_slide(slide_gt))
        self.poly_pred = load_geojson_geometry(mask_pred)
        self.DICE = None
        self.IOU = 0.0
        self._csv_path = CSV_path

    def __repr__(self):
        return f"DICE: {self.DICE:.6f}\nIOU: {self.IOU:.6f}"

    def calculate_IoU(self) -> float:
        intersection = self.poly_gt.intersection(self.poly_pred).area
        union = self.poly_gt.union(self.poly_pred).area
        if union == 0:
            self.IOU = 0.0
        else:
            self.IOU = intersection / union
        return self.IOU

    def calculate_DICE(self) -> float:
        iou = self.calculate_IoU()
        self.DICE = (2 * iou) / (1 + iou) if (1 + iou) != 0 else 0.0
        return self.DICE

    def save_metrics(self, folder_path: str):
        os.makedirs(folder_path, exist_ok=True)
        df = pd.DataFrame([{"DICE": self.DICE, "IOU": self.IOU}])
        file_path = os.path.join(folder_path, "evaluator_results.csv")
        df.to_csv(file_path, index=False)
        return file_path

    def _plot_geom(self, ax, geom, **kwargs):
        """Plot Polygon/MultiPolygon outlines on an axis."""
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
        slide = openslide.OpenSlide(wsi_path)
        W, H = slide.dimensions

        thumb_w = min(max_w, W)
        thumb_h = int(H * (thumb_w / W))
        thumb = slide.get_thumbnail((thumb_w, thumb_h)).convert("RGB")
        down = W / thumb.size[0]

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


            

        