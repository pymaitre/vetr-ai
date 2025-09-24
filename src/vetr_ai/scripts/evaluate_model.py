from pathlib import Path
import os, json, gzip
import numpy as np
import imageio.v3 as iio
import rasterio
from rasterio.features import rasterize, shapes
from shapely.geometry import shape
from shapely.ops import unary_union
from shapely.validation import make_valid
from affine import Affine
import openslide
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

def read_binary_mask_from_tiff(tiff_path: str, band=1, threshold=0):
    with rasterio.open(tiff_path) as src:
        arr = src.read(band)
        transform = src.transform
        crs = src.crs
    mask = (arr > threshold)
    return mask, transform, crs

def mask_to_polygons(mask: np.ndarray, transform=None, min_area=0.0):
    if transform is None:
        transform = Affine.translation(0, 0) * Affine.scale(1, 1)
    results = shapes(mask.astype(np.uint8), mask=mask, transform=transform)
    polys = []
    for geom, val in results:
        if val != 1: continue
        g = make_valid(shape(geom))
        if g.area >= min_area: polys.append(g)
    if not polys: return None
    return unary_union(polys)

def _rasterize_geom(geom, out_shape, transform):
    if geom is None:
        return np.zeros(out_shape, dtype=np.uint8)
    return rasterize(
        [(geom, 1)],
        out_shape=out_shape,
        transform=transform,
        fill=0,
        dtype=np.uint8,
        all_touched=False
    )

def _ensure_dir(d: str):
    Path(d).mkdir(parents=True, exist_ok=True)

def export_debug_images(
    tiff_path: str,
    pred_geojson_path: str,
    original: str,
    out_dir: str = "debug_exports",
    band: int = 1,
    threshold: float = 0,
    min_area: float = 0.0,
    downsample_pred_to_level0: float = 1.0,
    save_geotiff: bool = False
):
    _ensure_dir(out_dir)

    gt_mask, transform_gt, crs_gt = read_binary_mask_from_tiff(tiff_path, band=band, threshold=threshold)
    if transform_gt is None:
        transform_gt = Affine.identity()

    poly_gt = mask_to_polygons(gt_mask, transform=transform_gt, min_area=min_area)
    poly_pred = load_geojson_geometry(pred_geojson_path)

    # Optional scaling if prediction is from a lower-res pyramid level
    if downsample_pred_to_level0 != 1.0:
        from shapely import affinity
        s = downsample_pred_to_level0
        poly_pred = affinity.scale(poly_pred, xfact=s, yfact=s, origin=(0, 0))

    # 2) Rasterize prediction on GT grid
    pred_mask = _rasterize_geom(poly_pred, gt_mask.shape, transform_gt).astype(bool)
    gt_mask_b = gt_mask.astype(bool)

    TP = gt_mask_b & pred_mask
    FP = (~gt_mask_b) & pred_mask
    FN = gt_mask_b & (~pred_mask)

    inter = int(TP.sum())
    union = int((gt_mask_b | pred_mask).sum())
    iou = (inter / union) if union else 0.0

    H, W = gt_mask.shape
    gt_gray = (gt_mask_b.astype(np.uint8) * 255)
    pred_gray = (pred_mask.astype(np.uint8) * 255)
    iio.imwrite(os.path.join(out_dir, "gt_mask.png"), gt_gray)
    iio.imwrite(os.path.join(out_dir, "pred_mask.png"), pred_gray)

    # Confusion overlay (GT as gray background + colored TP/FP/FN)
    bg_rgb = np.stack([gt_gray, gt_gray, gt_gray], axis=-1).astype(np.uint8)

    overlay_rgba = np.zeros((H, W, 4), dtype=np.uint8)
    overlay_rgba[TP] = [0, 255, 0, 100]
    overlay_rgba[FP] = [0, 255, 0, 180]
    overlay_rgba[FN] = [0, 0, 255, 180]
    iio.imwrite(os.path.join(out_dir, "confusion_map.png"), overlay_rgba)  # transparent PNG

    original_image = np.asarray(openslide.open_slide(original).read_region((0,0),0,(W,H)).convert("RGB"))
    alpha = overlay_rgba[..., 3:4].astype(np.float32) / 510.0
    comp_rgb = (overlay_rgba[..., :3].astype(np.float32) * alpha + original_image.astype(np.float32) * (1.0 - alpha)).astype(np.uint8)

    iio.imwrite(os.path.join(out_dir, "confusion_overlay.png"), comp_rgb)
    
    # 5) Save metrics
    def _bounds(geom):
        if geom is None: return None
        minx, miny, maxx, maxy = geom.bounds
        return dict(minx=minx, miny=miny, maxx=maxx, maxy=maxy, width=maxx-minx, height=maxy-miny)

    metrics = {
        "iou": round(iou, 6),
        "gt_area_px": int(gt_mask_b.sum()),
        "pred_area_px": int(pred_mask.sum()),
        "intersection_px": inter,
        "union_px": union,
        "gt_bounds": _bounds(poly_gt),
        "pred_bounds": _bounds(poly_pred),
        "shape": {"height": H, "width": W},
    }
    Path(os.path.join(out_dir, "metrics.json")).write_text(json.dumps(metrics, indent=2))

    # 6) (Optional) GeoTIFFs with georeferencing
    if save_geotiff:
        profile = {
            "driver": "GTiff",
            "height": H,
            "width": W,
            "count": 1,
            "dtype": "uint8",
            "transform": transform_gt,
            "crs": crs_gt,
            "compress": "deflate",
            "predictor": 2,
        }
        with rasterio.open(os.path.join(out_dir, "gt_mask.tif"), "w", **profile) as dst:
            dst.write(gt_mask_b.astype(np.uint8), 1)
        with rasterio.open(os.path.join(out_dir, "pred_mask.tif"), "w", **profile) as dst:
            dst.write(pred_mask.astype(np.uint8), 1)
        with rasterio.open(os.path.join(out_dir, "confusion_map.tif"), "w", **profile) as dst:
            # encode 0 bg, 1 TP, 2 FP, 3 FN
            conf = np.zeros_like(gt_mask_b, dtype=np.uint8)
            conf[TP] = 1
            conf[FP] = 2
            conf[FN] = 3
            dst.write(conf, 1)

    return metrics

# ---------------------
# Example:

# print(m)


path_mask_gt = "/home/ricciardi.giuseppe@ihsr.dom/Desktop/vetr-ai_results/labels/83388ee25283c6bdc0cd5ed50b5fb50d_mask.tiff"
path_mask_pred = "/home/ricciardi.giuseppe@ihsr.dom/Desktop/vetr-ai_results/predictions/83388ee25283c6bdc0cd5ed50b5fb50d.geojson"
path_original = "/media/data_disk/tiling_panda/train_images/83388ee25283c6bdc0cd5ed50b5fb50d.tiff"
m = export_debug_images(
     path_mask_gt,
     path_mask_pred,
     path_original,
     out_dir="/home/ricciardi.giuseppe@ihsr.dom/Desktop/code/vetr-ai/tests/debug_exports",
     band=1,
     threshold=0,
     downsample_pred_to_level0=1.0,
     save_geotiff=False
 )
print(m)