import geopandas
import matplotlib.pyplot as plt
import numpy as np
from openslide import open_slide
from PIL import Image
from shapely.geometry import Polygon

from vetr_ai.contours import get_contours_from_multipolygon
from vetr_ai.contours.conversion import get_contours_from_df


def get_contours_from_df(df: geopandas.GeoDataFrame) -> list[np.ndarray]:
    contours = []
    for geometry in df:
        if geometry.geom_type == "Polygon" and geometry.is_empty == False:
            external_contours = []
            hole_contours = []
            for perimeter in geometry.exterior.coords.xy:
                external_contours.append(np.asarray(perimeter).T)
            for perimeter in [hole.coords.xy for hole in geometry.interiors]:
                hole_contours.append(np.asarray(perimeter).T)
            contours.append(external_contours + hole_contours)

        elif geometry.geom_type == "MultiPolygon":
            contours.append(get_contours_from_multipolygon(geometry))
        elif geometry.geom_type == "GeometryCollection":
            contours.append(get_contours_from_multipolygon(geometry))
    return contours


def get_seg_label_json(path: str, origin: tuple[int, int], size: tuple[int, int]):
    df = geopandas.read_file(path)
    points = {
        "A": [origin[0], origin[1]],
        "B": [size[0], origin[1]],
        "C": [origin[0], size[1]],
        "D": [size[0], size[1]],
    }
    bbox = Polygon([points["A"], points["B"], points["D"], points["C"]])
    df_cut = geopandas.GeoSeries.intersection(df, bbox)
    contours = get_contours_from_df(df_cut)
    yolo_label = []
    class_label = 0
    for polygon in contours:
        line = f"{class_label}"
        polygon = np.asarray(polygon)
        for part in polygon:  # Iterating over the 437 points
            for point in part:  # Access the x and y coordinates for each point
                line += f" {point[0]/size[0]} {point[1]/size[1]}"  # Normalize by image sizeì
        yolo_label.append(line)

    return "\n".join(yolo_label), contours


path = "/home/ricciardi.giuseppe@ihsr.dom/media/ric.fisicasanitaria/Palazzo/cyolo_prediction_new.geojson"
path_slide = (
    "/home/ricciardi.giuseppe@ihsr.dom/media/ric.fisicasanitaria/Palazzo/cyolo_prediction_new.tiff"
)
slide = open_slide(path_slide)
total_width, total_height = slide.level_dimensions[0]
window_width, window_height = 4000, 4000
count = 0

for i in range(40000, total_width, window_width):
    for j in range(40000, total_height, window_height):
        img = np.asarray(slide.read_region((i, j), 0, (window_width, window_height)))[
            :, :, :3
        ].swapaxes(0, 1)
        im = Image.fromarray(img, mode="RGB")
        im.save(f"hsr/images/{count}.png")
        yolo_label, contours = get_seg_label_json(
            path, origin=(i, j), size=(window_width, window_height)
        )
        with open(f"hsr/labels/{count}.txt", "w+") as f:
            f.writelines(yolo_label)
        fig, ax = plt.subplots(figsize=(20, 20))
        ax.imshow(img, alpha=0.1)
        for contour in contours:
            ax.plot(contour[:, 0], contour[:, 1])
            fig.savefig(f"hsr/seg/{count}.jpeg")
        count += 1
        print(count)
