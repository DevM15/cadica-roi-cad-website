"""Annotation geometry utilities for image and polygon/bbox transformations."""

from __future__ import annotations

import copy
from typing import Any, Iterable

import cv2
import numpy as np

from src.data.dataset_loader import Annotation


def bbox_corners(bbox: Iterable[float]) -> np.ndarray:
    x, y, width, height = (float(value) for value in bbox)
    return np.array(
        [[x, y], [x + width, y], [x + width, y + height], [x, y + height]],
        dtype=np.float32,
    )


def points_to_bbox(points: np.ndarray) -> list[float]:
    array = np.asarray(points, dtype=np.float32).reshape(-1, 2)
    if array.size == 0:
        return [0.0, 0.0, 0.0, 0.0]
    x_min, y_min = array.min(axis=0)
    x_max, y_max = array.max(axis=0)
    return [float(x_min), float(y_min), float(x_max - x_min), float(y_max - y_min)]


def clip_bbox(bbox: list[float], image_size: tuple[int, int]) -> list[float] | None:
    width, height = int(image_size[0]), int(image_size[1])
    x, y, w, h = (float(value) for value in bbox)
    x1, y1 = max(0.0, x), max(0.0, y)
    x2, y2 = min(float(width), x + w), min(float(height), y + h)
    if x2 <= x1 or y2 <= y1:
        return None
    return [x1, y1, x2 - x1, y2 - y1]


def transform_points(points: np.ndarray | Iterable[float], matrix: np.ndarray) -> np.ndarray:
    array = np.asarray(points, dtype=np.float32).reshape(-1, 2)
    transformed = cv2.transform(array.reshape(1, -1, 2), matrix.astype(np.float32))
    return transformed.reshape(-1, 2)


def polygon_area(points: np.ndarray | Iterable[float]) -> float:
    array = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if len(array) < 3:
        return 0.0
    x, y = array[:, 0], array[:, 1]
    return float(abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))) / 2.0)


def transform_annotation(
    annotation: Annotation,
    matrix: np.ndarray,
    image_size: tuple[int, int],
) -> Annotation | None:
    """Apply an affine matrix to a bbox/polygon annotation.

    Bounding boxes are transformed by their four corners, then clipped to the image.
    Polygons are transformed point-by-point; coordinates may extend outside the frame.
    Area is recomputed when polygon geometry exists.
    """
    new_bbox: list[float] | None = None
    if annotation.bbox is not None:
        corners = transform_points(bbox_corners(annotation.bbox), matrix)
        clipped = clip_bbox(points_to_bbox(corners), image_size)
        if clipped is None:
            return None
        new_bbox = clipped

    new_segmentation: list[list[float]] | None = None
    polygon_area_total = 0.0
    if annotation.segmentation:
        transformed_polygons: list[list[float]] = []
        for polygon in annotation.segmentation:
            points = transform_points(polygon, matrix)
            if len(points) >= 3:
                transformed_polygons.append(points.reshape(-1).astype(float).tolist())
                polygon_area_total += polygon_area(points)
        new_segmentation = transformed_polygons or None

    area = polygon_area_total if new_segmentation is not None else None
    if area is None and new_bbox is not None:
        area = float(new_bbox[2] * new_bbox[3])
    if new_bbox is None and new_segmentation is None:
        return None

    return Annotation(
        kind=annotation.kind,
        category=annotation.category,
        bbox=new_bbox,
        segmentation=new_segmentation,
        area=area,
        attributes=copy.deepcopy(annotation.attributes),
    )


def transform_annotations(
    annotations: Iterable[Annotation],
    matrix: np.ndarray,
    image_size: tuple[int, int],
) -> list[Annotation]:
    transformed: list[Annotation] = []
    for annotation in annotations:
        result = transform_annotation(annotation, matrix, image_size)
        if result is not None:
            transformed.append(result)
    return transformed


def scale_annotations(
    annotations: Iterable[Annotation],
    scale_x: float,
    scale_y: float,
    new_size: tuple[int, int] | None = None,
) -> list[Annotation]:
    """Scale annotations consistently with an image resize."""
    if scale_x <= 0 or scale_y <= 0:
        raise ValueError("Scale factors must be positive")
    matrix = np.array([[scale_x, 0.0, 0.0], [0.0, scale_y, 0.0]], dtype=np.float32)
    transformed = [
        transform_annotation(annotation, matrix, new_size)
        if new_size
        else _scale_annotation_only(annotation, scale_x, scale_y)
        for annotation in annotations
    ]
    return [annotation for annotation in transformed if annotation is not None]


def _scale_annotation_only(annotation: Annotation, scale_x: float, scale_y: float) -> Annotation:
    bbox = annotation.bbox
    new_bbox = None
    if bbox is not None:
        new_bbox = [
            float(bbox[0]) * scale_x,
            float(bbox[1]) * scale_y,
            float(bbox[2]) * scale_x,
            float(bbox[3]) * scale_y,
        ]
    new_segmentation = None
    area = 0.0
    if annotation.segmentation:
        new_segmentation = []
        for polygon in annotation.segmentation:
            points = np.asarray(polygon, dtype=np.float64).reshape(-1, 2)
            points[:, 0] *= scale_x
            points[:, 1] *= scale_y
            new_segmentation.append(points.reshape(-1).astype(float).tolist())
            area += polygon_area(points)
    if new_segmentation is None and new_bbox is not None:
        area = new_bbox[2] * new_bbox[3]
    return Annotation(
        kind=annotation.kind,
        category=annotation.category,
        bbox=new_bbox,
        segmentation=new_segmentation,
        area=area if new_segmentation is not None or new_bbox is not None else None,
        attributes=copy.deepcopy(annotation.attributes),
    )


def scale_coco_annotation(annotation: dict[str, Any], scale_x: float, scale_y: float) -> dict[str, Any]:
    """Copy and scale one COCO annotation dict (used only when image dimensions change)."""
    result = copy.deepcopy(annotation)
    bbox = result.get("bbox")
    if isinstance(bbox, (list, tuple)) and len(bbox) == 4:
        result["bbox"] = [
            float(bbox[0]) * scale_x,
            float(bbox[1]) * scale_y,
            float(bbox[2]) * scale_x,
            float(bbox[3]) * scale_y,
        ]
    segmentation = result.get("segmentation")
    if isinstance(segmentation, list):
        scaled_polygons = []
        for polygon in segmentation:
            array = np.asarray(polygon, dtype=np.float64).reshape(-1, 2).copy()
            if array.size:
                array[:, 0] *= scale_x
                array[:, 1] *= scale_y
            scaled_polygons.append(array.reshape(-1).astype(float).tolist())
        result["segmentation"] = scaled_polygons
    if result.get("area") is not None:
        result["area"] = float(result["area"]) * scale_x * scale_y
    return result
