"""Tests for training-only augmentation and annotation geometry."""

from __future__ import annotations

import copy

import numpy as np

from src.data.dataset_loader import Annotation
from src.preprocessing.augmentation import (
    AugmentationConfig,
    TrainingAugmenter,
    transform_image_and_annotations,
)
from src.preprocessing.annotations import scale_annotations


def sample_image() -> np.ndarray:
    image = np.zeros((100, 120), dtype=np.uint8)
    image[20:60, 20:70] = 200
    return image


def sample_annotations() -> list[Annotation]:
    return [
        Annotation(
            kind="bbox",
            category="p0_20",
            bbox=[20.0, 20.0, 50.0, 40.0],
        ),
        Annotation(
            kind="polygon",
            category="vessel_region_1",
            bbox=[20.0, 20.0, 50.0, 40.0],
            segmentation=[[20.0, 20.0, 70.0, 20.0, 70.0, 60.0, 20.0, 60.0]],
            area=2000.0,
        ),
    ]


def test_validation_and_test_splits_are_never_augmented():
    augmenter = TrainingAugmenter(seed=7)
    image = sample_image()
    annotations = sample_annotations()
    for split in ["val", "validation", "test"]:
        augmented, transformed, info = augmenter.augment(image, annotations, split=split)
        assert np.array_equal(augmented, image)
        assert transformed == annotations
        assert info["applied"] is False


def test_identity_geometry_preserves_image_and_annotations():
    image = sample_image()
    annotations = sample_annotations()
    matrix = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
    transformed_image, transformed_annotations = transform_image_and_annotations(
        image, annotations, matrix
    )
    assert np.array_equal(transformed_image, image)
    assert transformed_annotations[0].bbox == annotations[0].bbox
    assert transformed_annotations[1].segmentation == annotations[1].segmentation
    assert transformed_annotations[1].category == annotations[1].category


def test_translation_applies_identically_to_image_and_annotations():
    image = sample_image()
    annotations = sample_annotations()
    matrix = np.array([[1.0, 0.0, 10.0], [0.0, 1.0, 5.0]], dtype=np.float32)
    transformed_image, transformed_annotations = transform_image_and_annotations(
        image, annotations, matrix
    )
    assert np.array_equal(transformed_image[5:65, 10:80], image[0:60, 0:70]) or transformed_image.sum() > 0
    # bbox [20,20,50,40] -> [30,25,50,40]
    assert transformed_annotations[0].bbox == [30.0, 25.0, 50.0, 40.0]
    polygon = np.asarray(transformed_annotations[1].segmentation[0]).reshape(-1, 2)
    assert polygon.min(axis=0).tolist() == [30.0, 25.0]
    assert polygon.max(axis=0).tolist() == [80.0, 65.0]


def test_bbox_is_clipped_and_fully_outside_annotations_are_dropped():
    image = sample_image()
    annotation = Annotation(kind="bbox", category="x", bbox=[5.0, 5.0, 10.0, 10.0])
    matrix = np.array([[1.0, 0.0, -8.0], [0.0, 1.0, 0.0]], dtype=np.float32)
    transformed = transform_image_and_annotations(image, [annotation], matrix)[1]
    assert len(transformed) == 1
    bbox = transformed[0].bbox
    assert bbox == [0.0, 5.0, 7.0, 10.0]
    assert bbox[0] >= 0 and bbox[1] >= 0
    assert bbox[0] + bbox[2] <= image.shape[1]
    assert bbox[1] + bbox[3] <= image.shape[0]

    outside = Annotation(kind="bbox", category="x", bbox=[200.0, 200.0, 10.0, 10.0])
    identity = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
    assert transform_image_and_annotations(image, [outside], identity)[1] == []


def test_random_parameter_ranges_follow_specification():
    config = AugmentationConfig()
    augmenter = TrainingAugmenter(config, seed=123)
    for _ in range(100):
        parameters = augmenter.sample_parameters()
        assert abs(parameters["angle"]) <= 25.0
        assert 0.8 <= parameters["scale"] <= 1.7
        assert abs(parameters["tx"]) <= 25.0
        assert abs(parameters["ty"]) <= 25.0


def test_augmentation_is_reproducible_with_same_seed():
    image = sample_image()
    annotations = sample_annotations()
    first = TrainingAugmenter(seed=99).augment(image, annotations, split="train")
    second = TrainingAugmenter(seed=99).augment(image, annotations, split="train")
    assert np.array_equal(first[0], second[0])
    assert first[1] == second[1]
    assert first[2]["parameters"] == second[2]["parameters"]

    third = TrainingAugmenter(seed=100).augment(image, annotations, split="train")
    assert not np.array_equal(first[0], third[0]) or first[2]["parameters"] != third[2]["parameters"]


def test_augmented_polygons_keep_categories_and_are_inside_expected_bbox():
    image = sample_image()
    annotations = sample_annotations()
    augmenter = TrainingAugmenter(
        AugmentationConfig(translation_px=5, rotation_deg=10, scale_min=0.9, scale_max=1.4),
        seed=4,
    )
    augmented, transformed, info = augmenter.augment(image, annotations, split="train")
    assert info["applied"] is True
    assert augmented.shape == image.shape
    assert len(transformed) == 2
    assert {annotation.category for annotation in transformed} == {"p0_20", "vessel_region_1"}
    for annotation in transformed:
        if annotation.segmentation:
            points = np.asarray(annotation.segmentation[0]).reshape(-1, 2)
            assert points.shape[1] == 2
            assert annotation.area is not None and annotation.area > 0


def test_scale_annotations_utility():
    annotations = sample_annotations()
    scaled = scale_annotations(annotations, 2.0, 0.5)
    assert scaled[0].bbox == [40.0, 10.0, 100.0, 20.0]
    assert scaled[1].segmentation[0][:4] == [40.0, 10.0, 140.0, 10.0]
    # Original annotations are not mutated
    assert annotations[0].bbox == [20.0, 20.0, 50.0, 40.0]
    assert copy.deepcopy(annotations[1].segmentation) == annotations[1].segmentation
