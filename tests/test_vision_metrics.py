import numpy as np
import pytest

from ml.vision.metrics import confusion_matrix, iou_per_class, mean_iou, pixel_accuracy


def test_perfect_prediction_scores_one():
    target = np.array([[0, 1], [2, 2]])
    cm = confusion_matrix(target, target, 3)
    assert np.allclose(iou_per_class(cm), 1.0)
    assert mean_iou(cm) == 1.0 and pixel_accuracy(cm) == 1.0


def test_known_small_example():
    target = np.array([0, 0, 1, 1])
    pred = np.array([0, 1, 1, 1])
    cm = confusion_matrix(pred, target, 2)
    assert cm.tolist() == [[1, 1], [0, 2]]
    assert iou_per_class(cm).tolist() == pytest.approx([0.5, 2 / 3])
    assert mean_iou(cm) == pytest.approx((0.5 + 2 / 3) / 2)
    assert pixel_accuracy(cm) == pytest.approx(0.75)


def test_class_that_never_appears_is_skipped_not_counted_as_zero():
    cm = confusion_matrix(np.zeros(4), np.zeros(4), 3)
    assert np.isnan(iou_per_class(cm)[1:]).all()
    assert mean_iou(cm) == 1.0


def test_ignore_index_is_excluded():
    target = np.array([0, 255, 1])
    pred = np.array([0, 0, 1])
    cm = confusion_matrix(pred, target, 2, ignore_index=255)
    assert cm.sum() == 2 and mean_iou(cm) == 1.0