import cv2
import numpy as np
import pytest

import evaluation
import image_preprocessing as ip
import ocr_extraction


def page(angle=0):
    image = np.full((600, 900, 3), 255, np.uint8)
    for y in (150, 300, 450):
        cv2.putText(image, "PARACETAMOL 500", (80, y), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 0), 4)
    return ip.rotate(image, angle, (255, 255, 255))


def test_empty_and_blank():
    with pytest.raises(ValueError):
        ip.load_image(b"")
    with pytest.raises(ValueError):
        ip.preprocess(np.full((100, 100, 3), 255, np.uint8))


def test_rotation_is_detected():
    binary = cv2.cvtColor(page(5), cv2.COLOR_BGR2GRAY)
    assert abs(ip.skew_angle(binary) + 5) <= 1


def test_blur():
    gray = cv2.cvtColor(page(), cv2.COLOR_BGR2GRAY)
    assert ip.is_blurry(cv2.GaussianBlur(gray, (31, 31), 0))


def test_error_rates():
    assert evaluation.cer("abcd", "abed") == 0.25
    assert evaluation.wer("take one tablet", "take on tablet") == pytest.approx(1 / 3)


@pytest.mark.skipif(not ocr_extraction.tesseract_available(), reason="Tesseract not installed")
def test_clear_printed_text():
    lines, _, _ = ocr_extraction.extract(cv2.imencode(".png", page())[1].tobytes())
    assert "PARACETAMOL" in " ".join(line["text"] for line in lines).upper()
