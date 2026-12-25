"""Tesseract OCR with a confidence value for every line."""
import os
import shutil

import pytesseract

import image_preprocessing as ip

if os.getenv("TESSERACT_CMD"):
    pytesseract.pytesseract.tesseract_cmd = os.environ["TESSERACT_CMD"]


def tesseract_available():
    return shutil.which(pytesseract.pytesseract.tesseract_cmd) is not None


def group_lines(data):
    lines = {}
    for i, word in enumerate(data["text"]):
        conf = float(data["conf"][i])
        if word.strip() and conf >= 0:
            key = (data["block_num"][i], data["par_num"][i], data["line_num"][i])
            lines.setdefault(key, []).append((word.strip(), conf))
    return [{"text": " ".join(w for w, _ in words),
             "confidence": sum(c for _, c in words) / len(words)} for words in lines.values()]


def extract(image_bytes):
    image = ip.load_image(image_bytes)
    stages = ip.preprocess(image)
    if not tesseract_available():
        raise RuntimeError("Tesseract not found. On Mac: brew install tesseract")
    data = pytesseract.image_to_data(stages["deskewed"], config="--psm 6",
                                     output_type=pytesseract.Output.DICT)
    return group_lines(data), stages, ip.is_blurry(stages["grayscale"])
