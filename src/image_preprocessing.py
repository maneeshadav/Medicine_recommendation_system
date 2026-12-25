"""OpenCV steps that make text easier to read."""
import cv2
import numpy as np


def load_image(data):
    """data: the raw bytes of an image file."""
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR) if data else None
    if image is None:
        raise ValueError("Empty or unsupported image file.")
    return image


def skew_angle(binary):
    """Try small rotations; straight text lines give the most uneven row sums."""
    ink = 255 - binary
    scale = 600 / max(ink.shape)
    if scale < 1:
        ink = cv2.resize(ink, None, fx=scale, fy=scale)
    angles = np.arange(-10, 10.5, 0.5)
    scores = [np.var(rotate(ink, a, 0).sum(axis=1, dtype=np.float64)) for a in angles]
    return float(angles[int(np.argmax(scores))])


def rotate(image, angle, border=255):
    h, w = image.shape[:2]
    matrix = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    return cv2.warpAffine(image, matrix, (w, h), flags=cv2.INTER_LINEAR, borderValue=border)


def preprocess(image):
    """Return every stage so the app can show each one."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)   # OpenCV stores colour as BGR
    if gray.std() < 5:
        raise ValueError("The image looks blank.")
    scale = 1800 / max(gray.shape)
    resized = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    enhanced = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(resized)
    gaussian = cv2.GaussianBlur(enhanced, (3, 3), 0)
    median = cv2.medianBlur(gaussian, 3)
    _, binary = cv2.threshold(median, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    deskewed = rotate(binary, skew_angle(binary))
    return {"grayscale": gray, "resized": resized, "enhanced": enhanced,
            "gaussian": gaussian, "median": median, "otsu": binary, "deskewed": deskewed}


def is_blurry(gray, limit=100):
    """Low Laplacian variance means few sharp edges. The limit is a starting guess."""
    return cv2.Laplacian(gray, cv2.CV_64F).var() < limit
