"""Detects a face and warps it to the standard 112x112 ArcFace/MagFace
alignment template used everywhere else in this package.

CLI:
    python -m magface.align --input_dir RAW_DIR --output_dir ALIGNED_DIR

Library:
    from magface.align import FaceAligner
    aligner = FaceAligner()
    aligned = aligner.align(PIL.Image.open("photo.jpg"))  # None if no face found
"""

import argparse
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

# standard 112x112 ArcFace reference landmarks (left eye, right eye, nose,
# left mouth corner, right mouth corner), matching MTCNN's 5-point output order
REFERENCE_LANDMARKS = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    dtype=np.float32,
)

IMAGE_SIZE = 112
VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _umeyama_similarity(src, dst):
    """Least-squares similarity transform (rotation + uniform scale +
    translation) mapping src points onto dst points. Returns a 2x3 affine
    matrix usable directly with cv2.warpAffine."""
    src_mean = src.mean(axis=0)
    dst_mean = dst.mean(axis=0)
    src_c = src - src_mean
    dst_c = dst - dst_mean

    cov = dst_c.T @ src_c / src.shape[0]
    u, s, vt = np.linalg.svd(cov)
    d = np.sign(np.linalg.det(u @ vt))
    sign_fix = np.eye(2)
    sign_fix[1, 1] = d

    rotation = u @ sign_fix @ vt
    var_src = (src_c ** 2).sum() / src.shape[0]
    scale = (s * np.diag(sign_fix)).sum() / var_src

    translation = dst_mean - scale * rotation @ src_mean
    matrix = np.zeros((2, 3), dtype=np.float32)
    matrix[:2, :2] = scale * rotation
    matrix[:, 2] = translation
    return matrix


class FaceAligner:
    def __init__(self, device=None, min_face_size=40):
        # imported lazily so `import magface.dataset` etc. doesn't require
        # facenet-pytorch unless alignment is actually used
        from facenet_pytorch import MTCNN
        import torch

        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        if str(device) == "mps":
            # facenet-pytorch's MTCNN uses adaptive_avg_pool2d on arbitrary input
            # sizes, which MPS doesn't support (pytorch/pytorch#96056) -- run
            # detection on CPU regardless of what device the backbone uses.
            device = "cpu"
        self.mtcnn = MTCNN(keep_all=False, min_face_size=min_face_size, device=device)

    def align(self, image: Image.Image):
        """Returns a 112x112 RGB PIL.Image, or None if no face was detected."""
        image = image.convert("RGB")
        boxes, probs, landmarks = self.mtcnn.detect(image, landmarks=True)
        if boxes is None or landmarks is None:
            return None
        lm = landmarks[0].astype(np.float32)
        matrix = _umeyama_similarity(lm, REFERENCE_LANDMARKS)
        img_bgr = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
        warped = cv2.warpAffine(img_bgr, matrix, (IMAGE_SIZE, IMAGE_SIZE), borderValue=0.0)
        warped_rgb = cv2.cvtColor(warped, cv2.COLOR_BGR2RGB)
        return Image.fromarray(warped_rgb)


def align_dataset(input_dir, output_dir, min_face_size=40):
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    aligner = FaceAligner(min_face_size=min_face_size)

    n_ok, n_failed = 0, 0
    identity_dirs = [d for d in sorted(input_dir.iterdir()) if d.is_dir()]
    for identity_dir in identity_dirs:
        out_identity_dir = output_dir / identity_dir.name
        out_identity_dir.mkdir(parents=True, exist_ok=True)
        for img_path in sorted(identity_dir.iterdir()):
            if img_path.suffix.lower() not in VALID_EXTENSIONS:
                continue
            try:
                image = Image.open(img_path)
                aligned = aligner.align(image)
            except Exception as exc:  # corrupt file, decode error, etc.
                print(f"  [skip] {img_path}: {exc}")
                n_failed += 1
                continue
            if aligned is None:
                print(f"  [no face] {img_path}")
                n_failed += 1
                continue
            aligned.save(out_identity_dir / img_path.name)
            n_ok += 1
        print(f"{identity_dir.name}: done")
    print(f"\nAligned {n_ok} images, {n_failed} skipped/failed.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input_dir", required=True, help="root with one sub-folder per identity")
    parser.add_argument("--output_dir", required=True, help="where aligned 112x112 crops are written")
    parser.add_argument("--min_face_size", type=int, default=40)
    args = parser.parse_args()
    align_dataset(args.input_dir, args.output_dir, min_face_size=args.min_face_size)


if __name__ == "__main__":
    main()
