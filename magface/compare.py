"""Loads a trained checkpoint and compares two face images.

    python -m magface.compare --checkpoint checkpoints/best.pt \
        --img1 a.jpg --img2 b.jpg --align --threshold 0.28

Also usable as a library:

    from magface.compare import FaceComparator
    comparator = FaceComparator("checkpoints/best.pt", align=True)
    result = comparator.compare("a.jpg", "b.jpg")
    # {"cosine_similarity": 0.41, "quality1": 0.62, "quality2": 0.58, "match": True,
    #  "face1": <PIL.Image 112x112>, "face2": <PIL.Image 112x112>}
"""

import argparse

import torch
import torch.nn.functional as F
from PIL import Image

from magface.backbone import build_backbone
from magface.dataset import build_transforms
from magface.utils import get_device, load_checkpoint


class FaceComparator:
    def __init__(self, checkpoint_path, device=None, align=False, threshold=0.28):
        self.device = device or get_device()
        self.threshold = threshold
        ckpt = load_checkpoint(checkpoint_path, map_location=self.device)
        config = ckpt["config"]

        self.l_a = config["l_a"]
        self.u_a = config["u_a"]

        self.backbone = build_backbone(config["backbone"], embedding_size=config["embedding_size"])
        self.backbone.load_state_dict(ckpt["backbone_state"])
        self.backbone.to(self.device).eval()

        self.transform = build_transforms(train=False)
        self.aligner = None
        if align:
            from magface.align import FaceAligner

            self.aligner = FaceAligner(device=self.device)

    def _load_image(self, path_or_image):
        image = Image.open(path_or_image) if isinstance(path_or_image, str) else path_or_image
        image = image.convert("RGB")
        if self.aligner is not None:
            aligned = self.aligner.align(image)
            if aligned is None:
                raise ValueError(f"no face detected in {path_or_image}")
            image = aligned
        return image

    @torch.no_grad()
    def embed(self, path_or_image):
        """Returns (unit_direction: Tensor[D], magnitude: float, quality: float in [0,1], face_image: PIL.Image).

        face_image is the 112x112 crop actually fed to the backbone (post-alignment
        if enabled) -- handy for showing the caller what face was detected.
        """
        image = self._load_image(path_or_image)
        tensor = self.transform(image).unsqueeze(0).to(self.device)
        raw = self.backbone(tensor).squeeze(0)
        magnitude = raw.norm().item()
        quality = (max(self.l_a, min(self.u_a, magnitude)) - self.l_a) / (self.u_a - self.l_a)
        direction = F.normalize(raw, dim=0)
        return direction, magnitude, quality, image

    def compare(self, path_or_image1, path_or_image2):
        dir1, mag1, q1, face1 = self.embed(path_or_image1)
        dir2, mag2, q2, face2 = self.embed(path_or_image2)
        cosine = torch.dot(dir1, dir2).item()
        return {
            "cosine_similarity": cosine,
            "magnitude1": mag1,
            "magnitude2": mag2,
            "quality1": q1,
            "quality2": q2,
            "match": cosine >= self.threshold,
            "face1": face1,
            "face2": face2,
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--img1", required=True)
    parser.add_argument("--img2", required=True)
    parser.add_argument("--align", action="store_true", help="run MTCNN detection + alignment before comparing")
    parser.add_argument("--threshold", type=float, default=0.28)
    args = parser.parse_args()

    comparator = FaceComparator(args.checkpoint, align=args.align, threshold=args.threshold)
    result = comparator.compare(args.img1, args.img2)

    print(f"cosine similarity : {result['cosine_similarity']:.4f}  (threshold {args.threshold})")
    print(f"quality  img1/img2: {result['quality1']:.2f} / {result['quality2']:.2f}  "
          f"(raw magnitude {result['magnitude1']:.1f} / {result['magnitude2']:.1f})")
    print(f"decision          : {'SAME PERSON' if result['match'] else 'DIFFERENT PEOPLE'}")


if __name__ == "__main__":
    main()
