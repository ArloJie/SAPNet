"""Copy into TokenCut and run:
python extract_dino_tokens.py --input_dir COD10K/images --output_dir COD10K/tokens
"""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torchvision import transforms

from dino import vision_transformer as vits


URL = "https://dl.fbaipublicfiles.com/dino/dino_deitsmall8_pretrain/dino_deitsmall8_pretrain.pth"
PREPROCESS = transforms.Compose([
    transforms.Resize((320, 320)),
    transforms.ToTensor(),
    transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
])


def image_list(directory):
    if (directory / "images").is_dir():
        directory = directory / "images"
    paths = {}
    for path in sorted(directory.iterdir()):
        if not path.is_file() or path.suffix.lower() not in {
            ".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"
        }:
            continue
        # Match SAPNet datasets.py, including names with multiple dots.
        tag = path.name.split(".")[0]
        if not tag or tag in paths:
            raise ValueError(f"Empty or duplicate SAPNet image ID: {path.name}")
        paths[tag] = path
    if not paths:
        raise ValueError(f"No images found in {directory}")
    return paths


@torch.inference_mode()
def extract(paths, output_dir, device):
    model = vits.vit_small(patch_size=8, num_classes=0)
    model.load_state_dict(torch.hub.load_state_dict_from_url(URL, map_location="cpu"))
    model.eval().to(device)
    layers = []

    def collect_keys(module, inputs, qkv):
        # Q, K and V each contain all heads. Drop CLS before L2 normalization.
        keys = qkv.chunk(3, dim=-1)[1][0, 1:, :]
        layers.append(F.normalize(keys, p=2, dim=-1))

    handles = [block.attn.qkv.register_forward_hook(collect_keys)
               for block in model.blocks[-3:]]
    try:
        output_dir.mkdir(parents=True, exist_ok=True)
        for index, (tag, path) in enumerate(paths.items(), 1):
            with Image.open(path) as image:
                x = PREPROCESS(image.convert("RGB"))
            layers.clear()
            model.get_last_selfattention(x.unsqueeze(0).to(device))
            tokens = torch.stack(layers).cpu().numpy()
            if tokens.shape != (3, 1600, 384):
                raise RuntimeError(f"Unexpected token shape for {path}: {tokens.shape}")
            np.save(output_dir / (tag + ".npy"), tokens)
            if index % 100 == 0 or index == len(paths):
                print(f"Saved {index}/{len(paths)} images to {output_dir}")
    finally:
        for handle in handles:
            handle.remove()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract SAPNet DINO ViT-S/8 keys")
    parser.add_argument("--input_dir", type=Path, required=True,
                        help="Dataset root or its images directory")
    parser.add_argument("--output_dir", type=Path, required=True,
                        help="Dataset tokens directory")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    extract(image_list(args.input_dir), args.output_dir, args.device)
