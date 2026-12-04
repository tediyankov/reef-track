"""Save a trained WaterSplatting model's Gaussians (centres, opacity, base colour) as a small .npz, so
the laptop can compare the 3D structure two models learned without copying whole checkpoints.

    python dump_gaussians.py <model output dir, e.g. ~/reefrender/outputs/watersplatting/<model>>
    -> <model dir>/gaussians.npz   (means (N,3) in the model's own normalised frame, opacity (N,) 0-1,
                                     rgb (N,3) 0-1, plus the dataparser transform/scale to undo it)
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch

C0 = 0.28209479177387814  # spherical-harmonics DC constant


def main(model_dir):
    model_dir = Path(model_dir).expanduser()
    ckpts = sorted(model_dir.glob("water-splatting/run/nerfstudio_models/step-*.ckpt"))
    if not ckpts:
        sys.exit(f"no checkpoint under {model_dir}")
    sd = torch.load(ckpts[-1], map_location="cpu", weights_only=False)["pipeline"]

    def find(key):
        hits = [k for k in sd if k.endswith(key)]
        if not hits:
            sys.exit(f"no '{key}' in checkpoint; keys look like: {list(sd)[:20]}")
        return sd[hits[0]].float().numpy()

    means = find("means")
    opacity = 1 / (1 + np.exp(-find("opacities").reshape(-1)))
    rgb = np.clip(find("features_dc").reshape(len(means), -1)[:, :3] * C0 + 0.5, 0, 1)
    dp = json.loads((model_dir / "water-splatting" / "run" / "dataparser_transforms.json").read_text())
    np.savez_compressed(model_dir / "gaussians.npz", means=means.astype(np.float32),
                        opacity=opacity.astype(np.float32), rgb=rgb.astype(np.float16),
                        transform=np.array(dp["transform"]), scale=np.array(dp["scale"]))
    print(f"{ckpts[-1].name}: {len(means):,} Gaussians -> {model_dir / 'gaussians.npz'}")


if __name__ == "__main__":
    main(sys.argv[1])
