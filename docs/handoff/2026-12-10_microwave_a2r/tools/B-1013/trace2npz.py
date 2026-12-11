"""Expert trace.pt -> small npz (door angle, oven / bowl pose, phase, outcome) for the bank preview. CPU only."""
import sys

import numpy as np
import torch

out = {}
for i, t in enumerate(torch.load(sys.argv[1], map_location="cpu", weights_only=False)):
    f = t["frames"]
    out[f"q{i}"] = np.stack([x["extra/art/oven/q"].numpy() for x in f])
    out[f"oven{i}"] = np.stack([x["extra/art/oven/root"].numpy()[:7] for x in f])
    out[f"bowl{i}"] = np.stack([x["obj/bowl"].numpy()[:7] for x in f])
    out[f"rbody{i}"] = np.stack([x["right/bodies"].numpy() for x in f])
    out[f"phase{i}"] = np.array([m["phase"] for m in t["meta"]])
    out[f"ok{i}"] = np.array(t["outcome"])
np.savez_compressed(sys.argv[2], **out)
