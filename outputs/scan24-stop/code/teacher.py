"""All outputs of this file are observations, never learnable parameters."""

from pathlib import Path

import cv2
import numpy as np
import torch
from scipy.ndimage import find_objects, label

from dtu_scene import config

VIEWS = [
    0,
    4,
    8,
    12,
    15,
    17,
    19,
    20,
    21,
    22,
    24,
    26,
    27,
    28,
    29,
    31,
    33,
    36,
    38,
    39,
    40,
    41,
    44,
    45,
    46,
    47,
    48,
]
HERE = Path(__file__).resolve().parent


@torch.no_grad()
def proposals(model, bgr, step=16):
    """Regular grid, no object-specific prompts. NMS favors reliable small/medium masks."""
    h, w = bgr.shape[:2]
    nh, nw = round(h * 1024 / w), 1024
    rgb = cv2.resize(bgr[:, :, ::-1], (nw, nh), interpolation=cv2.INTER_LINEAR)
    inp = model.preprocess(torch.as_tensor(rgb, device="cuda").permute(2, 0, 1))[None]
    with torch.autocast("cuda", dtype=torch.bfloat16):
        embedding = model.image_encoder(inp)
    xy = np.stack(
        np.meshgrid(np.arange(step / 2, nw, step), np.arange(step / 2, nh, step)),
        axis=-1,
    ).reshape(-1, 2)
    chunks = []
    for pts in torch.as_tensor(xy, dtype=torch.float32, device="cuda").split(64):
        sparse, dense = model.prompt_encoder(
            points=(pts[:, None], torch.ones((len(pts), 1), device=pts.device)),
            boxes=None,
            masks=None,
        )
        scores, iou = model.mask_decoder(
            image_embeddings=embedding.float(),
            image_pe=model.prompt_encoder.get_dense_pe(),
            sparse_prompt_embeddings=sparse,
            dense_prompt_embeddings=dense,
            multimask_output=True,
        )
        keep = iou > 0.77
        masks = scores[keep][:, : round(nh / 4)]
        a = (masks > 0).sum((1, 2))
        stab = (masks > 1).sum((1, 2)) / (masks > -1).sum((1, 2)).clamp(min=1)
        filt = (a >= 27) & (a < 0.12 * masks.shape[1] * masks.shape[2]) & (stab > 0.78)
        rank = (iou[keep] + 0.5 * stab)[filt]
        if filt.any():
            chunks.append((masks[filt], rank))
    if not chunks:
        return np.zeros((h, w), "i4"), []
    vals, rank = [torch.cat(z) for z in zip(*chunks)]
    flat = (vals.flatten(1) > 0).float()
    area = flat.sum(1)
    # Homogeneous NMS over low resolution proposal masks.
    ov = (flat.half() @ flat.T.half()).float()
    ov /= torch.minimum(area[:, None], area[None, :]).clamp(min=1)
    ok = (ov > 0.65).cpu().numpy()
    ids = (rank - 0.035 * area.log()).argsort(descending=True).cpu().numpy()
    blocked = np.zeros(len(ids), bool)
    chosen = []
    for idx in ids:
        if not blocked[idx]:
            chosen.append(int(idx))
            blocked |= ok[idx]
    valid = torch.tensor(chosen, device=rank.device)
    records = []
    out = np.zeros((h, w), "i4")
    # Separate disconnected regions of one prediction. Avoid coupling disjoint identical objects.
    for i in reversed(valid.tolist()):
        m = (
            cv2.resize(vals[i].cpu().numpy(), (w, h), interpolation=cv2.INTER_LINEAR)
            > 0
        )
        m = cv2.morphologyEx(m.astype("u1"), cv2.MORPH_CLOSE, np.ones((3, 3), "u1"))
        cc, n = label(m)
        for j, b in enumerate(find_objects(cc)):
            in_blob = cc[b] == j + 1
            if int(in_blob.sum()) < 330:
                continue
            records.append((int(in_blob.sum()), float(rank[i])))
            out[b][in_blob] = len(records)
    return out, records


def main(dest, c=None, train=VIEWS):
    if c is None:
        c = config(HERE / "dtu24.json")
    import sys

    sys.path.insert(0, str(c["project"]))
    from libs.segment_anything import build_sam_vit_h

    model = (
        build_sam_vit_h(
            str(c["project"] / "libs/segment_anything/sam_vit_h_4b8939.pth")
        )
        .cuda()
        .eval()
        .requires_grad_(False)
    )
    cv2.setNumThreads(1)
    dest.mkdir(parents=True, exist_ok=True)
    for ix in train:
        p = dest / f"{ix:04d}.npz"
        if p.exists():
            continue
        im = cv2.imread(str(c["workspace"] / f"images_undistorted/{ix:04d}.png"))
        a, rec = proposals(model, im)
        np.savez_compressed(p, labels=a, records=np.array(rec))
        print(ix, len(rec), "regions", "coverage", round(np.mean(a > 0), 3), flush=True)


if __name__ == "__main__":
    import sys

    main(Path(sys.argv[1]))
