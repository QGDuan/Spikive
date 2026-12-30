"""Independent diagnostic only. One positive pixel to each native SAM decoder.
No masks, predictions, embeddings, or scores are exposed to the 3D jobs.
There are no ground-truth imports in the solver. Labels are opened by
score_prompt15.py only after all masks for this teacher have been committed.
"""

from pathlib import Path
import os
import sys
import hashlib
import numpy as np
import torch
import time
from PIL import Image
from common15 import queries, read, savecsv, sha
from input5_geometry import workspace
from grid7 import PROJECT, plan

base = Path(os.environ["FBASE"]) / "prompt_test_only"


def digest(p):
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda: f.read(1024**2), b""):
            h.update(b)
    return h.hexdigest()


def sam1():
    sys.path[:0] = [str(PROJECT), str(PROJECT / "libs")]
    from segment_anything import sam_model_registry, SamFeatureExtractor

    path = PROJECT / "libs/segment_anything/sam_vit_h_4b8939.pth"
    assert digest(path) == "a7bf3b02f3ebf1267aba913ff637d9a2d5c33d3173bb679e46d9f338c26f262e"
    with torch.device("cuda"):
        m = sam_model_registry["vit_h"]()
    m.load_state_dict(torch.load(path, map_location="cpu", mmap=True, weights_only=True), strict=True)
    m.cuda().eval().requires_grad_(False)
    pred = SamFeatureExtractor(m)
    pred.upscale.eval().requires_grad_(False)

    def solve(rgb, points):
        pred.set_image(rgb, image_format="RGB")
        emb = pred.get_features()
        x = pred.transform.apply_coords(points, rgb.shape[:2])
        x = torch.as_tensor(x, device="cuda", dtype=torch.float)
        results = []
        scores = []
        for p in x.split(12):
            labels = torch.ones((len(p), 1), dtype=torch.int, device="cuda")
            sparse, dense = m.prompt_encoder(points=(p[:, None, :], labels), boxes=None, masks=None)
            logits, iou = m.mask_decoder(
                image_embeddings=emb,
                image_pe=m.prompt_encoder.get_dense_pe(),
                sparse_prompt_embeddings=sparse,
                dense_prompt_embeddings=dense,
                multimask_output=True,
            )
            y = m.postprocess_masks(logits, input_size=pred.input_size, original_size=pred.original_size)
            results.append((y > m.mask_threshold).cpu().numpy())
            scores.append(iou.float().cpu().numpy())
        pred.reset_image()
        return np.concatenate(results), np.concatenate(scores)

    return solve


def sam2():
    from sam_family import SAM2

    path = Path(os.environ["GSN7_SAM_HOME"]) / "sam2.1_hiera_large.pt"
    assert digest(path) == "2647878d5dfa5098f2f8649825738a9345572bae2d4350a2468587ece47dd318"
    m = SAM2("cuda")
    pred = m.predictor

    def solve(rgb, points):
        pred.set_image(rgb)
        results = []
        scores = []
        for p in points:
            y, s, _ = pred.predict(
                point_coords=p[None, :], point_labels=np.array([1]), multimask_output=True
            )
            results.append(y > 0)
            scores.append(s)
        pred.reset_predictor()
        return np.stack(results), np.stack(scores)

    return solve


@torch.inference_mode()
def run(t):
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(
        6.3 * 1024**3 / torch.cuda.get_device_properties(0).total_memory
    )
    assert t in {"sam1", "sam2"}
    solve = sam1() if t == "sam1" else sam2()
    rgbref = {
        (r["scene"], int(r["view"])): r["rgb"]
        for r in read(Path(f"metrics/{t}_train_test.csv"))
        if r["subset"] == "test"
    }
    out = base / t
    out.mkdir(exist_ok=True, parents=True)
    records = []
    for sc, d in plan.items():
        q = queries(sc)
        for v in d["test"]:
            assert v not in d["train"]
            todo = [r for r in q if r["src"] == v]
            if not todo:
                continue
            with Image.open(workspace(sc) / "images_undistorted" / d["files"][str(v)]) as im:
                rgb = np.array(im.convert("RGB"))
            assert sha(rgb) == rgbref[sc, v]
            points = np.asarray([[r["x"], r["y"]] for r in todo], dtype="<f4")
            start = time.monotonic()
            masks, scores = solve(rgb, points)
            assert (
                masks.shape == (len(points), 3, *rgb.shape[:2])
                and scores.shape == (len(points), 3)
                and np.isfinite(scores).all()
            )
            ids = np.asarray([r["q"] for r in todo], dtype="<i4")
            top = scores.argmax(axis=1).astype("u1")
            packed = np.packbits(masks, axis=-1)
            np.savez(
                out / f"{sc}_{v}.npz", masks=packed, scores=scores, q=ids, top=top, width=rgb.shape[1]
            )
            records.append(
                dict(
                    scene=sc,
                    view=v,
                    teacher=t,
                    n=len(todo),
                    rgb=sha(rgb),
                    prompts=sha(points),
                    responses=sha(packed),
                    quality=sha(scores),
                    top=sha(top),
                    elapsed=time.monotonic() - start,
                    peakMiB=torch.cuda.max_memory_reserved() / 2**20,
                )
            )
            print(
                t,
                sc,
                v,
                len(todo),
                round(records[-1]["elapsed"], 2),
                round(records[-1]["peakMiB"]),
                flush=True,
            )
            del masks, scores, packed
    assert sum(r["n"] for r in records) == 702
    savecsv(Path(f"metrics/{t}_prompt_proof.csv"), records)


if __name__ == "__main__":
    run(sys.argv[1])
