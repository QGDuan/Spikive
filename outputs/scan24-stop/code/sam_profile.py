"""Benchmark original SAM and the local graph decoders on the same image and prompt."""

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import torch

from blocking_wait import setup
from click_summary import METHODS, csvsave, entries, image
from cuda_check import from_ply, mkcam
from dtu_scene import config, inputs
from profile_clicks import engines

HERE = Path(__file__).resolve().parent


@torch.no_grad()
def run(args):
    root = args.results
    raw = root / "compare" / "sam" / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    cfg = config(HERE / "dtu24.json")
    sys.path.insert(0, str(cfg["project"]))
    from core.renderer import render
    from libs.segment_anything import build_sam_vit_h
    from libs.segment_anything.utils.transforms import ResizeLongestSide

    checkpoint = cfg["project"] / "libs/segment_anything/sam_vit_h_4b8939.pth"
    sam = build_sam_vit_h(str(checkpoint)).cuda().eval().requires_grad_(False)
    trans = ResizeLongestSide(sam.image_encoder.img_size)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    names = ["sam", *METHODS]
    machine = json.loads((root / "compare/raw/machine.json").read_text())
    machine.update(
        repeat=args.repeat,
        methods=names,
        checkpoint=checkpoint.name,
        precision="float32",
        pick="argmax model iou score among three",
        wait="blocking",
        start_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        gpu=torch.cuda.get_device_name(),
        logical_cpus=os.cpu_count(),
        torch=torch.__version__,
    )
    (raw / "machine.json").write_text(json.dumps(machine, indent=2) + "\n")
    for kk, ((scene, src), data) in enumerate(entries(root).items()):
        if args.scenes and scene not in args.scenes:
            continue
        name = f"{scene}_{src}"
        base = args.work if scene == "scan24" else args.work / "more" / scene
        c = config(HERE / "dtu24.json" if scene == "scan24" else base / "config.json")
        if args.local24 and scene in ("scan24", "control24"):
            c["workspace"] = args.local24.resolve()
        _, feature, views = inputs(c)
        pick = np.load(base / "obs" / f"pick{src}.npz")["ids"]
        cam = mkcam(
            c["workspace"], next(v for v in views if int(Path(v[0]).stem) == src)
        )
        model = from_ply(c["workspace"] / c["model"], 3)
        assert np.array_equal(model._semantic.cpu().numpy(), feature)
        fn = engines(root, args.work, scene)
        pipe = SimpleNamespace(compute_cov3D_python=False, depth_ratio=0.0, debug=False)
        bg = torch.zeros(3, device="cuda")
        rgb = torch.zeros((len(feature), 3), device="cuda")
        im = image(data["a"])
        orig = im.shape[:2]
        assert orig == pick.shape
        pts = data["points"]
        for x, y, s in pts:
            assert int(pick[y, x]) == s and s >= 0
        wall = time.perf_counter_ns
        cpu = time.process_time_ns

        def encode():
            frame = trans.apply_image(im)
            tensor = torch.as_tensor(frame, device="cuda").permute(2, 0, 1).contiguous()
            e = sam.image_encoder(sam.preprocess(tensor)[None])
            torch.cuda.synchronize()
            return e, frame.shape[:2], tensor

        emb, input_size, img_tensor = encode()
        enc_times = []
        for _ in range(3):
            t0 = wall()
            u = cpu()
            emb, input_size, img_tensor = encode()
            v = cpu()
            t1 = wall()
            enc_times.append((t1 - t0, v - u))

        def point(x, y):
            coord = trans.apply_coords(np.array([[x, y]], np.float32), orig)
            return torch.as_tensor(coord, dtype=torch.float, device="cuda")[
                None
            ], torch.ones((1, 1), device="cuda", dtype=torch.int)

        def sam_call(x, y, save=False):
            sparse, dense = sam.prompt_encoder(
                points=point(x, y), boxes=None, masks=None
            )
            lo, score = sam.mask_decoder(
                image_embeddings=emb,
                image_pe=sam.prompt_encoder.get_dense_pe(),
                sparse_prompt_embeddings=sparse,
                dense_prompt_embeddings=dense,
                multimask_output=True,
            )
            out = sam.postprocess_masks(lo, input_size, orig)[0] > sam.mask_threshold
            if save:
                return out.cpu().numpy(), score[0].cpu().numpy()
            return (
                torch.index_select(out, 0, torch.argmax(score[0]).view(1))[0]
                .cpu()
                .numpy()
            )

        def gs_call(method, x, y):
            ids, _, _ = fn[method](int(pick[y, x]))
            rgb.zero_()
            rgb.index_fill_(
                0, torch.as_tensor(ids, device="cuda", dtype=torch.long), 1.0
            )
            z = render(cam, model, pipe, bg, override_color=rgb)["render"][0]
            return (z >= 0.5).cpu().numpy()

        masks = []
        scores = []
        for x, y, _ in pts:
            a, q = sam_call(x, y, True)
            scores.append(q)
            masks.append(np.packbits(a, axis=-1))
        ref = sam(
            [
                dict(
                    image=img_tensor,
                    original_size=orig,
                    point_coords=point(*pts[0][:2])[0],
                    point_labels=point(*pts[0][:2])[1],
                )
            ],
            multimask_output=True,
        )[0]
        assert np.array_equal(
            masks[0], np.packbits(ref["masks"][0].cpu().numpy(), axis=-1)
        )
        assert np.allclose(ref["iou_predictions"][0].cpu().numpy(), scores[0])
        masks = np.stack(masks)
        scores = np.stack(scores)
        indices = scores.argmax(1)
        assert np.isfinite(scores).all()
        np.savez_compressed(
            raw / f"{name}_pred.npz",
            candidates=masks,
            scores=scores,
            indices=indices,
            encode_ns=enc_times,
            points=pts,
        )
        expected = {"sam": masks[np.arange(len(pts)), indices]}
        with np.load(root / "compare/raw" / f"{name}_masks.npz") as graph:
            for k in METHODS:
                expected[k] = graph["src_" + k]
        for _ in range(4):
            for k in names:
                x, y, _ = pts[0]
                test = sam_call(x, y) if k == "sam" else gs_call(k, x, y)
                assert np.array_equal(np.packbits(test, axis=1), expected[k][0]), (
                    name,
                    k,
                )
        print(
            "ready",
            name,
            orig,
            len(pts),
            "warm encode ms",
            np.median(np.array(enc_times)[:, 0]) / 1e6,
            flush=True,
        )
        rng = np.random.default_rng(43852 + kk)
        schedule = [(j, k) for j in range(len(pts)) for k in names]
        gc.collect()
        gc.disable()
        runs = []
        torch.cuda.synchronize()
        try:
            for cycle in range(args.repeat):
                rng.shuffle(schedule)
                for j, k in schedule:
                    x, y, _ = pts[j]
                    t0 = wall()
                    u = cpu()
                    result = sam_call(x, y) if k == "sam" else gs_call(k, x, y)
                    v = cpu()
                    t1 = wall()
                    runs.append(
                        dict(
                            repeat=cycle,
                            click=j,
                            method=k,
                            wall_ns=t1 - t0,
                            process_cpu_ns=v - u,
                        )
                    )
                    if cycle in [0, args.repeat - 1]:
                        assert np.array_equal(
                            np.packbits(result, axis=1), expected[k][j]
                        ), (name, k, j)
                if cycle in [0, args.repeat - 1]:
                    print(
                        name, cycle + 1, "rounds", len(runs), "mask count", flush=True
                    )
        finally:
            gc.enable()
        csvsave(raw / f"{name}_raw.csv", runs)
    print("SAM PROFILE OK", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("work", type=Path)
    ap.add_argument("--results", type=Path, default=HERE.parent)
    ap.add_argument("--local24", type=Path)
    ap.add_argument("--scenes", nargs="+")
    ap.add_argument("--repeat", type=int, default=7)
    args = ap.parse_args()
    driver, state = setup()
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    torch.empty(1, device="cuda")
    flags, active = state()
    assert active and flags & 7 == 4
    run(args)
