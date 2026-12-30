"""Reconstruct the two frozen encoder packages in an explicit local directory.

Preparation requires Python 3.10+ and the standard library. No login, token or
environmental Hugging Face cache. Inference additionally uses torch, torchvision,
numpy, timm, safetensors and einops. See IMAGE_FAMILY.md for tested versions.

    python code/prepare_images7.py --root /dev/shm/gsn7/image_family
    python code/prepare_images7.py --root /dev/shm/gsn7/image_family --verify-only

--mirror explicitly selects hf-mirror.com for the two public HF repositories.
The NVIDIA Python sources always come from the pinned GitHub tree.
"""

import argparse
import hashlib
import os
from pathlib import Path
import tarfile
import tempfile
import time
import urllib.error
import urllib.request


# filename -> (size in bytes, SHA-256). Public revisions pinned by commit.
MODELS = {
    "timm/vit_small_patch16_dinov3.lvd1689m": (
        "3bf4720a82ec2066db88137180ff1f83a675cef0",
        {
            "config.json": (
                670,
                "8eb1eeb3a94a3faddfcdd9ae693607a9cd9c8b91c34381578f7f0a48ce454eef",
            ),
            "model.safetensors": (
                86362376,
                "2a1ec16ae28ffa07bc0ead0241ee7df9fc26451fe6f9f839b7b3afa0a906b040",
            ),
        },
    ),
    "nvidia/C-RADIOv3-B": (
        "44653a0482cf460bb4f12595fc3cc3dfecc403d1",
        {
            "config.json": (
                5916,
                "f78c3717c6ba4059521ec4a5f70dfbc7c8b436f34202e893e9a7b55869ed9c5b",
            ),
            "model.safetensors": (
                393038784,
                "27881c65f10ab2a16d4b2bda2d6f52ddc8410b0980837fc96914e72a7d190b9b",
            ),
        },
    ),
}
REVISION = "4ffaf15d0ff48197c194e306772bdb5fb92db230"
ARCHIVE = f"https://codeload.github.com/NVlabs/RADIO/tar.gz/{REVISION}"
# Per-file SHA-256 for the official NVlabs/RADIO tree. Never extract other
# archive members, create symlinks or execute a downloaded setup script.
SOURCES = {
    "LICENSE": (
        4295,
        "b3db9dbff447fb349db6612474db9e0992333d09a685697381221812c0c1965c",
    ),
    "hubconf.py": (
        7985,
        "99677a6302857b1d1e745a72f0a9840101910dc7f3865e8ebf2ac48c9aaeb4a9",
    ),
    "radio/__init__.py": (
        800,
        "ddd44b8c7b53ad33f14682d7491014db9ee044ae0ee37c1b7e898935acbe7969",
    ),
    "radio/adaptor_attn.py": (
        1843,
        "fbcb901111f691da32c632749a92505854a3b7c3e4b650bb7d49d38c74485ce1",
    ),
    "radio/adaptor_base.py": (
        1771,
        "e8def6b388c80ea8a6e1e4e50c044aa3a77338f7e9bb34f7d2450dbf317c2eaf",
    ),
    "radio/adaptor_generic.py": (
        3747,
        "3d1b5a015ff3754a9eb64cd56b4d04cae01e537a1ffa606adaf904c55fff07a1",
    ),
    "radio/adaptor_mlp.py": (
        4025,
        "e75a9ed1f7f58c749dec5a510d699f36f32fdb7f3b61cd8a7e3ccd5afd2c9b77",
    ),
    "radio/adaptor_module_factory.py": (
        3278,
        "2beac17dc5824c7d9f925dc782cdd4b49bd15cf206bf1cbaa9108a8966e33316",
    ),
    "radio/adaptor_registry.py": (
        1371,
        "16963e07de300e5f3cbd5e343aed111d04e4e55a50e07f50ccc2ab930883ea1e",
    ),
    "radio/block.py": (
        2044,
        "64f1307ca328dbab2a7c55c37a08ab5da79a6314a9bf450ffa137e7cf42671a4",
    ),
    "radio/cls_token.py": (
        1787,
        "64ee35f128380c3bb9bc1a913e98ac328220be88964f2092686c637ef866fc79",
    ),
    "radio/common.py": (
        7158,
        "d6aec26f885e1a8f2c3eab7db76eb97594c5b2ff47a0fdf888c16fc42fa403f1",
    ),
    "radio/conv.py": (
        2414,
        "b63c4479dbca534b4283e8e30246a6fc512bd5b62fc0802830c8358ca13c9e97",
    ),
    "radio/dinov2_arch.py": (
        35529,
        "5433d08522c28f46a69e710da1a86fc1d76fc03562dbb9b2b49baf5db21195d3",
    ),
    "radio/dual_hybrid_vit.py": (
        7179,
        "86853ae2ed28c902529cd9b78201350e7dba1cf54ea9e57578241ecc0d88d867",
    ),
    "radio/enable_cpe_support.py": (
        6775,
        "0ba42a75f50ef2780d5847991b4eb301e0b1d9b86f37ee4ecf231ee99bca9335",
    ),
    "radio/enable_damp.py": (
        1290,
        "7e2a0b6f8934ac6e4a4768e5ca84cb4ff09ba3726a470f1cf046bd5169b2e334",
    ),
    "radio/enable_spectral_reparam.py": (
        11004,
        "b8e703400604ee5f9cdfac0de9b857b7f5126aad8bba03604b04f52f7641d6cb",
    ),
    "radio/eradio_model.py": (
        58289,
        "bf76c60b991813eef45c76246cd7dcee3fefbf39bde3d2b6ac8576067012d05f",
    ),
    "radio/extra_models.py": (
        5763,
        "a938b96715266d2f65325e56d0d8e42465d23e944e905d2820023472785c55a9",
    ),
    "radio/extra_timm_models.py": (
        9892,
        "d7364d5abf5b617782366948f0e593d7a2df275b076094afa1ebc5276a9f7102",
    ),
    "radio/feature_normalizer.py": (
        4399,
        "a74401f5220c2e5960d39addce9ba40f481efca9ab44bb9d96535ed23e1ef62b",
    ),
    "radio/forward_intermediates.py": (
        5604,
        "eb5a562d11edc655876eeb95bc1c3b4c7484b963dae41a3f76f7acd2a6906b9e",
    ),
    "radio/hf_model.py": (
        7935,
        "d28c0a0238ca8854a9af5a9f003761332bfc9182601b3b7466d9242be91ee96f",
    ),
    "radio/input_conditioner.py": (
        1613,
        "8097a180dc7e3700d07b23a94febf30ff98d3b248203294a4e1f9db0e1ee06c7",
    ),
    "radio/open_clip_adaptor.py": (
        1623,
        "c2eb9166de48f5eb5f90f8a750e8ebe67da93698e794dc0bbdab5f013bab8e66",
    ),
    "radio/radio1d.py": (
        78608,
        "8a7dda0f78aad5a1e11627e8411919f4cbb0002f42a4f7c22c35a518957f5cb8",
    ),
    "radio/radio_model.py": (
        14992,
        "7799257a56581c45daa36e8bef4bcec335f86f5f0a89cfd53cd40da2d64ecc95",
    ),
    "radio/siglip2_adaptor.py": (
        3307,
        "1f40f7d77beefd69ad86aac61b12c82ed915b4012e6bea1628fc8abe80782851",
    ),
    "radio/utils.py": (
        1109,
        "3b83163ce2650ef04973538dd79716ab015d24344ea25d52cfb0c37b093ba4ba",
    ),
    "radio/vision_transformer_xpos.py": (
        13097,
        "a43bbfd917148033ae45587d1a66f39f68a991651974bf812386308d457f954b",
    ),
    "radio/vit_patch_generator.py": (
        11733,
        "e7d9956b3416daee1bfd6cd6aa73d98143eab900ac50c9b54252f2240d443337",
    ),
    "radio/vitdet.py": (
        6318,
        "5b83b4c7b90b797d854a6da2fd4093ce9210a52533d3f7ba6bf505793b6c68c3",
    ),
}


def digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as f:
        for part in iter(lambda: f.read(1 << 20), b""):
            sha.update(part)
    return path.stat().st_size, sha.hexdigest()


def valid(path, expected):
    if path.is_symlink():
        raise ValueError(f"Refusing symlink {path}")
    if not path.exists():
        return False
    if not path.is_file() or digest(path) != expected:
        raise ValueError(
            f"Existing file failed integrity check. Left untouched: {path}"
        )
    return True


def fetch(url, destination, limit):
    # URLs here are fixed HTTPS resources. Do not log redirected signed URLs.
    req = urllib.request.Request(url, headers={"User-Agent": "GSN7-weights/1.0"})
    for trial in range(4):
        size = 0
        try:
            with (
                urllib.request.urlopen(req, timeout=60) as src,
                destination.open("wb") as dst,
            ):
                if not src.geturl().startswith("https://"):
                    raise ValueError("Expected HTTPS redirect")
                while chunk := src.read(1 << 20):
                    size += len(chunk)
                    if size > limit:
                        raise ValueError("File exceeds its size limit")
                    dst.write(chunk)
                expected = src.headers.get("Content-Length")
                if expected is not None and int(expected) != size:
                    raise OSError("Incomplete response")
                return
        except (OSError, urllib.error.URLError) as error:
            status = getattr(error, "code", None)
            if trial == 3 or status in (401, 403, 404):
                raise RuntimeError(
                    f"Download failed for {url} ({status or type(error).__name__})"
                ) from None
            time.sleep(2**trial)


def publish(staged, destination, expected):
    if not valid(staged, expected):
        raise ValueError(f"Downloaded file missing: {staged.name}")
    destination.parent.mkdir(exist_ok=True, parents=True)
    # Temporary files live on the same filesystem. Hard links are atomic and
    # fail on any existing destination, unlike replace().
    try:
        os.link(staged, destination)
    except FileExistsError:
        if not valid(destination, expected):
            raise


def layout(root, mirror):
    host = "hf-mirror.com" if mirror else "huggingface.co"
    for repo, (rev, files) in MODELS.items():
        for name, spec in files.items():
            yield (
                root / repo.split("/")[1] / name,
                spec,
                f"https://{host}/{repo}/resolve/{rev}/{name}",
            )


def restore(root, verify_only=False, mirror=False):
    if verify_only and not root.is_dir():
        raise FileNotFoundError(root)
    root.mkdir(parents=True, exist_ok=True)
    repo = root / "RADIO-main"
    # Validate every existing artifact before attempting any download.
    for folder in [
        repo,
        repo / "radio",
        *(p.parent for p, _, _ in layout(root, mirror)),
    ]:
        if folder.is_symlink():
            raise ValueError(f"Refusing symlink {folder}")
    for file in (repo / "radio").rglob("*.py"):
        if file.relative_to(repo).as_posix() not in SOURCES:
            raise ValueError(f"Unexpected Python file {file}")
    missing = [
        (p, spec, url) for p, spec, url in layout(root, mirror) if not valid(p, spec)
    ]
    needed = {p for p, spec in SOURCES.items() if not valid(repo / p, spec)}
    if verify_only and (missing or needed):
        raise ValueError(
            f"Missing {len(missing)} model files and {len(needed)} source files"
        )
    if missing or needed:
        with tempfile.TemporaryDirectory(prefix=".prepare-images-", dir=root) as tmp:
            stage = Path(tmp)
            for i, (path, spec, url) in enumerate(missing):
                print(f"Fetching {url}", flush=True)
                part = stage / f"model-{i}"
                fetch(url, part, spec[0])
                publish(part, path, spec)
            if needed:
                print(f"Fetching {ARCHIVE}", flush=True)
                bundle = stage / "radio.tar.gz"
                fetch(ARCHIVE, bundle, 64 * 2**20)
                prefix = f"RADIO-{REVISION}/"
                with tarfile.open(bundle, mode="r|gz") as src:
                    for member in src:
                        if not member.name.startswith(prefix):
                            continue
                        name = member.name[len(prefix) :]
                        if name not in needed:
                            continue
                        spec = SOURCES[name]
                        if not member.isfile() or member.size != spec[0]:
                            raise ValueError(f"Malformed source member {name}")
                        # The manifest above supplies every allowed relative path.
                        item = stage / name
                        item.parent.mkdir(parents=True, exist_ok=True)
                        with src.extractfile(member) as f, item.open("xb") as target:
                            target.write(f.read())
                        valid(item, spec)
                for name in sorted(needed):
                    publish(stage / name, repo / name, SOURCES[name])
    for p, spec, _ in layout(root, mirror):
        if not valid(p, spec):
            raise FileNotFoundError(p)
    for name, spec in SOURCES.items():
        if not valid(repo / name, spec):
            raise FileNotFoundError(name)
    print(
        f"Verified two models, two configurations, {len(SOURCES)} NVIDIA source and license files in {root}"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument(
        "--verify-only", action="store_true", help="Offline verification, no writes"
    )
    parser.add_argument(
        "--mirror",
        action="store_true",
        help="Use public hf-mirror.com for model downloads",
    )
    opt = parser.parse_args()
    restore(opt.root.expanduser().resolve(), opt.verify_only, opt.mirror)


if __name__ == "__main__":
    main()
