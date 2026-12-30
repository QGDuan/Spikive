"""Prepare and verify SAM 2.1 Large only. No authentication or package installation.

Run with the project's torch/torchvision/hydra-core environment. Only the
pure-Python iopath and portalocker dependencies are unpacked into ROOT/pkgs.
No setup.py, wheel scripts or downloaded code is executed here.
"""
import argparse
import concurrent.futures
import hashlib
from pathlib import Path
import os
import subprocess
import tarfile
import tempfile
import zipfile

COMMIT = "2b90b9f5ceec907a1c18123530e92e794ad901a4"
MODEL = "sam2.1_hiera_large.pt"
MODEL_SHA = "2647878d5dfa5098f2f8649825738a9345572bae2d4350a2468587ece47dd318"
WEIGHTS = "https://dl.fbaipublicfiles.com/segment_anything_2/092824/" + MODEL
PACKAGES = {
    "iopath": ("https://files.pythonhosted.org/packages/72/73/b3d451dfc523756cf177d3ebb0af76dc7751b341c60e2a21871be400ae29/iopath-0.1.10.tar.gz",
               "3311c16a4d9137223e20f141655759933e1eda24f8bff166af834af3c645ef01"),
    "portalocker": ("https://files.pythonhosted.org/packages/0f/fc/5c9d32778942b254dbe29528cce6318f23bea0200a9c1b71173baffc72e1/portalocker-4.5.0-py3-none-any.whl",
                    "a7155dbbf4b07379980cc01bd2cd367bbb5fcf9646703cd9193ed364a9730c1a"),
}
FILES = {
    "official/LICENSE": "c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4",
    "official/sam2/__init__.py": "b87ca1e95cd54b81766e8c74acf0e937952639529e40d2b4088693286f49419e",
    "official/sam2/automatic_mask_generator.py": "66df266dbe14412305ae3398f0ec1bb21b303a93216b102d767e6c4ee5d4c3d7",
    "official/sam2/benchmark.py": "9b7a3506b88842ec09031fb7cd0fc1d3fed82e137ce06dbca10495e6c180dda9",
    "official/sam2/build_sam.py": "856d64d71e44407401297b551884fb4cd1aba8082de0ff5fc60fac3dd42f094d",
    "official/sam2/configs/sam2.1/sam2.1_hiera_l.yaml": "1dbd6cb6dfebeaf588c7006ee222c6efbfa9049a7ad472a3cdfb2f5d919e8107",
    "official/sam2/configs/sam2.1/sam2.1_hiera_t.yaml": "f932eac1c6241e910031b2f000a81cd9f8a8d4896e2277ab5ffb721f378b188d",
    "official/sam2/modeling/__init__.py": "34bd8069c54764e7b8d73a78905dbe6467140a2f73170875128f6ca4d8cdd0aa",
    "official/sam2/modeling/backbones/__init__.py": "34bd8069c54764e7b8d73a78905dbe6467140a2f73170875128f6ca4d8cdd0aa",
    "official/sam2/modeling/backbones/hieradet.py": "03785581ca304d0451ae0df7a08ee0bf1e1dbe66fad285066e6b9ffc0d88d64f",
    "official/sam2/modeling/backbones/image_encoder.py": "16eaad232220386f510ca8dfab8655e63699977149a4daf9ce9c6f374e6777a9",
    "official/sam2/modeling/backbones/utils.py": "c4a0657db2a92bda2a7ff116cd4017f6b1c59af6408093d8874eb08a0df476ad",
    "official/sam2/modeling/memory_attention.py": "07358cb7f58ec3788e88ff4e6415f8a9d628a3963529d6e2c915494a5347c8e2",
    "official/sam2/modeling/memory_encoder.py": "73f7089ae5fdacdfcaaf3deca1ca6d9f84d89e7deb9cf97589622a9ef17ba42f",
    "official/sam2/modeling/position_encoding.py": "b51404718c0d38f381293c8e5e00a15d129651b7f09b1158002d8974a30967b5",
    "official/sam2/modeling/sam/__init__.py": "34bd8069c54764e7b8d73a78905dbe6467140a2f73170875128f6ca4d8cdd0aa",
    "official/sam2/modeling/sam/mask_decoder.py": "ca3523c58365574faddf1bfb54f374e4b4beba05127185ea2b17d22b916e099a",
    "official/sam2/modeling/sam/prompt_encoder.py": "4965ccb4a4504aa4d7246b2ad66ffeacd2626415c86a261dc1c65ffd8ae1d40d",
    "official/sam2/modeling/sam/transformer.py": "cda19052331e775190ce8b1159efcb828a4632d931a6d8bd4d47109f121782f1",
    "official/sam2/modeling/sam2_base.py": "69a46b44e8625f509791352bd09beaafe589cd7d872721384e63d37f9fdc6e41",
    "official/sam2/modeling/sam2_utils.py": "e35bbf13bc2e544a0272cd3f9539af38a752676ac3cd744be31cd8220afee804",
    "official/sam2/sam2_image_predictor.py": "f13e5f9d94e5c8d9d2c3622dab20c8f334c089ef2ee5ea8e199da7d332b029ba",
    "official/sam2/sam2_video_predictor.py": "912555920a77f72ded07839efa33fcceecc79f3523abbec783f0be46ee2c55c2",
    "official/sam2/sam2_video_predictor_legacy.py": "e0c054112f21bfa63620f2026c8bb2e0f4e284b138d09426a08d39f2e882c3f2",
    "official/sam2/utils/__init__.py": "34bd8069c54764e7b8d73a78905dbe6467140a2f73170875128f6ca4d8cdd0aa",
    "official/sam2/utils/amg.py": "b7b33090e2af72e04dbb815c8f32aff41a4ed1abf9668f62b59f1bdd640ca5d8",
    "official/sam2/utils/misc.py": "01600c01c161cd079d7106fb1d4da845cf91aa31ab2bcecaf8cb151b6d6d20a2",
    "official/sam2/utils/transforms.py": "ba3a64f4600c62f209206a6df3b40e3fcf133edae32fad658831bb0c2a6d1146",
    "pkgs/iopath-0.1.10.dist-info/licenses/LICENSE": "52412d7bc7ce4157ea628bbaacb8829e0a9cb3c58f57f99176126bc8cf2bfc85",
    "pkgs/iopath/__init__.py": "0c235d04461021792c89ad3d3415d4f35d3b9ac14bf5f0a58970d77dc9648749",
    "pkgs/iopath/common/__init__.py": "0123fdedd9c5b94cb5ae583416f1240b79e3f0d85efd7b927eda466d726bdbd2",
    "pkgs/iopath/common/download.py": "c3035d7e194d7925f68845d4e74b02c5f3273f4a3f44d322192a52e90383cec5",
    "pkgs/iopath/common/event_logger.py": "004fc65fae8f0b260c43391785d70f1293e93c4e3c51837c6906fbbc51441f37",
    "pkgs/iopath/common/file_io.py": "fd20391c8ebebacf9acbc1336f0643433dd5668410e55c0d05e066d51cfd541e",
    "pkgs/iopath/common/non_blocking_io.py": "cd01da0240677799725922620b02b5dee029d786e7ee369824e94ce4a4af9590",
    "pkgs/iopath/common/s3.py": "2ca5edbf55ba3f54415ebceb9d8a4cd927d24108993e2163b04c5ecbba7c9dad",
    "pkgs/iopath/tabular/__init__.py": "25bf9e4803f238790789a985fa2551fbb02665bc3f0a337fb2fc8256b14e14f7",
    "pkgs/iopath/tabular/tabular_io.py": "5b287921eea080e7f953a35629355d407ef8913fda4ecdfdd90c68c368848165",
    "pkgs/iopath/version.py": "d5410e9558f50c0b3fc60d7f5956eba31b1db82cab5d5f4c05dc4750a0126111",
    "pkgs/portalocker-4.5.0.dist-info/licenses/LICENSE": "a50570fa3b3102a42d7babb0569238b0b3c0aedce0063c8e4d65060dfd3f7293",
    "pkgs/portalocker/__about__.py": "eebcabe906d795bb558202d11cb67d12d1aea9bd8c71b5c32d08f630827659e1",
    "pkgs/portalocker/__init__.py": "35ef9abb0a1913e2950002b22c189fda330633fd86e66213327d7a8077128003",
    "pkgs/portalocker/__main__.py": "e07bffb967884aa63334e89147d68bac09e5b5ec7672c4cab0cd9526716fe2ef",
    "pkgs/portalocker/constants.py": "dac45ada6592bd4eea349f7800e1b1367ae58d5c87236b014e4e6d4b13a7ed3d",
    "pkgs/portalocker/exceptions.py": "aa0354c98800725bd3a6686e99655a5c3132502af311cb9a89bc1656fc9d71b3",
    "pkgs/portalocker/portalocker.py": "aacf15d2513f9a34626bb82cce1f50779c735c396e559fc59f64e8e2fd24765e",
    "pkgs/portalocker/redis.py": "15a60674869f7c4640c50f6c93dafba63bf93a40feaf6cacee9989b7d7820514",
    "pkgs/portalocker/types.py": "e7939bb8b7a6f1e4a634409958322d6c600b327513058b2a47dd1be592b68925",
    "pkgs/portalocker/utils.py": "1caedef16ca7b41d4771852a75663bf2696b0b6fed6df950110688169857f99b"
}


def sha(file):
    digest = hashlib.sha256()
    with file.open("rb") as stream:
        for block in iter(lambda: stream.read(2**20), b""):
            digest.update(block)
    return digest.hexdigest()


def valid(file, expected):
    if file.is_symlink():
        raise ValueError(f"refusing symlink {file}")
    if not file.exists():
        return False
    if sha(file) != expected:
        raise ValueError(f"SHA256 mismatch for {file}, leaving existing file intact")
    return True


def fetch(dst, urls, expected, timeout=25):
    if valid(dst, expected):
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=dst.parent, prefix=".download-") as tmp:
        for url in urls:
            result = subprocess.run(["curl", "-q", "-fsSL", "--proto", "=https",
                         "--proto-redir", "=https", "--connect-timeout", "12",
                         "--max-time", str(timeout), "--output", tmp.name, url],
                         capture_output=True)
            if not result.returncode and sha(Path(tmp.name)) == expected:
                os.link(tmp.name, dst)
                return
        raise RuntimeError(f"could not download a matching copy of {dst.name}")


def fetch_source(root, name):
    rel = name.removeprefix("official/")
    urls = [f"https://raw.githubusercontent.com/facebookresearch/sam2/{COMMIT}/{rel}",
            f"https://cdn.jsdelivr.net/gh/facebookresearch/sam2@{COMMIT}/{rel}",
            # Main is accepted only for individually hash-pinned identical blobs.
            f"https://raw.githubusercontent.com/facebookresearch/sam2/main/{rel}"]
    fetch(root/name, urls, FILES[name])


def package(root, name):
    files = [key for key in FILES if key.startswith(("pkgs/"+name+"/", "pkgs/"+name+"-"))]
    missing = [key for key in files if not valid(root/key, FILES[key])]
    if not missing:
        return
    url, digest = PACKAGES[name]
    with tempfile.TemporaryDirectory(dir=root) as td:
        path = Path(td)/url.split("/")[-1]
        fetch(path, [url,url], digest, 90)
        with (tarfile.open(path) if name=="iopath" else zipfile.ZipFile(path)) as pkg:
            for key in missing:
                rel = key.removeprefix("pkgs/")
                if name=="iopath":
                    member = "LICENSE" if rel.endswith("/LICENSE") else rel
                    data = pkg.extractfile("iopath-0.1.10/"+member).read()
                else:
                    data = pkg.read(rel)
                if hashlib.sha256(data).hexdigest()!=FILES[key]:
                    raise ValueError("package member mismatch: "+key)
                dst = root/key
                dst.parent.mkdir(parents=True,exist_ok=True)
                with dst.open("xb") as handle:
                    handle.write(data)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    default = Path.home() / ".cache/GaussianNeurons/sam"
    cli.add_argument("--root", type=Path, default=Path(os.getenv("GSN7_SAM_HOME", default)))
    cli.add_argument("--verify-only", action="store_true", help="never download any files")
    args = cli.parse_args()
    root = args.root.expanduser().resolve()
    entries = {MODEL: MODEL_SHA, **FILES}
    missing = []
    for key,digest in entries.items():
        if not (root/key).resolve().is_relative_to(root):
            raise ValueError("unsafe directory for "+key)
        if not valid(root/key,digest):
            missing.append(key)
    if missing and args.verify_only:
        raise FileNotFoundError("missing: "+", ".join(missing))
    if missing:
        root.mkdir(exist_ok=True,parents=True)
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
            jobs = []
            if MODEL in missing:
                jobs.append(pool.submit(fetch, root/MODEL, [WEIGHTS]*2, MODEL_SHA, 1200))
            jobs.extend(pool.submit(package, root, name) for name in PACKAGES)
            jobs.extend(pool.submit(fetch_source, root, key) for key in missing if key.startswith("official/"))
            for job in jobs:
                job.result()
        for key in missing:
            if not valid(root/key,entries[key]):
                raise FileNotFoundError(key)
    print("verified",len(entries),"files under",root,"including",MODEL,MODEL_SHA)


if __name__=="__main__":
    main()
