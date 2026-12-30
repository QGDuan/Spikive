#!/usr/bin/env python3
"""Reproduce the reviewed history from a separate source archive, or verify a checkout.

No file discovery. The manifest lists approved relative paths and hashes of their
portable, UTF-8 forms. New files and changed contents require separate review.
The original source archive, data, generated manifests and vendor code are external.
"""
from __future__ import annotations

import argparse
import ast
import base64
import hashlib
import os
from pathlib import Path
import re

LIST = Path(__file__).with_name("history.sha256")
REPO = LIST.resolve().parents[1]
SUFFIXES = {".c", ".cc", ".cpp", ".cu", ".cuh", ".h", ".hpp", ".py", ".js", ".cjs",
            ".mjs", ".css", ".html", ".sh", ".service"}
GENERATED = {"colors29.js", "heads18.js", "graph18.js", "optics31.js",
             "joint01.js", "views31.js", "w10wasm.js"}
VEC_SHA = "ab981076e9a05702035eeb17b610dfca10487c9e5322175bc858dd78622b1745"
USER_DIR = r"/(?:home|Users)/[\w.-]+"
MOUNT = r"/media/[\w.-]+/dataset"
DATA = MOUNT + r"/Spikive"
WORK = USER_DIR + r"/Documents/[\w.-]+/\d{4}-\d{2}-\d{2}/[\w.-]+"
PROJECT = USER_DIR + r"/Project/GaussianNeurons"
ENV_PY = r"anaconda3/envs/[\w.-]+/bin/python(?:3)?"
VEC = re.compile(r"""const vector12Bytes='([A-Za-z0-9+/=]+)';""")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def header(text, insert, python=False):
    """Preserve interpreter lines, module docstrings and future directives."""
    lines = text.splitlines(keepends=True)
    pos = int(text.startswith("#!"))
    if python:
        for i, node in enumerate(ast.parse(text).body):
            if ((i == 0 and isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant)
                 and isinstance(node.value.value, str))
                    or (isinstance(node, ast.ImportFrom) and node.module == "__future__")):
                pos = node.end_lineno
            else:
                break
    elif pos < len(lines) and lines[pos].strip() in ("'use strict';", '"use strict";'):
        pos += 1
    return "".join(lines[:pos]) + insert + "\n" + "".join(lines[pos:])


def sanitize(rel, text):
    """Translate local paths and remove optional baked scene statistics."""
    p = Path(rel)
    suffix = p.suffix.lower()
    root = "/".join(".." for _ in p.parent.parts) or "."
    text = re.sub(r"(?m)^([ \t]*const frozen14=)\{[^\n]*\};[ \t]*$", r"\g<1>{};", text)
    if suffix == ".service":
        return re.sub(WORK, "%h/Spikive", text)
    if suffix in {".cjs", ".mjs", ".js"}:
        text = re.sub(r"""require\(require\.resolve\(['"]playwright['"],\s*\{paths:\[[^\n]*?\]\}\)\)""",
                      "require('playwright')", text)
        text = re.sub(r"['\"]" + USER_DIR + r"/\.cache/[^'\"]+/node_modules/playwright['\"]",
                      "'playwright'", text)
        text = re.sub(r"['\"]" + USER_DIR + "/" + ENV_PY + r"['\"]", "'python3'", text)
        text = re.sub(r"""(?:path|P)\.join\((?:os|require\(['"]os['"]\))\.homedir\(\),\s*['"]"""
                      + ENV_PY + r"""['"]\)""", "(process.env.PYTHON||'python3')", text)
        for path, name in ((DATA, "_spData"), (WORK, "_spRoot"), (PROJECT, "_spProject")):
            text = re.sub(r"""['"]""" + path + r"""(/[^'"\n]*)?['"]""",
                          lambda m: "(" + name + ("+" + repr(m[1]) if m[1] else "") + ")", text)
        if re.search(r"\b_sp(?:Data|Root|Project)\b", text):
            prefix = ("const _spRoot = process.env.SPIKIVE_ROOT || "
                      f"require('node:path').resolve(__dirname,{root!r});")
            if "_spData" in text:
                prefix += "\nconst _spData = process.env.SPIKIVE_DATA || _spRoot + '/data';"
            if "_spProject" in text:
                prefix += "\nconst _spProject = process.env.SPIKIVE_PROJECT || _spRoot + '/fhgs';"
            if "const _spRoot =" not in text:
                text = header(text, prefix)
    if suffix == ".py":
        for path, name in ((DATA, "_sp_data"), (WORK, "_sp_root"), (PROJECT, "_sp_project")):
            text = re.sub(r"""(?<!\w)([fF]['"])""" + path + r"""(?=/|['"])""",
                          lambda m: m[1] + "{" + name + "}", text)
            text = re.sub(r"""(?<![\w])['"]""" + path + r"""(/[^'"\n]*)?['"]""",
                          lambda m: "(" + name + (" + " + repr(m[1]) if m[1] else "") + ")", text)
        text = re.sub(r"""Path\.home\(\)\s*/\s*['"]Project/GaussianNeurons(/[^'"\n]+)?['"]""",
                      lambda m: "(Path(_sp_project) / " + repr(m[1][1:]) + ")" if m[1] else "Path(_sp_project)", text)
        text = re.sub(r"""['"]~/Project/GaussianNeurons['"]""", "_sp_project", text)
        text = re.sub(r"""Path\.home\(\)\s*/\s*['"]Project['"]\s*/\s*['"]GaussianNeurons['"]""",
                      "Path(_sp_project)", text)
        text = re.sub(r"""Path\.home\(\)\s*/\s*['"]""" + ENV_PY + r"""['"]""",
                      "Path(_sp_python)", text)
        if re.search(r"\b_sp_(?:data|root|project|python)\b", text) and "import os as _sp_os" not in text:
            prefix = ("import os as _sp_os\nfrom pathlib import Path as _sp_Path\n"
                      f"_sp_root = _sp_os.getenv('SPIKIVE_ROOT', str(_sp_Path(__file__).resolve().parents[{len(p.parent.parts)}]))")
            if "_sp_data" in text:
                prefix += "\n_sp_data = _sp_os.getenv('SPIKIVE_DATA', _sp_root + '/data')"
            if "_sp_project" in text:
                prefix += "\n_sp_project = _sp_os.getenv('SPIKIVE_PROJECT', _sp_root + '/fhgs')"
            if "_sp_python" in text:
                prefix += "\nimport sys as _sp_sys\n_sp_python = _sp_os.getenv('PYTHON', _sp_sys.executable)"
            text = header(text, prefix, python=True)
    if suffix == ".sh":
        text = re.sub(DATA, "$SPIKIVE_DATA", text)
        text = re.sub(WORK, "$SPIKIVE_ROOT", text)
        text = re.sub(r"(?:\$HOME|~)/Project/GaussianNeurons", "$SPIKIVE_PROJECT", text)
        text = re.sub(r"\$HOME/" + ENV_PY, "$PYTHON", text)
        text = re.sub(r"\$HOME/anaconda3/envs/[\w.-]+/bin:\$PATH", "$PATH", text)
        if re.search(r"\$(SPIKIVE_\w+|PYTHON)\b", text) and "export SPIKIVE_ROOT=" not in text:
            prefix = ('export SPIKIVE_ROOT="${SPIKIVE_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/'
                      + root + '" && pwd)}"\n'
                      'export SPIKIVE_PROJECT="${SPIKIVE_PROJECT:-$SPIKIVE_ROOT/fhgs}"\n'
                      'export SPIKIVE_DATA="${SPIKIVE_DATA:-$SPIKIVE_ROOT/data}"\n'
                      'export PYTHON="${PYTHON:-python3}"')
            text = header(text, prefix)
    return text


def validate(rel, text):
    """Fail closed on unreviewed runtime payloads and non-portable local references."""
    p = Path(rel)
    if (p.is_absolute() or ".." in p.parts or p.suffix.lower() not in SUFFIXES or
            any(k.startswith(".") or k.lower() in {"node_modules", "vendor", "third_party", "libs"}
                for k in p.parts) or p.name in GENERATED or p.name.startswith("boot")):
        raise ValueError(f"Excluded file: {p}")
    if len(text.encode()) > 160_000 or "\0" in text:
        raise ValueError(f"Not a small UTF-8 source file: {p}")
    for pattern, label in (
        (USER_DIR + "|" + MOUNT + r"|/media/[\w.-]+/|[A-Z]:\\Users\\", "local path"),
        (r"(?i)\.chatgpt\.site|\.(?:codex|openai)/|codex-(?:runtimes|primary)|/run/user/\d", "local tools"),
        (r"(?i)-----BEGIN .*PRIVATE KEY|(?:api[_-]?key|access[_-]?token|password|secret)\s*[:=]\s*['\"][^'\"]+", "credential"),
        (r"(?i)[\w.+-]+@[\w.-]+\.(?:com|cn|org|edu|fr|net|io|gov|de|us)\b", "contact"),
        (r"(?i)(?:data:(?:image|audio|application)/[^,]{0,120};base64,|const frozen14=\{[^}])", "scene material"),
        (r"(?i)\b(?:spdx-license-identifier|copyright|all rights reserved|licensed under)\b", "license review"),
    ):
        if re.search(pattern, text):
            raise ValueError(f"{label}: {p}")
    for vector in VEC.finditer(text):
        if sha(base64.b64decode(vector[1], validate=True)) != VEC_SHA:
            raise ValueError(f"Unreviewed vector kernel: {p}")
    if re.search(r"[a-zA-Z0-9+/]{180}", VEC.sub("", text)):
        raise ValueError(f"Embedded payload: {p}")
    if p.suffix == ".py":
        compile(text, str(p), "exec", dont_inherit=True)


def approved_files():
    seen = set()
    for line in LIST.read_text(encoding="utf-8").splitlines():
        checksum, rel = line.split("  ", 1)
        p = Path(rel)
        if (not re.fullmatch(r"[0-9a-f]{64}", checksum) or p in seen or p.as_posix() != rel or
                p.parts[0] not in {"outputs", "local-gsn"} or ".." in p.parts or
                p.parts[1] in {"spikive-01-direct", "gsn-v01-direct-release"}):
            raise ValueError(f"Unexpected path or checksum in the history manifest: {rel}")
        seen.add(p)
        yield p, checksum


def checked_path(root, p):
    path = root / p
    if path.resolve() != path or path.is_symlink():
        raise ValueError(f"Symlink or unexpected location: {p}")
    return path


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", type=Path, help="Read an original workspace and reproduce approved files")
    ap.add_argument("--output", type=Path, default=REPO, help="Checkout to verify or populate")
    args = ap.parse_args()
    dest = args.output.resolve()
    src = args.source.resolve() if args.source else None
    if src is not None and (src == dest or src in dest.parents or dest in src.parents):
        ap.error("The source and output directories must be separate.")
    pending = []
    count = 0
    for p, expected in approved_files():
        path = checked_path(dest, p)
        if src is not None:
            text = sanitize(p, checked_path(src, p).read_text(encoding="utf-8"))
        else:
            text = path.read_text(encoding="utf-8")
        validate(p, text)
        data = text.encode()
        if sha(data) != expected:
            raise ValueError(f"Content does not match the reviewed manifest: {p}")
        if path.exists():
            if sha(path.read_bytes()) != expected:
                raise ValueError(f"Will not overwrite differing checkout contents: {p}")
        else:
            pending.append((path, data))
        count += 1
    for path, content in pending:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as stream:
            stream.write(content)
        if path.suffix == ".sh":
            path.chmod(0o755)
    print(f"Verified {count} approved sources. Created {len(pending)} files.")


if __name__ == "__main__":
    main()

