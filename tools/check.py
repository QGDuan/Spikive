#!/usr/bin/env python3
"""Check one source branch with only Python 3 and Node.js. No scene files required."""
import csv
import hashlib
import json
import re
import statistics
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def rows(name):
    with (ROOT/'results'/name).open(encoding='utf-8') as f:
        return list(csv.DictReader(f))


def check(ok, what):
    if not ok:
        raise ValueError(what)


def main():
    reg = json.loads((ROOT/'versions/models.json').read_text())
    spec, = reg['versions']
    name = spec['name']
    check(name == reg['default'] == 'V0.1', name)
    check(spec['decoder'] == 'v0.1' and reg['teacher'] == 'SAM2', 'decoder binding')
    check(json.loads(subprocess.check_output(['node', 'model.cjs'], cwd=ROOT)) == spec, 'CLI binding')
    for path in spec['source']:
        src = ROOT/path
        check(src.is_file(), src)
        if path.endswith('.py'):
            compile(src.read_text(), path, 'exec')
        else:
            subprocess.run(['node', '--check', path], cwd=ROOT, check=True)
    if 'fit' in spec:
        code = ROOT/'outputs/spikive-0/code'
        arm = spec['fit']
        check(f"assert variant == '{arm}'" in (code/'joint.py').read_text(), 'joint')
        check(f"assert branch == '{arm}'" in (code/'observe.py').read_text(), 'observe')
        check(f"assert.equal(arm,'{arm}')" in (code/'traces.cjs').read_text(), 'trace')
        check(arm == 'U', arm)
    ray = ROOT/'outputs'/reg['release']/'ray'
    check("params.get('mode')||'v0.1'" in (ray/'play29.js').read_text(), 'browser default')
    check(hashlib.sha256((ray/'worker29.js').read_bytes()).hexdigest() == '8078701b9d1cd137da369875fc6d911da5fbf229920462dce904183459216f28',
          'worker changed since the four-version release')
    for path in ('model.cjs', 'tools/replay.cjs', ray/'play29.js', ray/'worker29.js'):
        subprocess.run(['node', '--check', path], cwd=ROOT, check=True)
    for name_, digest in re.findall(r'([\w.-]+\.(?:js|css))\?v=([0-9a-f]+)', (ray/'index.html').read_text()):
        f = ray/name_
        if f.exists():
            check(hashlib.sha256(f.read_bytes()).hexdigest().startswith(digest), f)
    scores = rows('scores_pct.csv')
    scenes = rows('scenes_pct.csv')
    check(len(scenes) == len({r['scene'] for r in scenes}) == 28, 'scene count')
    check(len({r['physical'] for r in scenes}) == 19, 'physical sources')
    check(set(scenes[0]) == {'scene', 'physical', 'clicks', 'views', name}, 'scene columns')
    check(set(scores[0]) == {'mode', 'subset', 'metric', 'clicks', 'views', name}, 'score columns')
    check({r['arm'] for r in rows('latency_ms.csv')} == {name}, 'latency binding')
    iou, = [r for r in scores if (r['mode'], r['subset'], r['metric']) == ('cross', 'all', 'iou')]
    for k, expected in (('clicks', 465), ('views', 781)):
        check(sum(int(row[k]) for row in scenes) == int(iou[k]) == expected, k)
    value = statistics.mean(float(row[name]) for row in scenes)
    check(abs(value - float(iou[name])) < 1e-6, 'scene-mean IoU')
    readme = (ROOT/'README.md').read_text()
    check(f'{value:.2f}%' in readme, 'README score')
    for link in re.findall(r'\]\(([^)]+)\)', readme):
        if not link.startswith('https://'):
            check((ROOT/link).exists(), link)
    print(f'{name} / {spec["decoder"]} / {len(scenes)} reconstructions / mIoU {value:.4f}%')


if __name__ == '__main__':
    main()
