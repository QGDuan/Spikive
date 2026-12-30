"""Train the active source branch using the same data and regularization as the comparison."""
import sys, json, argparse
from pathlib import Path
root = Path(__file__).resolve().parent
sys.path.insert(0, str(root / 'outputs/spikive-w14-budget/code'))
import receiver, fit
spec = json.loads((root/'versions/models.json').read_text())['versions'][0]
key = spec['decoder']
assert key == 'v0.3'
assert receiver.flags(key) == dict(joint=spec['joint'], mlp=spec['mlp'], context=spec['attention'], mask=False)
if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('scenes', nargs='*')
    args = ap.parse_args()
    names = args.scenes or receiver.keys()
    if any(s not in receiver.keys() for s in names):
        ap.error('Unknown reconstruction')
    receiver.th.set_num_threads(1)
    for scene in names:
        fit.fit(scene, versions=(key,))
