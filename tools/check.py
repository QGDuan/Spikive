"""Check the selected decoder and the matched metrics without importing scene data."""
from pathlib import Path
import ast
import json
import subprocess
import sys

base = Path(__file__).resolve().parents[1]
app = base / 'outputs/spikive-w14-budget'
spec = json.loads((base / 'versions/models.json').read_text())
model, = spec['versions']
assert model['name'] == spec['default'] == model['decoder'].upper()
assert model['inputs'] == ['w14','clean'] and model['rounds'] == ['matched']
assert model['joint'] and not model['mask_in_joint_loss']
assert model['mlp'] == (model['decoder'] in ('v0.2','v0.3'))
assert model['attention'] == (model['decoder'] == 'v0.3')
assert model == json.loads(subprocess.check_output(['node', 'model.cjs'], cwd=base))
for path in [base/'train.py', *app.glob('*.py'), *(app/'code').glob('*.py')]:
    ast.parse(path.read_text(),filename=str(path))
web = base / 'outputs' / spec['release'] / 'ray'
for path in [base/'model.cjs',base/'tools/replay.cjs',*web.glob('*.js'),*app.glob('*.cjs')]:
    subprocess.run(['node','--check',path],cwd=base,check=True)
assert 'iterations02' not in (web/'index.html').read_text()
assert (app/'code/receiver.js').read_text().strip() in (web/'worker29.js').read_text()
subprocess.run([sys.executable,'-B','tools/check_w14_budget.py'],cwd=base,check=True)
subprocess.run(['node','--test','tests/budget.test.cjs'],cwd=base,check=True)
print(model['name'], 'matched W14 schedule, two input graphs, source checks passed')
