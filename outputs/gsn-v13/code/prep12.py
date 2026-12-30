"""Recreate the benchmark from frozen pixel coordinates and V12 geometry.
The comparison uses old pixel positions, never an old response or old seed.
"""
import csv, json, subprocess
from pathlib import Path
root=Path(__file__).resolve().parents[1]
coords={sc:[] for sc in ('scan24','scan97','bonsai','truck','room','lounge','garden','horse')}
with (root/'metrics/replay12_pixels.csv').open(encoding='utf-8-sig') as stream:
    rows=csv.DictReader(stream)
    assert rows.fieldnames==['scene','src','x','y']
    for row in rows:
        coords[row['scene']].append([int(row[key]) for key in ('src','x','y')])
assert all(coords.values()) and sum(map(len,coords.values()))==402
subprocess.run(['node',root/'code/web12.cjs'],input=json.dumps(coords),text=True,check=True)
