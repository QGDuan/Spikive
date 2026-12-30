"""Unpack only the distributable plugin and run the prepared COLMAP CLI."""
from stage5 import OUT,TMP
from pathlib import Path
import csv,json,zipfile,subprocess,sys,tempfile,os
import numpy as np
run=OUT.parents[1]/'work/interactive'
with tempfile.TemporaryDirectory(dir=TMP) as tmp:
    t=Path(tmp)
    with zipfile.ZipFile(OUT/'FHGS-online-addon.zip') as z:
        assert z.testzip()is None;z.extractall(t)
    views=json.loads((OUT.parent/'gsn-lab/tokens/manifest.json').read_text())['horse']['views']
    d={'workspace':str(run/'scenes/horse/scene'),'grids':'teachers',
       'teacher_stems':[f'{v:04d}' for v in views],'withheld':['0068','0073']}
    (t/'input.json').write_text(json.dumps(d))
    (t/'teachers').mkdir()
    for v in views:(t/'teachers'/f'grid{v:04d}.npz').symlink_to(run/f'lab/horse/grid{v}.npz')
    env=dict(os.environ);env.pop('PYTHONPATH',None);env['OMP_WAIT_POLICY']='PASSIVE'
    subprocess.run([sys.executable,'-u','-m','fhgs_online','input.json','--out','test','--project',str(run/'corrected'),
        '--steps','620','--period','200','--probes','64','--threads','4','--keyframes','--geometry','--conditional','--opacity-only'],
        cwd=t,env=env,check=True)
    f=t/'test'
    m=json.loads((f/'training.json').read_text());rows=list(csv.DictReader((f/'learn_scene.csv').open()))
    assert m['size_pruning'] is False
    assert m['online']['exact_inheritance']and m['geometry']['events']==1 and m['support']['frames']==620
    assert [int(r['step']) for r in rows]==[200,400,600,620] and {int(r['probe_threads']) for r in rows}=={4}
    assert set(m['cameras']['counts']).isdisjoint(d['withheld'])
    assert (f/'online.bin').stat().st_size==m['online']['n']*3 and (f/'gs_model/gs_620.ply').is_file()
    m.update(records=rows,extension=json.loads((f/'run.json').read_text())['extension'])
    (OUT/'metrics/entry_smoke.json').write_text(json.dumps(m,indent=2))
    print('validated',m['online']['n'],m['probe_threads'])
