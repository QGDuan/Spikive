"""Cross-check independently generated evidence for all 8 x 5 release branches.
This check requires CSVs and archived metadata only. r10_verify.py performs
physical reconstruction, file reads and per-field digests.
"""
from pathlib import Path
import sys,json,hashlib
import numpy as np
from r10_pack import ROOT,V9,STORE,base,SCENES,ARMS
from r10_metrics import HISTORY,KEYS
METRICS=ROOT/'metrics'
def get(name,n=None):
    rows=base.read_csv(METRICS/f'r10_{name}.csv')
    if n is not None:assert len(rows)==n,(name,len(rows),n)
    return rows
def index(rows,*keys):
    table={tuple(q[k]for k in keys):q for q in rows}
    assert len(rows)==len(table)
    return table
def one(rows,k):
    v={q[k]for q in rows}; assert len(v)==1
    return v.pop()
def proof():
    cameras=get('camera_check',8);history=get('audit',8)
    assert all(int(q['exact'])==1 for q in history)
    assert sum(int(q['seen_held'])for q in history)==41
    assert sum(int(q['held'])for q in history)==43
    assert sum(int(q['cold_held'])for q in history)==49
    assert sum(int(q['cold_train'])for q in history)==230
    assert sum(int(q['n'])for q in cameras)==281
    for q in cameras:assert q['duplicates']==q['cold_duplicates']=='0'
    assert all(r['match']=='1'for k in ARMS[1:]for role,count in [('extract',120),('eval',18)]for r in get(f'{role}_{k}',count*(2 if k.startswith('sam')else 1)))
    frozen=index(base.read_csv(V9/'metrics/render9_fields.csv'),'scene','teacher')
    evidence=index(get('evidence',48),'scene','method')
    snapshots=index(get('readback',88),'scene','method')
    assert sum(int(x['readback'])for x in snapshots.values())==40
    final=index(get('independent',32),'scene','teacher')
    effects=index(get('causal',40),'scene','teacher')
    views=get('views',43*len(HISTORY))
    check=index(views,'scene','method','view')
    for q in views:assert all(np.isfinite(float(q[k]))for k in KEYS)
    assert sum(float(r['prior_diff'])>=0 for r in views)==516
    release=[]
    for s in SCENES:
        parent=snapshots[s,'warm']
        probe=[effects[s,k]for k in ('blank',*ARMS[1:])]
        for k in ['view','rgb_step','rgb_adam']:one(probe,k)
        assert len({q['protected']for q in probe})==5
        assert probe[0]['changed']==probe[0]['protected_changed']=='0'
        assert probe[0]['step']==probe[0]['rgb_step']
        shared=[]
        for name in ARMS:
            key='safe_'+name
            item=snapshots[s,key]
            step=evidence[s,name]
            assert item['readback']=='1'and item['n']==parent['n']and step['steps']=='1200'
            assert item['feature_sha']==step['feature_sha']==snapshots[s,name]['feature_sha']
            assert step['parent_sha']==parent['sha']and step['ply_sha']==snapshots[s,name]['sha']
            assert step['order_sha']==evidence[s,'rgb']['order_sha']
            assert int(float(step['adverse']))==0
            z=json.loads((STORE/s/f'{name}.json').read_text())
            assert z['parent_sha']==parent['sha']
            assert not set(z['held'])&set(z['train'])
            src=STORE/s/f'{name}.zst'
            assert src.stat().st_size==z['bytes']
            for v in z['held']:
                m=check[s,key,str(v)]
                assert m['ply_sha']==item['sha']and m['feature_sha']==item['feature_sha']
            entry=dict(scene=s,method=key,n=int(item['n']),ply_sha=item['sha'],feature_sha=item['feature_sha'],file_bytes=int(item['file_bytes']),warm_sha=parent['sha'],train=len(z['train']),held=len(z['held']),semantic_steps=int(step['semantic_steps']))
            if name!='rgb':
                assert len(z['semantic'])==15 and set(z['semantic'])<=set(z['train'])
                proof=final[s,name];effect=effects[s,name];shared.append(proof)
                assert effect['frozen']==item['feature_sha']==proof['feature_sha']==frozen[s,name]['bank']
                assert item['sha']==proof['ply_sha']
                for k in ['changed_first61_rows','changed_geometry_rows','changed_xyz_rows','changed_alpha_rows','changed_scale_rows','changed_rot_rows','changed_dc_rows','changed_semantic_rows']:
                    assert int(proof[k])>0
                assert proof['changed_old_snn_rows']==proof['changed_sh_rows']=='0'
                assert int(effect['changed'])>=int(effect['protected_changed'])>0 and int(effect['adverse'])==0
                assert int(effect['view'])in z['semantic']
                assert int(step['semantic_steps'])>0 and float(step['active'])>=float(step['used'])>0
            else:assert not z['semantic']
            release.append(entry)
        for col in ('feature_sha','geometry_sha','c0_61_sha','xyz_sha','ply_sha'):
            assert len({r[col]for r in shared})==4
    assert len({r['ply_sha']for r in release})==40
    assert sum(q['train']for q in release if q['method']=='safe_rgb')==238
    t=get('transport_views',144)
    for r in t:assert r['sha']==frozen[r['scene'],r['teacher']]['bank']
    for split,train,held in [('continuation',238,43),('cold',230,49)]:
        rows=[q for q in get('ablate_summary',28)if q['protocol']==split]
        assert len(rows)==14
        assert all(int(r['n'])==(train if r['split']=='train'else held)for r in rows)
    assert len(get('ablate_views'))==3*(230+238)+11*(43+49)
    cold=get('cold_views',49*6)
    for q in get('cold_readback',16):
        group=[r for r in cold if r['scene']==q['scene']and r['step']==q['stage']]
        assert one(group,'ply_sha')==q['ply_sha']and one(group,'feature_sha')==q['features']
    assert all((ROOT/q['file']).exists()for q in get('comparison',16))
    if '--check-export'in sys.argv:
        exported=index(base.read_csv(ROOT/'ply/index.csv'),'scene','teacher')
        assert set(exported)==set(final)
        for (scene,teacher),q in exported.items():
            original=final[scene,teacher]
            assert original['ply_sha']==q['ply_sha']and original['feature_sha']==q['feature_sha']
            # The standalone PLY manifest groups all 61 non-teacher columns.
            # The independent diagnostic also separately hashes only xyz/shape/opacity.
            assert original['c0_61_sha']==q['geometry_sha']
            path=ROOT/'ply'/scene/(teacher+'.ply')
            assert path.stat().st_size==int(q['bytes'])==int(original['bytes'])
            digest=hashlib.sha256()
            with path.open('rb')as f:
                for data in iter(lambda:f.read(4*2**20),b''):digest.update(data)
            assert digest.hexdigest()==original['ply_sha']
        print('OK',len(exported),'standalone PLYs independently read and matched')
    base.write_csv(METRICS/'r10_release.csv',release)
    print('OK',len(release),'releases',len(final),'teacher branches',len(views),'continuation',len(cold),'cold views')
if __name__=='__main__':proof()
