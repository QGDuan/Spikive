#!/usr/bin/env python3
"""Verify a source checkout without touching deployment, datasets or the network."""
from pathlib import Path
import csv, hashlib, json, re, statistics, subprocess, sys
from urllib.parse import unquote

ROOT=Path(__file__).resolve().parents[1]
DOC=ROOT/'docs'
def check(v,ctx):
    if not v:raise ValueError(str(ctx))
def rows(name):
    with (DOC/'results'/name).open(encoding='utf-8') as stream:
        return list(csv.DictReader(stream))

def main():
    subprocess.run([sys.executable,'-B',str(ROOT/'tools/export_history.py')],cwd=ROOT,check=True)
    reviewed=set()
    for line in (ROOT/'tools/direct.sha256').read_text().splitlines():
        sig,p=line.split('  ',1)
        src=ROOT/p
        check(src.resolve()==src and ROOT in src.parents and src.is_file() and p not in reviewed,p)
        check(hashlib.sha256(src.read_bytes()).hexdigest()==sig,p)
        if src.suffix=='.py':compile(src.read_text(),str(src),'exec')
        reviewed.add(p)
    registry=json.loads((ROOT/'versions/models.json').read_text())
    versions=registry['versions']
    ids=[x['name'] for x in versions]
    check(ids==['V0.0','V0.1','V0.0-WB','V0.1M'] and registry['default']==ids[0],ids)
    web=ROOT/'outputs'/registry['release']/'ray'
    runtime=(web/'worker29.js').read_text()
    ui=(web/'plans30.js').read_text()
    for v in versions:
        check(v['family'] in ids[:2] and v['main']==(v['name']==v['family']),v)
        check("'%s':{id:'%s'"%(v['decoder'],v['name']) in ui,v)
        check(('function '+v['runtime']+'(') in runtime,v)
        for path in v['source']:check((ROOT/path).is_file(),path)
    check(not versions[-1]['address'] and not versions[-1]['terminal'],versions[-1])
    check((ROOT/'outputs/spikive-01-direct/code/direct01.js').read_text() in runtime,'direct worker drift')
    tests=0
    for doc in [ROOT/'README.md', ROOT/'versions/README.md',ROOT/'fhgs/README.md',*DOC.glob('*.md')]:
        for ref in re.findall(r'\]\(([^)]+)\)',doc.read_text()):
            if ref.startswith(('https://','http://','#')):continue
            name=unquote(ref.split('#')[0])
            target=(doc.parent/name).resolve()
            check(ROOT in target.parents and target.exists(),(doc,name))
            tests+=1
    scene=rows('scenes_pct.csv')
    check(len(scene)==len({v['scene'] for v in scene})==28 and len({v['physical'] for v in scene})==19,'scene count')
    check(sum(int(r['clicks']) for r in scene)==465 and sum(int(r['views']) for r in scene)==781,'observation count')
    summary={(r['mode'],r['subset'],r['metric']):r for r in rows('scores_pct.csv')}
    metrics=[('source','all','iou'),('cross','all','iou'),('cross','original','iou'),('cross','extended','iou'),
             ('cross','large','recall'),('cross','small','iou'),('cross','cap','iou')]
    landing=(ROOT/'README.md').read_text()
    for k in ids:
        v=statistics.mean(float(x[k]) for x in scene)
        check(abs(v-float(summary[metrics[1]][k]))<1e-6,k)
        line='| '+k+' | '+' | '.join(f'{float(summary[q][k]):.2f}' for q in metrics)+' |'
        check(line in landing.replace('**',''),line)
        print(k,'cross-view mIoU',round(v,4))
    for r in rows('paired_pp.csv'):
        key=(r['mode'],r['subset'],r['metric'])
        if key not in summary:continue
        z=summary[key]
        check(abs(float(z[r['arm']])-float(z[r['baseline']])-float(r['delta_pp']))<1e-6,r)
    public=json.loads((DOC/'results/audit.json').read_text())
    check(public['browser']['versions']==ids and public['browser']['membership']==116 and public['browser']['pass'],'browser')
    check(public['non_seed']==sum(public[k] for k in ['first','local_same','local_cross']),'spike totals')
    print('Verified',len(reviewed),'current files and',tests,'local doc links.')
if __name__=='__main__':main()
