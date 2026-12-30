"""Pack paired V6/V7/V8 evaluation masks for the static V8 study.

Run with --preview during experiments. No fake or partially aggregated scores.
The web client needs a sibling v5/photos folder, as in the deployed tree.
"""
from __future__ import annotations
import argparse
import base64
from collections import defaultdict
import csv
import json
import io
import math
from pathlib import Path
import re
import zlib

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
V6 = ROOT.parent / 'gsn-joint'
V7 = ROOT.parent / 'gsn-features'
WEB = ROOT / 'web'
SCENES = ('scan97','truck','bonsai','scan24','horse','garden','room','lounge')
GROUPS = {
    'all':'常规中心','small':'小物体','large':'大物体','five':'五点稳定性',
    'B':'跨相机','reverse':'反向点击','plate':'前车牌','handle':'红色手柄',
    'scan24':'scan24 · 窗','scan97':'scan97 · 上罐','scan97_clean':'上罐 · 去掉 14',
    'small_B':'小物体 · 跨相机','large_B':'大物体 · 跨相机','large_reverse':'大物体 · 反向点击',
    'large_five':'大物体 · 五点','small_five':'小物体 · 五点','horse_large':'horse · 大物体',
    'garden_large':'garden · 大物体','plate_five':'车牌 · 五点','handle_five':'手柄 · 五点',
    'plate_B':'车牌 · 跨相机','handle_B':'手柄 · 跨相机','scan97_14':'上罐 · 相机 14',
    'scan24_A':'窗户 · 点击相机','scan24_B':'窗户 · 跨相机',
    'centers':'全部中心投影','all_queries':'全部点击','all_projections':'全部投影',
    'in':'室内','out':'室外',**{s:s for s in SCENES if not s.startswith('scan')},
}
TARGET_ORDER = {'truck':7, 'bonsai':0, 'scan97':0, 'scan24':0,'horse':3,'garden':4,'lounge':0,'room':0}
PRESETS = {'sam1_full':'SAM 1','sam2_full':'SAM 2.1','dinov3_full':'DINOv3','radio_full':'C-RADIOv3'}
# tag -> (display name, teacher, candidate role, receiver role, section)
TEACHERS={'live':'现网特征','sam1':'SAM 1','sam2':'SAM 2.1','dinov3':'DINOv3','radio':'C-RADIOv3'}
MODES={'base':'原门重放','sel':'只学选择','stop':'只学停止','split':'分开学习','native':'独立图与字典'}
V8 = {teacher+'_'+mode:(name+' · '+label,name,
                      '重学' if mode in ('sel','split','native') else '沿用',
                      '重学' if mode in ('stop','split','native') else '沿用',
                      'V8 独立构建' if mode=='native' else 'V8 受控消融')
      for teacher,name in TEACHERS.items() for mode,label in MODES.items()
      if mode!='native' or teacher!='live'}
for teacher,label in TEACHERS.items():
    if teacher=='live':continue
    V8[teacher+'_refine']=(label+' · 改进预处理',label,'重学','重学','V8 预处理')
    V8[teacher+'_refine_native']=(label+' · 改进预处理与独立图',label,'重学','重学','V8 预处理')
    for suffix,name in [('base','解析选择与投票'),('sel','只学选择'),('stop','只学停止'),('split','分开学习')]:
        key=teacher+('_native' if suffix=='split' else '_native_'+suffix)
        V8[key]=(label+' · 独立图 · '+name,label,'重学' if suffix in ('sel','split') else '解析',
                 '重学' if suffix in ('stop','split') else '投票','V8 独立构建')
for teacher,label in TEACHERS.items():
    for native in (False,True):
        if native and teacher=='live':continue
        key=teacher+('_native' if native else '')
        for variant,desc in [('visible','几何共视'),('learned','仅门判断')]:
            name=label+(' · 独立图' if native else '')+' · '+desc
            V8[key+'_'+variant]=(name,label,'重学','重学','V8 停止诊断')
    if teacher in ('sam1','sam2'):
        V8[teacher+'_prompt']=(label+' · 网格点提示',label,'重学','重学','V8 提示字典')
for teacher in ('live','sam1','sam2','dinov3','radio'):
    label=TEACHERS[teacher]
    for mode,variant in [('anchor','局部先验'),('balanced','秩平衡先验'),('rawstop','局部先验和原始监督')]:
        V8[teacher+'_'+mode]=(label+' · '+variant,label,'局部先验','原始监督' if mode=='rawstop' else '条件监督','V8 局部先验')
for teacher,label in TEACHERS.items():
    V8[teacher+'_cascade']=(label+' · 级联学习',label,'局部先验','条件归属','V8 级联')
PRIMARY = 'live_cascade'
# Final recommended variants may be added to this fixed table after validation.
PUBLIC = {'base':'基线','cascade':'级联学习','sel':'只学选择','stop':'只学停止','split':'分开学习'}
EXTRA = {'native':'独立图','prompt':'点提示字典','refine':'预处理','refine_native':'预处理和独立图'}


def read(p):
    with p.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def grouping(z):
    yield 'all_projections'
    key=z['scene']
    if z['source']=='True':yield 'all_queries'
    if z['direction']=='A' and z['click']=='0':yield 'centers'
    if key=='scan24':yield 'scan24_A' if z['source']=='True' else 'scan24_B'
    if key=='scan97' and z['view']=='14':yield 'scan97_14'
    if z['size']!='dtu':
        if z['direction']=='A':
            if z['source']=='True':yield z['size']+'_five'
            elif z['click']=='0':yield z['size']+'_B'
            flag={('truck','7'):'plate',('bonsai','0'):'handle'}.get((key,z['idx']))
            if flag and z['source']=='True':yield flag+'_five'
            if flag and z['source']=='False' and z['click']=='0':yield flag+'_B'
            if key in ('horse','garden') and z['source']=='True' and z['click']=='0' and z['size']=='large':
                yield key+'_large'
        elif z['source']=='True' and z['size']=='large' and z['click']=='0':yield 'large_reverse'
    if z["size"] == "dtu":
        yield z["scene"]
        if z["scene"]=="scan97" and z["view"]!="14":yield "scan97_clean"
    elif z["direction"]=="A" and z["source"]=="True":
        yield "five"
        if z["click"]=="0":
            yield from ("all",z["size"],z["env"],z["scene"])
            if (z["scene"],z["idx"])==("truck","7"):yield "plate"
            if (z["scene"],z["idx"])==("bonsai","0"):yield "handle"
    elif z["direction"]=="A" and z["click"]=="0":yield "B"
    elif z["source"]=="True" and z["click"]=="0":yield "reverse"


def version7():
    for key,label in PRESETS.items():
        source='radio' if key.startswith('radio') else 'sam2' if key.startswith('sam2') else 'first'
        roles='roles_extra' if key.startswith('radio') else 'roles'
        yield key,source,(label+' · 同时替换',label,label,label,'V7 固定门')
        yield key+'_query',roles,(label+' · 只换候选',label,label,'原版','V7 固定门')
        yield key+'_read',roles,(label+' · 只换接收',label,'原版',label,'V7 固定门')
        yield key+'_fit','dual' if key.startswith(('dino','radio')) else 'refit',(label+' · 同步重学',label,label,label,'V7 重学门')
    yield 'sam_query','dual',('SAM 1 → DINOv3','DINOv3','SAM 1','DINOv3','V7 重学门')
    yield 'dino_query','dual',('DINOv3 → SAM 1','DINOv3','DINOv3','SAM 1','V7 重学门')


def discover(preview):
    methods={'observed':['可见性联合门','原版','原版','原版','V6']}
    paths={'observed':V6/'eval'}
    for tag,folder,labels in version7():
        methods[tag]=list(labels)
        paths[tag]=V7/'eval'/folder
    pending=[]
    candidates=list(V8) or [p.name for p in sorted((ROOT/'eval').glob('*')) if p.is_dir() and not p.name.startswith('.')]
    for tag in candidates:
        if not re.fullmatch(r'[a-zA-Z0-9_.-]+',tag) or tag in paths:raise ValueError(tag)
        p=ROOT/'eval'/tag
        if not all((p/(sc+'.csv')).is_file() for sc in SCENES):
            pending.append(tag)
            continue
        props=V8.get(tag,(tag,'实验中','待标注','待标注','V8'))
        methods[tag]=list(props)
        paths[tag]=p
    if not preview:
        assert V8 and not pending and PRIMARY in V8, ('incomplete labels or data',pending)
    return methods,paths,pending


def uid(r):
    return (r['scene'],int(r['idx']),r['direction'],int(r['click']),int(r['view']))


def query(r):
    return (r['scene'],int(r['idx']),r.get('direction','A'),int(r.get('click','0')))


def load(methods,paths):
    data={}
    for folder in set(paths.values()):
        tags={tag:{} for tag,path in paths.items() if path==folder}
        for sc in SCENES:
            for r in read(folder/f'{sc}.csv'):
                if r['method'] not in tags:continue
                group=tags[r['method']]
                k=uid(r)
                if k in group or r['scene']!=sc:raise ValueError((k,sc,folder))
                group[k]=r
        data.update(tags)
    ref=data['observed']
    assert len(ref)==761 and len(set(query(r) for r in ref.values()))==402
    fixed='name env size seed source x y src gt_px coverage'.split()
    for tag in methods:
        rows=data[tag]
        assert rows.keys()==ref.keys(),(tag,len(rows))
        identity={}
        for k,z in rows.items():
            assert all(z[f]==ref[k][f] for f in fixed),(tag,k)
            token=z['hash'],z['n']
            assert identity.setdefault(query(z),token)==token,(tag,k,'cross-camera ID mismatch')
    return data


def times(data):
    metrics=defaultdict(list)
    registry=defaultdict(list)
    for r in read(ROOT.parent/'gsn-online/metrics/archive_replay_relief.csv'):
        registry[r['scene']].append(r)
    assert sum(map(len,registry.values()))==402
    path=ROOT/'metrics/timing8.csv'
    if not path.exists():return metrics
    for r in read(path):
        m=r['method']
        if m not in data:continue
        orig=registry[r['scene']][int(r['index'])]
        key=query(orig)
        point=(*key,int(orig['src']))
        assert int(r['seed'])==int(orig['seed']),(m,key,'timing seed')
        assert int(r['count'])==int(data[m][point]['n']),(m,key,'timing count')
        assert float(r['ms'])>0 and float(r['cpu_ms'])>=0
        metrics[(m,key)].append(r)
    return metrics


def timing(rows):
    if not rows:return [None,None,None,None,None,None]
    ms=[float(r['ms']) for r in rows]
    cpu=[float(r['cpu_ms']) for r in rows]
    return [round(float(np.median(ms)),6),round(100*sum(cpu)/sum(ms),2),
            round(float(np.percentile(ms,95)),6),round(float(np.mean(ms)),6),*[round(float(np.mean([float(r[key]) for r in rows])),2) if rows[0].get(key) else None for key in ('layers','blocked')]]


def speed(measurements,methods):
    result={}
    for scene in ['all',*SCENES]:
        a={}
        for m in methods:
            values=[r for (tag,q),chunk in measurements.items() if tag==m and
                    (scene=='all' or q[0]==scene) for r in chunk]
            if values:a[m]=[len(values),*timing(values)]
        if a:result[scene]=a
    return result


def validate(groups,latency,methods,preview):
    check=ROOT/'metrics/summary8.csv'
    if check.is_file():
        for r in read(check):
            if r['group'] not in groups or r['method'] not in methods:continue
            result=groups[r['group']]
            assert int(r['n'])==result[1]
            vals=result[2][list(methods).index(r['method'])]
            if r.get('mean_points'):assert abs(vals[12]-float(r['mean_points']))<1.e-4
            assert [int(r['wins']),int(r['losses']),int(r['fp']),int(r['fn'])]==[vals[i] for i in (3,4,10,11)]
            for i,k in enumerate(('iou','precision','recall')):
                assert abs(100*float(r[k])-vals[i])<=1.e-5,(r['group'],r['method'],k)
    elif not preview:
        raise ValueError("Expected summary8.csv for the public build")
    timing_file=ROOT/'metrics/stat8_timing.csv'
    if timing_file.is_file():
        for r in read(timing_file):
            m=r['method']
            scene=r['scene']
            if scene not in latency or m not in latency[scene]:continue
            got=latency[scene][m]
            assert int(r['n'])==got[0]
            for i,k in enumerate(('p50_ms','cpu_pct','p95_ms','mean_ms'),1):
                assert abs(float(r[k])-got[i])<.011,(scene,m,k,got[i],r[k])
    if not preview:
        assert timing_file.exists() and {(row['method'],row['scene']) for row in read(timing_file)}.issuperset((m,s) for m in V8 if m in methods for s in ('all',*SCENES))
        assert {(row['method'],row['group']) for row in read(check)}.issuperset((m,g) for m in V8 if m in methods for g in ('all','small','large','B','scan97','scan24'))
        assert all(latency.get('all',{}).get(m,[0])[0]==402 for m in V8 if m in methods)


def scores(data,methods,measurements):
    groups=defaultdict(list)
    for k,z in data['observed'].items():
        for g in grouping(z):groups[g].append(k)
    assert set(groups)==set(GROUPS)
    assert [len(groups[g]) for g in GROUPS][:11]==[43,26,17,215,34,34,1,1,32,4,3]
    metrics={}
    for name,keys in groups.items():
        t=[]
        for tag in methods:
            batch=[data[tag][k] for k in keys]
            differences=[float(x['iou'])-float(data['observed'][uid(x)]['iou']) for x in batch]
            control=tag.split('_',1)[0]+'_base'
            paired=[float(x['iou'])-float(data[control][uid(x)]['iou']) for x in batch] if control in data else differences
            qs={query(x) for x in batch}
            times_for_group=[r for q in qs for r in measurements.get((tag,q),[])]
            iou,pr,re=[round(sum(float(x[c]) for x in batch)*100/len(batch),6) for c in ['iou','precision','recall']]
            t.append([iou,pr,re,sum(d>1e-9 for d in differences),sum(d< -1e-9 for d in differences),
                      sum(int(x['bleed']) for x in batch) if all(x['bleed'] for x in batch) else None,
                      *timing(times_for_group)[:4],sum(int(x['fp']) for x in batch),sum(int(x['fn']) for x in batch),
                      round(sum(int(x['n']) for x in batch)/len(batch),4),sum(d>1e-9 for d in paired),sum(d< -1e-9 for d in paired)])
        metrics[name]=[GROUPS[name],len(keys),t]
    return {g:metrics[g] for g in GROUPS}


def paired_blocks(data, methods):
    """Store sufficient statistics for the paired physical-site bootstrap.
    Both A and B can be any of the methods, without shipping raw transcripts.
    """
    blocks={}
    for key,z in data['observed'].items():
        site='room' if z['scene']=='lounge' else z['scene']
        for g in grouping(z):
            if g in ('all','small','large','B','reverse','five'):
                blocks.setdefault(g,{}).setdefault(site,[]).append(key)
    result={}
    for g,scenes in blocks.items():
        assert len(scenes)==5,(g,scenes.keys())
        result[g]=[[len(keys),*[round(math.fsum(float(data[m][k]['iou']) for k in keys)*100,9) for m in methods]]
                   for _,keys in sorted(scenes.items())]
    # Compare a second implementation against all available independent runs.
    audit=ROOT/'metrics/stat8_inference.csv'
    if audit.exists():
        from itertools import product
        draws=np.array([np.bincount(r,minlength=5)for r in product(range(5),repeat=5)])
        for g,arr in result.items():
            sample=draws@np.array(arr)
            average=sample[:,1:]/sample[:,0:1]
            for row in read(audit):
                a,b=row['reference'],row['method']
                if row['group']!=g or a not in methods or b not in methods:continue
                diff=average[:,list(methods).index(b)]-average[:,list(methods).index(a)]
                for label,q in [('lower',2.5),('upper',97.5)]:
                    assert abs(float(row[label])*100-float(np.percentile(diff,q)))<1.e-5,(g,a,b,label)
    return result


def varint(v):
    """Unsigned LEB128. Pixel-run lengths are mostly smaller than 128."""
    x=int(v)
    seq=[]
    while x>127:
        seq.append((x&127)|128)
        x>>=7
    seq.append(x)
    return bytes(seq)


def pack(masks):
    parts=[]
    edges=[]
    seen={}
    count=getattr(np, 'bitwise_count', None)
    if count is None:  # NumPy 1.x fallback
        bits=np.unpackbits(np.arange(256,dtype=np.uint8)[:,None],axis=1).sum(axis=1)
        count=lambda a:bits[a]
    for i,a in enumerate(masks):
        # A mask is described by positions at which a flattened bit toggles.
        # Transitions of (A XOR B) equal the XOR of their transitions.
        flat=a.reshape(-1)
        runs=flat.copy()
        runs[1:]^=flat[:-1]
        edge=np.packbits(runs)
        edges.append(edge)
        key=edge.tobytes()
        if key in seen:
            parent=seen[key]+1
            delta=()
        else:
            seen[key]=i
            parent=0
            best=edge
            score=int(count(edge).sum(dtype='i4'))
            prior={0,1}|set(range(max(0,i-6),i))
            for j in sorted(t for t in prior if t<i):
                other=np.bitwise_xor(edge,edges[j])
                n=int(count(other).sum(dtype='i4'))
                if n<score:score=n;best=other;parent=j+1
            pos=np.flatnonzero(np.unpackbits(best))
            assert len(pos)==score
            delta=np.diff(pos,prepend=0)
        parts.append(varint(parent)+varint(len(delta))+b''.join(map(varint,delta)))
        test=np.zeros(a.size,dtype='u1')
        if len(delta):test[delta.cumsum()]=1
        test=np.bitwise_xor.accumulate(test).reshape(a.shape)
        if parent:test^=masks[parent-1]
        assert np.array_equal(test,a)
    return b''.join(parts)


def build_case(keys,data,methods,paths,measurements):
    sc,idx,_,_,_=keys[0]
    first=data['observed'][keys[0]]
    src=int(first['src'])
    keys=sorted(keys,key=lambda x:(x[-1]!=src,x[-1]))
    assert keys[0][-1]==src
    item=dict(scene=sc,idx=idx,name=first['name'],size=first['size'],src=src,
              xy=[int(first['x']),int(first['y'])],views=[],n=[],time=[])
    for m in methods:
        item['n'].append(int(data[m][keys[0]]['n']))
        item['time'].append(timing(measurements.get((m,query(first)),[])))
    payload=[]
    for key in keys:
        view=key[-1]
        filename=f'{sc}_{idx}_{view}.npz'
        arrays={}
        gt=neg=None
        for path in set(paths.values()):
            with np.load(path/'masks'/filename,allow_pickle=False) as f:
                truth=f['gt'].astype(bool)
                if gt is None:gt=truth
                assert np.array_equal(gt,truth)
                if sc in ('scan97','scan24'):
                    if neg is None:neg=f['negative'].astype(bool)
                    assert np.array_equal(neg,f['negative']) and not np.any(neg & gt)
                for m in methods:
                    if paths[m]==path:arrays[m]=f[m].astype(bool)
        gt_px=int(gt.sum())
        y,x=np.nonzero(gt)
        visible=dict(camera=view,size=list(gt.shape),pixels=gt_px,
                 box=[int(x.min()),int(y.min()),int(x.max()),int(y.max())],scores=[])
        visible['negative']=neg is not None
        for m in methods:
            pred=arrays[m]
            row=data[m][key]
            tp=int(np.count_nonzero(pred & gt))
            fp=int(pred.sum())-tp
            fn=gt_px-tp
            assert (int(row['gt_px']),int(row['fp']),int(row['fn']))==(gt_px,fp,fn)
            assert abs(float(row['iou'])-tp/(gt_px+fp))<1.e-7,(m,key)
            if neg is not None:assert int(row['bleed'])==int(np.count_nonzero(pred&neg))
            visible['scores'].append([fp,fn,int(row['bleed']) if row['bleed'] else None])
        raw=pack([gt]+[arrays[m] for m in methods]+([neg] if neg is not None else []))
        item['views'].append(visible)
        payload.append(raw)
    return item,zlib.compress(b''.join(payload),9)


def archive(methods,groups):
    csv_text=io.StringIO()
    writer=csv.writer(csv_text)
    writer.writerow('group group_name n method family label mean_iou_pct precision_pct recall_pct delta_vs_live_base_pp wins ties losses bleed_px p50_ms cpu_pct p95_ms mean_ms fp_px fn_px mean_gaussians'.split())
    ref=list(methods).index('observed')
    for g,(group,n,values) in groups.items():
        for m,t in zip(methods,values):
            iou,pr,re,w,l,bleed,p50,cpu,p95,mean,fp,fn,points=t[:13]
            writer.writerow([g,group,n,m,methods[m][4],methods[m][0],iou,pr,re,round(iou-values[ref][0],6),
                             w,n-w-l,l,bleed,p50,cpu,p95,mean,fp,fn,points])
    text=csv_text.getvalue().encode('utf-8-sig')
    return 'window.A8="'+base64.b64encode(zlib.compress(text,9)).decode()+'";\n'


def compile_page(preview):
    methods,paths,pending=discover(preview)
    data=load(methods,paths)
    measurements=times(data)
    groups=scores(data,methods,measurements)
    latency=speed(measurements,methods)
    validate(groups,latency,methods,preview)
    yield 'archive.js',archive(methods,groups)
    archive_count=len(methods)
    # The interactive study shows same-teacher controls only. The full table
    # preserves all historical and diagnostic rows, including failures.
    selected=[f'{family}_{mode}' for family in TEACHERS for mode in PUBLIC if f'{family}_{mode}' in methods]
    assert 'live_base' in selected
    summary={g:{t:[values[list(methods).index(t+'_'+k)][0] if t+'_'+k in methods else None
                        for k in ('split',*EXTRA)] for t in TEACHERS if t!='live'}
                   for g,(_,_,values) in groups.items()}
    groups={g:[name,n,[values[list(methods).index(m)]for m in selected]] for g,(name,n,values)in groups.items()}
    methods={m:methods[m]for m in selected}
    paths={m:paths[m]for m in selected}
    latency={scene:{m:stats for m,stats in d.items()if m in methods}for scene,d in latency.items()}
    targets=defaultdict(list)
    for k in data['observed']:
        if k[2]=='A' and k[3]==0:targets[k[:2]].append(k)
    assert len(targets)==60 and sum(map(len,targets.values()))==113
    print('methods',len(methods),'pending',pending,flush=True)
    records=[]
    for sc in SCENES:
        cases=[k for k in targets if k[0]==sc]
        buf=[]
        for key in sorted(cases,key=lambda t:t[1]):
            item,blob=build_case(targets[key],data,methods,paths,measurements)
            records.append(item)
            buf.append(base64.b64encode(blob).decode())
        print(sc,len(cases),sum(len(s) for s in buf),flush=True)
        yield f'{sc}.js','window.M8.'+sc+'='+json.dumps(buf,separators=(',',':'))+';\n'
    primary=PRIMARY if PRIMARY in methods else ('live_split' if 'live_split' in methods else 'live_base')
    model=dict(codec='uleb128',methods=methods,primary=primary,groups=groups,cases=records,
               blocks=paired_blocks(data,methods),focus=TARGET_ORDER,preview=bool(preview),pending=len(pending),latency=latency,teachers=TEACHERS,modes=PUBLIC,extra=summary,archiveCount=archive_count)
    yield 'data.js','window.S8='+json.dumps(model,separators=(',',':'),ensure_ascii=False,allow_nan=False)+';\n'


def run():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--preview',action='store_true')
    opt=parser.parse_args()
    files=dict(compile_page(opt.preview))
    assets=WEB/'assets'
    assets.mkdir(parents=True,exist_ok=True)
    size=sum(len(text.encode()) for text in files.values())+sum((WEB/name).stat().st_size for name in ('index.html','style.css','study8.js'))
    print('total',size,'bytes')
    if size>5*1000**2:raise ValueError('Asset budget exceeded')
    for name,text in files.items():
        (assets/name).write_text(text,encoding='utf-8')


if __name__=='__main__':run()
