"""CPU runner for the grouped exposure audit. No training cache is imported."""
from pathlib import Path
import csv
import hashlib
import json
import resource
import time
import numpy as np
import parallax5 as P

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT/'outputs/gsn-online'
METRICS = OUT/'metrics'
RUN = ROOT/'work/interactive'
SCENES = ('horse','garden','room','lounge','truck','bonsai','scan97','scan24')
MIN_DEG = 3.


def root(sc):
    return {'scan24':RUN/'adaptive/resume24',
            'scan97':RUN/'rbf/long/recovered/scan97'}.get(sc,RUN/'scenes'/sc/'scene')


def write(file,rows):
    with (METRICS/file).open('w',encoding='utf-8-sig',newline='') as fp:
        w = csv.DictWriter(fp,list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def quantile(x,q):
    """Inclusive of +inf failures, with ordinary linear interpolation."""
    if not len(x):
        return None
    y = np.sort(x)
    pos = (len(x)-1)*q
    i = int(pos)
    if pos==i or not np.isfinite(y[i]):
        return float(y[i])
    return float(y[i]+(pos-i)*(y[i+1]-y[i]))


def score(sc,z):
    all_obs = len(z['times'])
    elig = z['times']>=2
    for method in ('equal','robust'):
        e = z[method]
        for min_deg in (0.,MIN_DEG):
            keep = elig & (z['angle']>=min_deg) & ~np.isnan(e)
            a = e[keep]
            yield dict(scene=sc,method=method,min_angle_deg=min_deg,total=all_obs,
                       eligible=int(elig.sum()),predicted=len(a),required_support_fail=int((~elig).sum()),
                       parallax_abstain=int((elig&(z['angle']<min_deg)).sum()),
                       solve_abstain=int((elig&(z['angle']>=min_deg)&np.isnan(e)).sum()),
                       nonpositive_or_invalid_target=int((~np.isfinite(a)).sum()),
                       coverage_all=len(a)/all_obs,coverage_eligible=len(a)/max(1,int(elig.sum())),
                       p50_px=quantile(a,.5),p90_px=quantile(a,.9),p99_px=quantile(a,.99),
                       under1px_all=float((a<=1).sum()/all_obs),under2px_all=float((a<=2).sum()/all_obs),
                       under2px_accepted=float((a<=2).sum()/max(1,len(a))))


def common(sc,z):
    eligible = z['times']>=2
    ok = eligible & ~np.isnan(z['equal']) & ~np.isnan(z['robust'])
    conditions = {'all':ok,'under3':ok&(z['angle']<MIN_DEG),'at_least_3':ok&(z['angle']>=MIN_DEG),
                  'only_two':ok&(z['times']==2),'at_least_three':ok&(z['times']>=3)}
    for name,mask in conditions.items():
        x,y = z['equal'][mask],z['robust'][mask]
        if not len(x):
            continue
        yield dict(scene=sc,group=name,n=len(x),equal50=quantile(x,.5),robust50=quantile(y,.5),
                   equal90=quantile(x,.9),robust90=quantile(y,.9),
                   equal2=float((x<=2).mean()),robust2=float((y<=2).mean()),
                   better=int((x>y+1.e-6).sum()),worse=int((y>x+1.e-6).sum()),
                   tie=int(len(x)-(x>y+1.e-6).sum()-(y>x+1.e-6).sum()))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    start=time.monotonic()
    summary,paired,exposures,inputs=[],[],[],[]
    results=[]
    for sc in SCENES:
        folder = root(sc)
        views = P.colmap_views(folder)
        z = P.validate(views)
        results.append(z)
        names = np.array([v.name for v in views])
        shots = np.array([v.exposure for v in views])
        raw = sum(len(v.ids) for v in views)
        n = len(z['track'])
        ne = int((z['times']>=2).sum())
        assert n<=raw and ne<=n
        inputs.append(dict(scene=sc,photos=len(views),exposure_groups=len(np.unique(shots)),
                   capture_metadata=False,linked=raw,deduplicated=n,repeated=raw-n,
                   track_ids=len(np.unique(z['track'])),eligible=ne,
                   eligible_tracks=len(np.unique(z['track'][z['times']>=2])),
                   median_max_angle=quantile(z['angle'][z['times']>=2],.5),
                   camera_sha256=sha(folder/'cameras.bin'),images_sha256=sha(folder/'images.bin')))
        summary.extend(score(sc,z))
        paired.extend(common(sc,z))
        for group,shot in enumerate(np.unique(shots)):
            subset={k:v[z['shot']==group] for k,v in z.items()}
            if len(subset['track']):
                exposures.extend({**row,'held_exposure':shot} for row in score(sc,subset))
        np.savez_compressed(METRICS/f'parallax5_{sc}.npz',**z,frames=names,
                            exposure_names=np.unique(shots))
        print(sc,raw,n,ne,summary[-4]['p50_px'],summary[-2]['p50_px'],flush=True)
    combined={k:np.concatenate([z[k] for z in results]) for k in results[0]}
    summary.extend(score('pooled',combined))
    paired.extend(common('pooled',combined))
    write('parallax5_summary.csv',summary)
    write('parallax5_common.csv',paired)
    write('parallax5_exposures.csv',exposures)
    write('parallax5_inputs.csv',inputs)
    meta = dict(threads=1,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
             seconds=time.monotonic()-start,minimum_reference_exposures=2,cutoff_deg=MIN_DEG,
             robust_rounds=4,robust_px=1.,joint_pose_refit=False,ground_truth_metric=False,
             sparse_3d_input=False,input_data=['images.bin','cameras.bin'],scene_count=len(SCENES))
    (METRICS/'parallax5_run.json').write_text(json.dumps(meta,indent=2)+'\n')
    print(meta)


if __name__=='__main__':
    main()
