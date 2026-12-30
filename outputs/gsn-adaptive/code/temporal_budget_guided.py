"""Paired CPU-only temporal training budget study on guided long runs.

Requires stage.source(s, 'guided') / 'net' plus the production time model.
--watch processes each newly completed scene, up to --timeout seconds. No model
or existing result is changed. Aggregates pool only the available scenes.
"""
import argparse
import csv
import os
import json
import tempfile
import time
from temporal import ROOT, SCENES, Temporal, _sha
from temporal_budget import evaluate_scene, summarize, vote_impl

def save_atomic(stem,rows):
    target=ROOT/'metrics'/f'budget_guided{stem}.csv'
    with tempfile.NamedTemporaryFile('w',encoding='utf-8-sig',dir=target.parent,
                                    newline='',delete=False) as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    os.replace(f.name,target)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--watch',action='store_true')
    ap.add_argument('--timeout',type=float,default=10800)
    args=ap.parse_args()
    from stage import source,STEPS
    vote=vote_impl()
    done={}
    started=time.monotonic()
    while True:
        for sc in SCENES:
            if sc in done:continue
            net=source(sc,'guided')/'net'
            model=ROOT/f'models/{sc}_guided_temporal.bin'
            if not (net/'ready').is_file() or not model.is_file() or not model.with_suffix('.json').is_file():continue
            try:
                rep=json.loads(model.with_suffix('.json').read_text())
            except json.JSONDecodeError:
                if args.watch:continue
                raise
            if rep['n']*2!=model.stat().st_size:raise ValueError(f'incomplete model {sc}')
            t0=time.perf_counter()
            d=Temporal(sc,net=net,model=model)
            assert rep['graph_sha256']==_sha(d.graph) and rep['table_sha256']==_sha(d.buf)
            assert rep['model_sha256']==_sha(d.model)
            fit,cases=evaluate_scene(sc,d,rep,vote)
            del d
            for r in fit:
                r.update(step=STEPS[sc],graph_sha256=rep['graph_sha256'],table_sha256=rep['table_sha256'])
            done[sc]=fit,cases
            ordered=[s for s in SCENES if s in done]
            allfit=[r for s in ordered for r in done[s][0]]
            allpred=[r for s in ordered for r in done[s][1]]
            save_atomic('',allfit)
            save_atomic('_probe',allpred)
            save_atomic('_summary',summarize(allpred))
            print(f'{len(done)}/{len(SCENES)} {sc} {time.perf_counter()-t0:.2f}s',flush=True)
        if len(done)==len(SCENES):break
        pending=sorted(set(SCENES)-done.keys())
        if not args.watch:raise SystemExit(f'Missing guided scenes {pending}. Use --watch to wait.')
        if time.monotonic()-started>=args.timeout:raise TimeoutError(str(pending))
        time.sleep(4)

if __name__=='__main__':main()
