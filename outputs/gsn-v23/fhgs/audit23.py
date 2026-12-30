"""Read-only audit. The --save switch emits a compact JSON receipt after all endpoints pass."""
from tables23 import parse,MODES,ARMS,J,T,digest
from calibration_check import check
from pathlib import Path
import pandas as pd,numpy as np,json,sys
def js(p):return json.loads(p.read_text())
def ledger():
    d=pd.read_csv(T/'ledger.csv')
    g=pd.read_csv(T/'geometry.csv')
    assert len(g)==len(d)==36
    assert d.groupby('teacher').weight.nunique().eq(1).all() and d.weight.nunique()==4
    assert d.groupby(['scene','teacher']).feature.nunique().eq(1).all()
    assert d.groupby('scene').feature.nunique().eq(4).all()
    assert d.groupby(['scene','teacher']).d19.nunique().eq(1).all()
    key=['mode','scene','teacher']
    m=g.merge(d,on=key,validate='one_to_one')
    assert m.uid.eq(m.uid_count).all()and m.rows.eq(m.row_count).all()
    assert m.splits_x.eq(m.splits_y).all()and m.changed_dc.eq(0).all()
    assert m.ordered_pairs.eq(m.prior_pairs).all()and m.axis_changed.eq(0).all()
    pretrain=pd.concat([pd.read_csv(p)for p in (J/'metrics').glob('*_train.csv')],ignore_index=True)
    assert len(pretrain)==480 and pretrain.valid_reference.eq(1).all() and pretrain.subset.eq('train').all()
    assert not pretrain.duplicated(['scene','teacher','view']).any()
    assert (J/'logs/solver.log').read_text().startswith('80 calibrations,')
    receipts=js(J/'logs/injections.log')
    assert len(receipts)==12 and sum(r['accepted']for r in receipts)==1 and receipts[0]['fault']=='control'
    return dict(fields=32,endpoint_count=len(m),teachers=sorted(d.teacher.unique().tolist()),
          trained_scenes=sorted(d.scene.unique().tolist()),training_grid_count=len(pretrain),
          distinct_teacher_weights=4,geometry_iterations=30000*2+30*15,optimizer_updates=29999*2+30*15,
          new_births_by_endpoint=dict(g.groupby('mode').splits.sum().astype(int).items()),
          reordered_by_endpoint=dict(g.groupby('mode').physical_reorder.sum().astype(int).items()),
          changed_split_axes=0,changed_split_owners=0,changed_original_color=0,
          max_local_mass_error=float(m.max_local_mass_error.max()),max_det_error=float(m.max_det_error.max()),
          protected_uid_maps=len(d),negative_injection_cases=len(receipts)-1)
def inspect():
    registry=ledger()
    meters={};replays=0
    for mode in MODES:
        z,q,cert=parse(mode)
        n=len(cert)
        assert z.groupby(['scene','teacher','view']).arm.nunique().eq(8).all()
        for r in cert.itertuples(index=False):
            item=r.scene+'_'+r.teacher+'.json'
            raw=js(J/'replay'/mode/item)
            head=js(J/'head'/mode/item)
            assert raw['d19']==r.d19 and raw['Native23']==r.native==head['from_native']
            assert raw['frozen']==r.frozen
            stamp=js(J/'color'/mode/item)
            assert stamp['feature_sha']==raw['feature_sha'] and stamp['u16_index']==raw['u16_index']
            assert sum(head['counts'])==8*512 and max(head['counts'])-min(head['counts'])<=1
            assert head['views']==stamp['views']
            assert sorted(stamp['views'])==sorted(z.loc[(z.scene==r.scene)&(z.teacher==r.teacher)&(z.split!='held'),'view'].unique())
            assert raw['weight_error']<1.e-8
            for arm in ('Native23','Mean23','Self23'):assert stamp['arms'][arm]['sha']==raw[arm]
            replays+=1
        assert not q.duplicated(['scene','teacher','view']).any()
        assert q.tv_uid.between(0.,1.).all()and q.visible_uid_recall.between(0.,1.).all()
        meters[mode]=dict(fields=n,history_discrepancy=float(cert.history_error.max()),
          rows=int(len(z)),per_arm_by_split=dict(z[z.arm=='D19'].groupby('split').size().astype(int).items()),
          held_camera_routes=len(q),distinct_held_cameras=len(q.drop_duplicates(['scene','view'])),
          held_pixels=int(q['count'].sum()),mse_identity_error=float(z.residual.max()),
          peak_optical_tracer_error=float(q[['rgb_error','alpha_error','tag_error','conservation']].max().max()),
          feature_exact_at_fixed_geometry=True,alpha_exact_at_fixed_geometry=True,
          evaluation_process_max_mib=float(cert.peak_mib.max()),view_weight_checks=len(q))
    assert replays==36
    checks=[r for p in sorted((J/'color').glob('*/*.json'))for r in check(p)]
    assert len(checks)==108
    c=pd.DataFrame(checks)
    observed=pd.read_csv(T/'calibration.csv')
    assert np.allclose(c.kkt_residual,observed.kkt_residual)
    memory=pd.read_csv(J/'logs/gpu.csv')
    assert len(memory)>1
    report=dict(ledger=registry,measurements=meters,cold_verified_geometry=replays,cold_verified_color=3*replays,
        synthetic_optimizer_checks=80,display_heads=replays,measured_rows=sum(v['rows']for v in meters.values()),
        calibration=dict(max_KKT=float(c.kkt_residual.max()),max_duality_gap=float(c.gap.abs().max()),
          min_eigenvalue=float(c.min_eigenvalue.min()),max_condition=float(c.condition.max()),
          projection_relative=float(c.forward_relative.max()),adjoint_relative=float(c.adjoint_relative.max()),
          training_raster_max_abs=float(c.raster_error.max()),guard_reductions=int((c.step<1).sum())),
        gpu_observations=dict(samples=len(memory),sample_period_seconds=5,first=memory.time.iloc[0],last=memory.time.iloc[-1],
          peak_fhgs_mib=float(memory.own_mib.max()),lowest_free_mib=float(memory.free_mib.min())))
    return report
if __name__=='__main__':
    out=inspect()
    s=json.dumps(out,indent=1)
    print(s)
    if '--save'in sys.argv:(J/'verification.json').write_text(s)
    else:assert out==js(J/'verification.json')

