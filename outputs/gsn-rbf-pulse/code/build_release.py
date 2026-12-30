"""Rebuild the three released decoders without mutating original results.

Default: recompile *both* circuits from cached training contacts and compare exact
bytes. --refit: learn from scene evidence and the training-view tables again.
A new --output path retains the rebuilt networks. Source labels are never read.
"""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
import filecmp
import shutil
import numpy as np
import candidates
import field_rbf
import focus_engine
import joint_rbf
import profiles
import sprout
import support_rbf

ROOT=Path(__file__).resolve().parents[1]
CACHE=candidates.CACHE

def build(sc,root,refit):
    out=root/'models'
    for mod in (profiles,field_rbf,joint_rbf,sprout,support_rbf,candidates,focus_engine):
        mod.OUT=root
    if refit:
        candidates.CACHE=profiles.CACHE=sprout.CACHE=root/'contacts'
        print(field_rbf.train(sc),flush=True)
        (out/f'{sc}_field.npz').rename(out/f'{sc}_split.npz')
        (root/f'metrics/{sc}_holdout.npy').rename(root/f'metrics/{sc}_split.npy')
        print(joint_rbf.joint(sc),flush=True)
        support_rbf.stats(sc)
        print(candidates.compute(sc),flush=True)
    else:
        for ext in ('field.npz','stats.bin'):
            shutil.copyfile(ROOT/f'models/{sc}_{ext}',out/f'{sc}_{ext}')
    z=profiles.Profiles(sc)
    a=z.write('rbf',np.where(z.links(.7,.75),.54,z.local_w()))
    if refit:
        s,t,w=sprout.grow(sc,z)
    else:
        with np.load(CACHE/f'{sc}_sprout.npz') as data:
            s,t,q,m,h=(data[k] for k in ('s','t','q','mass','h'))
        beta=.44*z.trust[s]
        post=((q*m+.25)/(m+.5))*(1-beta)+beta*h
        w=profiles.pulses(post+.10,z.theta[t])
    b=sprout.attach(z,s,t,w,z.contextual(),'relay')
    np.rint(z.trust*255).astype('u1').tofile(out/f'{sc}_trust.bin')
    field=np.load(out/f'{sc}_field.npz')
    ok=np.fromfile(out/f'{sc}_trust.bin','u1')/255.>=.85
    ix=np.full(len(ok),-1,'i4')
    ix[ok]=np.arange(ok.sum())
    with np.load(field_rbf.OLD/f'models/{sc}.npz') as data:
        xyz=np.ascontiguousarray(data['xyz'],'f4')
    np.savez(out/f'{sc}_focus.npz',index=ix,xyz=xyz,r=field['r'][ok,0],c=field['c'][ok])
    for key in ('rbf.bin','relay.bin','trust.bin','stats.bin','focus.npz'):
        rel=Path('models')/f'{sc}_{key}'
        if (ROOT/rel).exists() and not filecmp.cmp(root/rel,ROOT/rel,shallow=False):
            if not refit:raise AssertionError('decoder mismatch: '+str(rel))
            print('changed after fresh fit:',rel)
    print(sc,'GS',z.n,'core',a,'relay',b,flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--refit',action='store_true')
    p.add_argument('--output',type=Path)
    p.add_argument('scenes',nargs='*')
    args=p.parse_args()
    if not set(args.scenes)<=set(field_rbf.SCENES):p.error('unknown scene')
    if args.refit and not args.output:p.error('choose a new --output directory for refitting')
    with TemporaryDirectory() as td:
        dest=args.output or Path(td)/'release'
        dest.mkdir(parents=True,exist_ok=False)
        for sub in ('models','metrics','contacts'):(dest/sub).mkdir()
        for sc in args.scenes or field_rbf.SCENES:build(sc,dest,args.refit)
if __name__=='__main__':main()
