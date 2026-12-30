"""Change only the address table of U20. Verify every reconstructed byte."""
from infer import *
from seal import check
import importlib.util
J=HERE/'reach'
def steps():
    info=meta(J/'lock')
    assert info['config']==check()['methods']['U20']
    assert sha((J/'addresses.py').read_bytes())==info['code_sha']
    bank={r['tag']:r for r in info['fields']}
    def prepare(s,t,methods,d,contacts):
        item=bank[job(s,t)]
        rec=setting(s,t,methods,d,contacts)
        f=d/'axWCentered'
        v=np.fromfile(f,'u1')
        assert sha(v)==item['start']
        with np.load(J/f"weights/{item['tag']}.npz")as data:
            v[data['idx']]=data['val']
        assert sha(v)==item['digest']
        rec['extra']['axWCentered']=item['digest']
        rec['routeChanges']['axWCentered']=item
        v.tofile(f)
        return rec
    return prepare,dict(Reach20=info['config'])
if __name__=='__main__':
    spec=importlib.util.spec_from_file_location('base_field',HERE/'pair/field.py')
    core=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(core)
    core.J=J
    a,b=steps()
    with ThreadPoolExecutor(5)as pool:
        list(pool.map(lambda st:core.run_pair(st,a,b),[(s,t)for s in SCENES for t in FIELDS]))

