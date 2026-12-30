from common35 import *
assert K.name=='coverage'
f=B35/'fit'
def link(a,p):
    if not p.is_symlink():p.symlink_to(a)
    assert p.samefile(a)
for name in ['heat','tmp','ready','models/time12','models/end14','eval','learn','stages','ply','gsn-v11','native','spatial']:(K/name).mkdir(exist_ok=True,parents=True)
for name in ['gsn-features','rgb','input','stim','eval/rays','heat/tree.so']:link(f/name,K/name)
link(K/'ply',K/'gsn-v11/ply')
for s in scenes:
    p=K/'ply'/s;p.mkdir(exist_ok=True)
    for name in ['sam2.ply','basis.npz']:link(root(s)/name,p/name)
    link(f/f'eval/{s}.adj',K/f'eval/{s}.adj')
    m=js(f/'ply'/s/'sam2.json')
    old=js(root(s)/'sam2.json')
    assert all(m[k]==old[k]for k in ['n','geometry_sha','xyz_sha','header'])
    for key in ['ply_sha','feature_sha']:m[key]=old[key]
    a=np.memmap(p/'sam2.ply',mode='r',offset=m['header'],dtype='<f4',shape=(m['n'],110))[:,61:93]
    valid=int((a!=0).any(1).sum());assert digest(a)==m['feature_sha']
    save(M/f'lift/{s}.json',dict(**m,valid=valid,compared=js(Q/f'metrics/lift/{s}.json')['valid'],source=str(root(s))))
    save(p/'sam2.json',m)
    print(s,valid,m['n'])

