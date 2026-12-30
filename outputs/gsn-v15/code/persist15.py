"""Make the checked on-disk directory canonical with one same-filesystem exchange.
Leaves the staging copy in shared memory for live workers until the final checks pass.
"""
from data15 import *
import ctypes as c
if __name__=='__main__':
    a=Z/'ply';b=Z/'trained'
    assert a.is_symlink() and a.resolve()==R/'ply' and not b.is_symlink()
    tab=read(b/'index.csv');assert len(tab)==32
    for item in tab:
        p=b/item['path']
        assert p.is_file()and p.stat().st_size==int(item['bytes'])and meta(p)==meta(a/item['path'])
    fn=c.CDLL(None,use_errno=True).renameat2
    ret=fn(-100,os.fsencode(a),-100,os.fsencode(b),2)
    if ret!=0:raise OSError(c.get_errno(),'Atomic exchange failed')
    assert not a.is_symlink()and (a/'index.csv').is_file()and b.is_symlink()and b.resolve()==R/'ply'
    b.unlink()
    print(len(tab),'models in',a,'bytes',sum(int(z['bytes'])for z in tab),'points',sum(int(z['n'])for z in tab))
