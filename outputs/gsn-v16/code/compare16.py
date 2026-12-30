"""Score methods only on previously seen clicks and report all tried variants."""
from data16 import *
def develop():
    rows=[]
    for trial in ('control','compact','resolve','soft2'):
        for view in ('click','cross'):
            name=Z/f'logs/{trial}-{view}.score'
            if not name.is_file():continue
            for r in name.read_text().splitlines()[1:]:
                k,s,n,*values=r.split()
                if k in ('U14','U15')and trial!='control':continue
                rows.append(dict(method=k,view=view,group=s,count=n,**dict(zip(['iou','recall','precision','spill','f2','biou','edge_miss','edge_leak'],values))))
    dump(Z/'metrics/development.csv',rows)
    d={(r['method'],r['group'],r['view']):r for r in rows}
    print('dev        main   all  large     R   P    F1bi     edge   small   F1sm  F1main  XL   Xmain  DTU')
    for k in sorted(set(key[0]for key in d)):
        def v(g,a='iou',view='click'):return float(d.get((k,g,view),{}).get(a,0))
        x=[v('main'),v('all'),v('large'),v('large','recall'),v('large','precision'),v('large','f2'),v('large','biou'),v('small'),v('small','f2'),v('main','f2'),v('large',view='cross'),v('main',view='cross'),v('dtu')]
        print(f'{k:<9}',*(f'{q:5.2f}'for q in x))
if __name__=='__main__':develop()
