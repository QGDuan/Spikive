from pathlib import Path
import csv, numpy as np
def decision(l,g,c,k,u,v=15):
    if k<3:return 'local'
    if l==1 and g>l:return 'rescue'
    if g>3*l:return 'long' if u>=.90 and k*3>=2*v else 'local'
    if 2*c<l and u>=.80:return 'clip'
    if 2*g>=3*l and u>=.85:return 'grow'
    return 'local'
def gate(t):
    return decision(int(t['local']),int(t['global_n']),float(t['contained'])*int(t['local']),int(t['views']),float(t['avg']))
if __name__=='__main__':
    data=list(csv.DictReader(open(Path(__file__).resolve().parents[1]/'metrics/connectivity.csv',encoding='utf-8-sig')))
    for part in ['all','small','large']:
        for subset in ['0','all','off']:
            a=[q for q in data if (part=='all' or q['size']==part) and (subset=='all' or (q['click']=='0')==(subset=='0'))]
            l,g,z,w=map(np.array,zip(*[[float(t[k]) for k in ['local_iou','global_iou','ceiling','all_ceiling']] for t in a]))
            sel=np.array([gate(t)!='local' for t in a])
            r=np.where(sel,g,l)
            print(part,subset,len(a),sel.sum(),(r>l).sum(),(r<l).sum(),np.round([x.mean() for x in [l,g,r,np.maximum(l,g),z,w]],4))
    for t in data:
        if gate(t)!='local' and (t['click']=='0' or float(t['local_iou'])-float(t['global_iou'])>.1):print(t['scene'],t['name'],t['click'],gate(t),*(round(float(t[k]),3) for k in ['local_iou','global_iou','avg','ratio','views']))
