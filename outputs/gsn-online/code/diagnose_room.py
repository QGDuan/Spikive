"""Paired central, all five source clicks, cross-view and reverse tests."""
from score_diagnostics import *
def evaluate(a,b,sc):
    left={key(x):x for x in read(M/f'{a}5_{sc}.csv')};right={key(x):x for x in read(M/f'{b}5_{sc}.csv')}
    assert left.keys()==right.keys()
    results=[]
    for k,old in left.items():
        new=right[k]
        assert all(old[q]==new[q]for q in ['x','y','gt_px','size','name','source'])
        eff=factorize(old,new)
        results.append(dict(**{q:old[q]for q in (*PAIR_KEYS,'name','source')},oldseed=old['seed'],newseed=new['seed'],
                         old_iou=old['iou'],new_iou=new['iou'],old_coverage=old['coverage'],new_coverage=new['coverage'],**eff))
    return results
def main():
    summary=[]
    for a,b,sc in [('shared','uniform','room'),('uniform','relief','room'),('uniform','retain','room'),('shared','retain','horse'),('shared','retain','garden')]:
        if not (M/f'{b}5_{sc}.csv').is_file():continue
        pairs=evaluate(a,b,sc)
        output(b+'5_effects'+('' if b=='uniform' else '_'+sc),pairs)
        for group,cond in [('center',lambda z:z['source']=='True'and z['click']=='0' and z['direction']=='A'),
                        ('small',lambda z:z['source']=='True'and z['click']=='0' and z['direction']=='A' and z['size']=='small'),
                        ('large',lambda z:z['source']=='True'and z['click']=='0' and z['direction']=='A' and z['size']=='large'),
                        ('five',lambda z:z['source']=='True'and z['direction']=='A'),
                        ('B',lambda z:z['source']!='True'and z['direction']=='A'and z['click']=='0'),
                        ('reverse',lambda z:z['direction']=='B'and z['source']=='True'and z['click']=='0'),
                        ('all',lambda z:True)]:
            src={key(z):z for z in read(M/f'{a}5_{sc}.csv')}
            s=[z for z in pairs if cond(src[key(z)])]
            if not s:continue
            row=dict(scene=sc,before=a,after=b,group=group,n=len(s))
            for q in ['old_iou','new_iou','old_coverage','new_coverage','coverage','covered_selection','spill']:
                row[q]=np.mean([float(z[q])for z in s])
            ix={key(z)[:-1]:z for z in s}
            for h in ['oldseed','newseed']:row[h]=sum(int(z[h])<0 for z in ix.values())
            summary.append(row)
            if group=='center':
                print(sc,a,b,*(round(100*row[q],2)for q in list(row)[5:-2]),'miss',row['oldseed'],row['newseed'])
    output('diagnose5',summary)
if __name__=='__main__':main()
