from summary14 import *
def avg(r,key):return round(100*statistics.mean(float(x[key]) for x in r),2)
def report_edge(tags):
 print('tag all b_all b_large b_small b_sam1 b_sam2 b_dino b_radio iou_large P_l R_l iou_sam1 iou_sam2 iou_dino iou_radio 24')
 for t in tags:
    path=M/f'p11_{t}_views.csv'
    if not path.is_file():continue
    r=rows(path)
    if not 'biou'in r[0]:continue
    a=[x for x in r if x['scene']not in ('scan24','scan97')and x['source']=='True'and x['direction']=='A'];l=[x for x in a if x['size']=='large'];s=[x for x in a if x['size']=='small']
    assert len(a)==860 and len(l)==340
    p=lambda f:[avg([x for x in a if x['teacher']==m],f)for m in models]
    print(t,avg(a,'iou'),avg(a,'biou'),avg(l,'biou'),avg(s,'biou'),*p('biou'),avg(l,'iou'),avg(l,'precision'),avg(l,'recall'),*p('iou'),avg([x for x in r if x['scene']=='scan24'],'iou'))
if __name__=='__main__':report_edge(sys.argv[1:]or ['W13']+[p.stem[4:-6]for p in sorted(M.glob('p11_W14*_views.csv'))])
