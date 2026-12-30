"""The 32-view appearance-preservation experiment remains separate from the 8-scene primary run."""
from analysis_extended import *
def run():
    scores=[]
    pmap={r['arm']:r for r in read('semantic_scan24_summary.csv')}
    for arm in ['old','control','guided','anchored']:
        r=read(f'results_{arm}_scan24.csv')
        for m in METHODS:
            subset=[x for x in r if x['method']==m]
            if not subset:continue
            assert len(subset)==32
            photos={x['view']:float(x['psnr'])for x in subset}
            scores.append(dict(arm=arm,method=m,step=int(subset[0]['step']),neurons=int(subset[0]['n_gs']),train_db=pmap.get(arm,{}).get('train',''),test_db=mean(photos.values()),**describe(subset)))
    write('anchor24',scores)
    for d in scores:
        if d['method']in ['near','same','adaptive','scale']:print(d['arm'],d['method'],d['neurons'],round(d['test_db'],3),round(d['iou'],5),d['bleed'])
if __name__=='__main__':run()
