"""Archive only the selected 3D ID sets for rerunning the semantic audit."""
from s11_eval import clicked,NAMES
from s11_data import *
def make(tag):
    result={};labels=[]
    for s in SC:
        for t in (*TE,'radio'):
            for i,seed,ids in clicked(s,t,tag):
                k=f'{s}-{i}-{t}'
                result[k]=ids.astype('<u4')
                result[k+'-seed']=np.asarray([seed],'<i4')
                if t=='sam1':
                    name,label=NAMES[s,i]
                    labels.append(dict(scene=s,idx=i,name=name,label=label))
    assert len(labels)==60 and len(result)==480
    csvout('audit_names',labels)
    np.savez_compressed(LOG/f's11_{tag}_id_sets.npz',**result)
if __name__=='__main__':
    for tag in sys.argv[1:]:make(tag)
