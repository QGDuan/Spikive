"""Select the most consistently observed seed group and its closest supported scales. Never uses evaluation masks."""
import numpy as np
class Bank:
    def __init__(self,p):
        z=dict(np.load(p))
        self.stats=z['stats']
        self.ids=[z['ids'][a:b] for a,b in zip(z['ptr'],z['ptr'][1:])]
        self.views=z['views']
    def query(self,s):
        options=[]
        for i,ids in enumerate(self.ids):
            q=np.searchsorted(ids,s)
            if q<len(ids) and ids[q]==s:
                count,j,quality=self.stats[i]
                options.append((float(count*j*min(quality,1)),i))
        if not options:return [None,None,None]
        options.sort(key=lambda x:(-x[0],x[1]))
        ref,best=options[0]
        a=self.ids[best];ans=[None,best,None]
        for score,i in options[1:]:
            if score<.47*ref:break
            b=self.ids[i];ratio=len(b)/len(a)
            k=0 if ratio<.79 else (2 if ratio>1.26 else -1)
            if k<0 or ans[k] is not None:continue
            overlap=len(np.intersect1d(a,b,assume_unique=True))/min(len(a),len(b))
            if overlap>=.77:ans[k]=i
        return ans
