"""Inference only. Reads a local pulse circuit and source-indexed synapses.
A neuron may address at most six staggered targets. One long hop per click.
No image, coordinates, teacher, prompt tables, proposals or annotations here.
"""
from pathlib import Path
import numpy as np
from native import Fast
from pulse import Network
ROOT=Path(__file__).resolve().parents[1]
def outgoing(row):
    e=row[row>0]
    return (e>>8).astype('i4')-1,(e&255).astype('f4')/255
class Neurons:
    def __init__(self,scene,net):
        self.net=Fast(Network.load(net))
        self.w={k:np.load(ROOT/'models'/f'{scene}_{k}.npy',mmap_mode='r') for k in ('top','fan')}
        self.count=np.zeros(len(self.w['fan']),dtype='u1')
    def fire(self,s,local=None,method='fan',threshold=.69):
        if s<0:return np.empty(0,'i4'),np.empty(0,'i4'),np.zeros(0,'i4')
        if local is None:local=self.net.click(int(s))[0]
        ids,w=outgoing(self.w[method][s])
        ids=ids[w>=threshold]
        self.count.fill(0)
        for j in ids:self.count[self.net.click(int(j))[0]]+=1
        self.count[local]=255
        return local,ids,self.count
    def click(self,s,method='fan',votes=1,threshold=.69):
        if not 0<=s<len(self.count):raise IndexError('seed')
        _,aim,a=self.fire(s,None,method,threshold)
        return np.flatnonzero(a>=votes).astype('i4'),aim
