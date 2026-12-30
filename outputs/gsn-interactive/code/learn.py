from pathlib import Path
import sys
from regions import SPECS,PAIRS
import transfer
import more_sfm
from binary import Graph
from extra import fixed12
from fit import gates,Evidence

def run(r):
    more_sfm.SPECS.update(SPECS)
    transfer.PAIRS.update(PAIRS)
    transfer.extract(r)
    output=r/'models'
    output.mkdir(exist_ok=True)
    net,sim=fixed12(r/'obs')
    Graph.compile(gates(net,sim>=.85)).save(output/'knn.npz')
    for topo,name in [('knn','matched'),('ray','gsn')]:
        ev=Evidence(r/'data',topo)
        Graph.compile(gates(ev.net,ev.score('votes')>=.75)).save(output/(name+'.npz'))
        if topo=='ray':
            Graph.compile(gates(ev.net,ev.score('views')>=.8)).save(output/'features.npz')
    print('FITTED',r.name)
if __name__=='__main__':run(Path(sys.argv[1]).resolve())
