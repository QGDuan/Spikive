"""UI test double only. Reuse real V5 IDs for v5, distinct prefixes for other test buttons."""
from click5 import create
from serve6 import serve,METHODS
class Mock:
    def __init__(self,sc):self.engine=create(sc,4,'shared','relief')
    def clicks(self,seeds,method):
        return [x[::METHODS.index(method)+1] for x in self.engine.clicks(seeds)]
if __name__=='__main__':serve(8766,Mock)
