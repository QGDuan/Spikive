"""Use the immutable V34 archive checks. Only the HTTP version is different."""
from baseline import *
digest=sha;H=O/'gsn-v34';Q=O/'gsn-v32c-release'
from urllib.request import build_opener,ProxyHandler
import importlib.util
p=H/'origin14/code/accept.py'
spec=importlib.util.spec_from_file_location('original14',p)
a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)
op=build_opener(ProxyHandler({}))
def get(k):
    with op.open('http://127.0.0.1:8793/'+k,timeout=15)as r:
        assert r.status==200 and r.headers['X-GSN-Release']=='gsn-v32c-release'
        data=r.read()
        assert digest(data)==js(Q/'release.json')['sha'][k]
        return data
a.get=get;sys.argv=[str(p),'--live'];a.check()
assets=js(Q/'release.json')['sha']
assert all(digest(get(k))==assets[k] for k in ['worker29.js','boot33.js','plans30.js','play29.js','index.html'])
print('Original live core + direct W14 release verified.')

