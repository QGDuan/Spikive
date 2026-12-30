"""Publish the FP32 Dense45 ablation exactly as locked, not a label-dependent refit."""
from seal import *
lock=js(meta/'freeze.json')
assert sha((meta/'freeze.json').read_bytes())=='286d966391035a56137670fb81d2d154cbcf7acac0c7f95ed9677ff046e77837'
name='stable';link(B/'ply',R/name/'ply')
rows={}
for s,stamp in lock['items'].items():
 fn=R/'models'/s/'main.json';assert sha(fn.read_bytes())==stamp['methods']
 item=prepare(s,name,js(fn)['Dense45'],'Dense45')
 out=js(V/f'predictions/{s}.json')['methods']['Dense45']
 assert (out['codes'],out['W'],out['feature'],out['adj'])==(item['idx'],item['W'],item['feature_sha'],item['adj_sha'])
 rows[s]=item
save(meta/'stable.json',rows)
with ProcessPoolExecutor(4)as pool:list(pool.map(pack,[(s,name) for s in rows]))
