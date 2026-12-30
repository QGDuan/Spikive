"""Reuse V8's exact 215-view CUDA validator on restored V9 PLY files.
All path substitutions are process-local. No V8 files are written.
"""
import json
import render9_pack as pack
import export8_render as old
from render9_pack import ROOT,STORE,TMP,base

def views(sc,arm):
    return ROOT/f'render/{sc}/{arm}.csv'
def receipt(sc,arm):
    record=json.loads((STORE/sc/f'{arm}.json').read_text())
    record['held']=[int(x['view'])for x in base.read_csv(views(sc,arm))]
    return record

def store(path,rows):
    base.write_csv(ROOT/'metrics/render9_reload.csv',rows)
if __name__=='__main__':
    old.TEMP=TMP
    old.STORE=STORE
    old.ARMS=tuple('trust_'+t for t in base.ARMS)
    old.export=pack.export
    old.receipt=receipt
    old.views=views
    old.write_csv=store
    old.run()
