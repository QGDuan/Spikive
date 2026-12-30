"""Apply only the UI name after scoring. Persisted arrays and rows use the internal key."""
from pathlib import Path
import runpy,sys,os
import matplotlib as mp
mp.use('Agg')
from matplotlib.text import Text
import matplotlib.pyplot as plt
from analysis import J,M,hd,pd
def public(text):return text.replace('V0.1-M','V0.1M')
def render():
    original=Text.set_text
    def alias(self,value):
        return original(self,public(value)if isinstance(value,str)else value)
    Text.set_text=alias
    before=hd(J/'examples.csv')
    try:
        for script in ['examples.py','overview.py']:
            runpy.run_path(str(J/script),run_name='__main__')
            plt.close('all')
    finally:
        Text.set_text=original
    root=Path(sys.argv[sys.argv.index('--out')+1])if '--out'in sys.argv else J
    assert hd(root/'examples.csv')==before
    if root==J:
        src=J/'RESULTS.md'
        if 'V0.1-M'in src.read_text():src.write_text(public(src.read_text()))
        assert 'V0.1M'in src.read_text()and 'V0.1-M'not in src.read_text()
    print('Aliases applied to chart and report labels; example records unchanged.')
if __name__=='__main__':render()
