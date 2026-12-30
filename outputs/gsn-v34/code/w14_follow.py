from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import time,subprocess
H=Path(__file__).resolve().parents[1]
def run(s):
 p=H/'w14/check'/('d_'+s+'.json')
 while not p.is_file():time.sleep(2)
 subprocess.run(['node',str(H/'code/w14_try.cjs'),'d_'+s],check=True)
if __name__=='__main__':
 with ThreadPoolExecutor(4)as pool:list(pool.map(run,(H/'code/targets.txt').read_text().split()))
