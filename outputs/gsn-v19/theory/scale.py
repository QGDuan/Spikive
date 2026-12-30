from run import *
def group2(pair):
    s,t=pair
    with tempfile.TemporaryDirectory(dir=D/'tmp')as tmp:
        d=Path(tmp)
        m=build(s,t,{'U19':meta(N/'metrics/lock')['methods']['U19']},d,[])
        (d/'meta.json').write_text(json.dumps(m))
        subprocess.run(['node',N/'theory/scale.cjs',d],check=True)
        return meta(d/'check')
with ThreadPoolExecutor(3)as pool:
    rows=list(pool.map(group2,[(s,t)for s in SCENES for t in FIELDS]))
dump(N/'theory/scale.csv',rows)
print({x:sum(r[x]for r in rows)for x in list(rows[0])[2:]})

