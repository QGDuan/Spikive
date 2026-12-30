from replay import D,T,S,read,table,layout
rows=[]
for s in S:
    for t in T:
        tag=s+'_'+t;items=[]
        for native in [False,True]:
            p,m=layout(native);a=read(p/(tag+'.json'))
            items.append({i:g for i,g,*_ in a})
        for group in ('stranded','all'):
            u,v=({i for i,g in x.items() if group=='all' or g==2} for x in items)
            rows.append(dict(scene=s,teacher=t,group=group,old=len(u),native=len(v),both=len(u&v),old_only=len(u-v),native_only=len(v-u),
                old_not_missing_native=len(u-set(items[1])),native_not_missing_old=len(v-set(items[0]))))
out=[]
for s in ['all']+S:
    for group in ('stranded','all'):
        ref=[r for r in rows if (r['scene']==s or s=='all') and r['group']==group]
        out.append(dict(scene=s,teacher='all',group=group,**{k:sum(r[k] for r in ref) for k in ref[0] if type(ref[0][k]) is int}))
table(D/'metrics/overlap.csv',out+rows)
