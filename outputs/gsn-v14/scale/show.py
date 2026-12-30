import csv,statistics as st,sys
q=list(csv.DictReader(open('old_fields.csv',encoding='utf-8-sig')))
for t in ('sam1','sam2','dinov3','radio'):
    groups={}
    for row in q:
        if row['teacher']==t:groups.setdefault((row['scene'],row['target']),[]).append(row)
    cols=sys.argv[1:]or 'd_iou d_recall a d v b cuts expanded shrunk agreement prog broad scatter R peer WT A act'.split()
    print(t,*cols)
    posts=sorted(groups.items(),key=lambda p:sum(float(r['d_iou'])for r in p[1]))
    for key,g in posts[:5]+posts[-5:]:
        print(*key,*[round(st.mean(float(r[k]) for r in g),2)for k in cols])
