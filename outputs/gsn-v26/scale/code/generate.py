from pathlib import Path
D=Path(__file__).resolve().parent
prev=D.parents[1]/'joint/code'
s=(prev/'extra.py').read_text().replace("J=R/'joint'","J=R/'scale'").replace("ARMS=['GlobalB','PairW','JointWB','DendWB']","ARMS=['ScaleWB']").replace('stage=1+ARMS.index(arm)','stage=3;assert arm in ARMS')
s=s.replace("gates=[float(p['offset'][0]),*p['shared'].tolist()]","gates=[0.,*p['shared'].tolist(),*p['context'].tolist()]").replace("  if stage==4:arrays.update(temporal=p['temporal'])\n",'').replace('DendWB','ScaleWB')
(D/'extra.py').write_text(s)
s=(prev/'seal.py').read_text().replace("primary='JointWB',secondary='DendWB',controls=['GlobalB','PairW','F25','F26']","primary='ScaleWB',controls=['F25','F26']").replace('DendWB','ScaleWB')
s=s[:s.index("  rule=")]+"""  rule='Post hoc joint training of pulse currents and centred receiver thresholds, using the continuous rank of endogenous response mass to interpolate compact and cross-surface support. No images, masks, clicks or categories in training. Evaluate on original 90, and separately on historical replica 46 without tuning.',
"""+s[s.index('  tags='):]
(D/'seal.py').write_text(s)
s=(prev/'joint.cjs').read_text()
s=s[:s.index('        const drive=')]+'''        const compact=Q*(1-P)*gates[1]+P*(1-Q)*gates[2]+P*Q*gates[3];
        const broad=Q*(1-P)*gates[4]+P*(1-Q)*gates[5]+P*Q*gates[6];
        const drive=(1-z)*compact+z*broad+e*plastic[ix];
        amplitude[j]=2*G/(1+Math.exp(-2*drive/G));
        corr[j]=e*(localBias[dst]+z*gates[7]+(1-u)*(1-z)*gates[8]+(1-u)*z*gates[9]);
       }
''' +s[s.index('       readout14[num14++]=j;'):]
(D/'joint.cjs').write_text(s)
(D/'forward.cjs').write_bytes((prev/'forward.cjs').read_bytes())
