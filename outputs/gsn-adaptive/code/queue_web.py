from stage import *
pending=list(STEPS)
while pending:
    for sc in list(pending):
        file=source(sc,'guided')/'net/models'/f'{sc}_temporal.bin'
        if not file.is_file():continue
        print('ready',sc,flush=True)
        pending.remove(sc)
        r=subprocess.run([sys.executable,'-u',str(ROOT/'webadapt_pack.py'),'pack',sc])
        print('exit',sc,r.returncode,flush=True)
    if pending:time.sleep(2)
