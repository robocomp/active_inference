import csv,glob,os
for f in sorted(glob.glob('/tmp/step0/*_*.csv')):
    n=os.path.basename(f)[:-4]
    if n.startswith('frames'): continue
    t,v=n.split('_',1)
    r=[]
    try:
        for x in csv.DictReader(open(f)):
            if x.get('gn_cap') in (None,''): break
            r.append(x)
    except Exception: pass
    if not r: continue
    cap=sum(int(x['gn_cap']) for x in r); last=r[-1]
    print("%-4s %-8s n=%4d capped=%4d (%3.0f%%)  final w=%.2f d=%.2f H=%.2f std_w=%.3f"%(t,v,len(r),cap,100*cap/len(r),float(last['w']),float(last['h']),float(last['H']),float(last['std_w'])))
