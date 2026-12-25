"""Recompute historical article claims into a separate verification artifact."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='2'
import json,sys,hashlib
from pathlib import Path
from collections import Counter
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from parser import canon,parse_answer,vote
files=sorted((ROOT/'results').glob('b*.jsonl'))
rows=[json.loads(l) for f in files for l in f.read_text().splitlines() if l.strip()]
assert len(rows)==len({r['gsm8k_test_idx'] for r in rows})==500
items=[]
for r in rows:
 p=[parse_answer(x['text']) for x in r['samples']];gold=canon(r['gold']);c=Counter(x for x in p if x is not None);m=max(c.values());w=[x for x,n in c.items() if n==m]
 items.append(dict(greedy=int(parse_answer(r['greedy']['text'])==gold),vote=int(vote(p,8)==gold),random=sum(x==gold for x in p)/8,averaged=float(gold in w)/len(w),oracle=int(gold in p),agreement=m))
a={k:np.array([r[k] for r in items]) for k in items[0]}
ix=np.random.default_rng(35).integers(0,500,(10000,500))
ix_follow=np.random.default_rng(20261024).integers(0,500,(10000,500),dtype=np.int32)
def stat(v,indices):return dict(estimate=float(v.mean()),ci95=np.quantile(v[indices].mean(1),[.025,.975]).tolist())
s={'n':500,'greedy':stat(a['greedy'],ix),'vote':stat(a['vote'],ix),'vote_minus_greedy':stat(a['vote']-a['greedy'],ix),'averaged_minus_random':stat(a['averaged']-a['random'],ix_follow),'random':float(a['random'].mean()),'averaged':float(a['averaged'].mean()),'oracle':int(a['oracle'].sum()),'absent':int((a['oracle']==0).sum()),'available_but_lost':int(((a['oracle']==1)&(a['vote']==0)).sum()),'vote_only':int(((a['vote']==1)&(a['greedy']==0)).sum()),'greedy_only':int(((a['vote']==0)&(a['greedy']==1)).sum()),'bands':{}}
for label,lo,hi in [('unanimous',8,8),('majority',5,7),('weak',0,4)]:
 b=a['vote'][(a['agreement']>=lo)&(a['agreement']<=hi)];n=len(b);correct=int(b.sum());p=correct/n;z=1.95996398454;d=1+z*z/n;mid=(p+z*z/(2*n))/d;half=z*((p*(1-p)/n+z*z/(4*n*n))**.5)/d
 s['bands'][label]=dict(n=n,correct=correct,accuracy=p,ci95=[mid-half,mid+half])
s['source_sha256']={str(f.relative_to(ROOT)):hashlib.sha256(f.read_bytes()).hexdigest() for f in files}
old=json.loads((ROOT/'results/summary.json').read_text());follow=json.loads((ROOT/'selection-audit/full/summary.json').read_text())
assert s['greedy']['estimate']==old['greedy']['accuracy'] and s['vote']['estimate']==old['curves']['8']['accuracy']
assert np.allclose(s['vote_minus_greedy']['ci95'],old['curves']['8']['delta_ci95'])
assert np.allclose(s['averaged_minus_random']['ci95'],follow['contrasts']['vote_8_minus_random_one']['ci95'])
assert s['bands']==follow['mechanism']['bands']
(ROOT/'verification/historical_verified_summary.json').write_text(json.dumps(s,indent=2)+'\n')
print(json.dumps({k:v for k,v in s.items() if k!='source_sha256'},indent=2))
pilot=json.loads((ROOT/'results/pilot_results.json').read_text())
s['pilot']={'n':len(pilot),'greedy_parse_failures':sum(parse_answer(x['greedy']['text']) is None for x in pilot)}
s['pilot']['greedy_parse_failure_rate']=s['pilot']['greedy_parse_failures']/s['pilot']['n']
assert s['pilot']=={'n':50,'greedy_parse_failures':1,'greedy_parse_failure_rate':.02}
(ROOT/'verification/historical_verified_summary.json').write_text(json.dumps(s,indent=2)+'\n')
