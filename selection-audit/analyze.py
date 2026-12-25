"""Exact subset and answer-selection diagnostics; no model inference."""
import os
for key in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']: os.environ[key]='2'
os.environ['TOKENIZERS_PARALLELISM']='false'
import sys, json, time, hashlib, itertools, resource
from pathlib import Path
from collections import Counter
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from parser import parse_answer, canon, vote
start=time.perf_counter()
pilot='--pilot' in sys.argv
out=ROOT/'selection-audit'/('pilot' if pilot else 'full'); out.mkdir(exist_ok=True)
files=sorted((ROOT/'results').glob('b*.jsonl'))
rows=[json.loads(l) for f in files for l in f.read_text().splitlines() if l.strip()]
if pilot: rows=rows[:10]
assert len({r['gsm8k_test_idx'] for r in rows})==len(rows)
def fraction(vals,gold):
    c=Counter(v for v in vals if v is not None)
    if not c:return 0.
    winners=[v for v,n in c.items() if n==max(c.values())]
    return float(gold in winners)/len(winners)
def wilson(c,n):
    p=c/n; z=1.95996398454; d=1+z*z/n
    mid=(p+z*z/(2*n))/d; half=z*((p*(1-p)/n+z*z/(4*n*n))**.5)/d
    return [mid-half,mid+half]
items=[]
for r in rows:
    gold=canon(r['gold']); p=[parse_answer(s['text']) for s in r['samples']]; assert len(p)==8
    counts=Counter(v for v in p if v is not None)
    x={'item_index':r['gsm8k_test_idx'],'gold':gold,'parsed_samples':p,'greedy':int(parse_answer(r['greedy']['text'])==gold),'observed_vote':int(vote(p,8)==gold),'random_one':sum(v==gold for v in p)/8,'oracle':int(gold in p),'agreement':max(counts.values(),default=0),'tied':sum(v==max(counts.values(),default=0) for v in counts.values())>1,'greedy_tokens':r['greedy']['tokens'],'sample_tokens':sum(s['tokens'] for s in r['samples'])}
    for k in [1,3,5,8]: x[f'vote_{k}']=float(np.mean([fraction([p[j] for j in ids],gold) for ids in itertools.combinations(range(8),k)]))
    items.append(x)
(out/'items.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in items))
n=len(items); rng=np.random.default_rng(20261024); ix=rng.integers(0,n,size=(10000,n),dtype=np.int32)
def stats(a):
    a=np.asarray(a,dtype=float)
    return {'mean':float(a.mean()),'ci95':np.quantile(a[ix].mean(axis=1),[.025,.975]).tolist()}
keys=['greedy','observed_vote','random_one','vote_1','vote_3','vote_5','vote_8','oracle']
s={'n':n,'bootstrap_resamples':10000,'seed':20261024,'metrics':{k:stats([x[k] for x in items]) for k in keys},'contrasts':{f'{a}_minus_{b}':stats([x[a]-x[b] for x in items]) for a,b in [('vote_8','random_one'),('random_one','greedy'),('vote_8','greedy'),('oracle','observed_vote'),('vote_8','observed_vote'),('vote_8','vote_5')]}}
s['mechanism']={'absent':sum(not x['oracle'] for x in items),'available_but_lost':sum(x['oracle'] and not x['observed_vote'] for x in items),'ties':sum(x['tied'] for x in items),'bands':{}}
for label,lo,hi in [('unanimous',8,8),('majority',5,7),('weak',0,4)]:
    band=[x for x in items if lo<=x['agreement']<=hi]; c=sum(x['observed_vote'] for x in band)
    s['mechanism']['bands'][label]={'n':len(band),'correct':c,'accuracy':c/len(band) if band else None,'ci95':wilson(c,len(band)) if band else None}
s['tokens']={'greedy_total':sum(x['greedy_tokens'] for x in items),'samples_total':sum(x['sample_tokens'] for x in items)}
s['tokens']['ratio']=s['tokens']['samples_total']/s['tokens']['greedy_total']
s['source_sha256']={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in files}
s['elapsed_seconds']=time.perf_counter()-start;s['peak_rss_kib']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
(out/'summary.json').write_text(json.dumps(s,indent=2));print(json.dumps(s,indent=2))
