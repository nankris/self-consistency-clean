"""Analyze downloaded checkpoints without loading a model."""
import sys,json
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from parser import parse_answer,canon,vote
out=Path(sys.argv[1]);rows=[r for f in sorted(out.glob('batch_*.json')) for r in json.loads(f.read_text())['rows']]
assert len(rows)==500 and len({r['item_index'] for r in rows})==500,'Full sample required'
correct=[];tokens=[];fail=[];truncated=[]
for r in rows:
    gold=canon(r['gold']);p=[parse_answer(x['text']) for x in r['samples']]
    # A truncated reasoning trace without its closing delimiter is not a final answer.
    think=parse_answer(r['thinking']['text']) if '</think>' in r['thinking']['text'] else None
    parsed=[parse_answer(r['greedy']['text']),vote(p,8),think]
    correct.append([int(x==gold) for x in parsed]);fail.append([x is None for x in parsed])
    tokens.append([r['greedy']['tokens'],sum(x['tokens'] for x in r['samples']),r['thinking']['tokens']])
    truncated.append([r['greedy']['finish_reason']=='length',any(x['finish_reason']=='length' for x in r['samples']),r['thinking']['finish_reason']=='length'])
a=np.asarray(correct);delta=a[:,2]-a[:,1];rng=np.random.default_rng(20261024)
ci=np.quantile(delta[rng.integers(0,500,(10000,500))].mean(1),[.025,.975])
s={'n':500,'arm_order':['greedy','vote8','thinking_greedy'],'accuracy':a.mean(0).tolist(),'mean_output_tokens':np.mean(tokens,0).tolist(),'parse_failure_rate':np.mean(fail,0).tolist(),'truncation_rate':np.mean(truncated,0).tolist(),'thinking_minus_vote':float(delta.mean()),'ci95':ci.tolist(),'noninferiority_supported':bool(ci[0]>-.02),'interpretation':'Equal maximum output allowance, not equal actual tokens or measured compute.'}
(out/'comparison_summary.json').write_text(json.dumps(s,indent=2));print(json.dumps(s,indent=2))
