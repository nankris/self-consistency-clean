"""Recompute checkpoint results without inference or changing historical artifacts."""
import os
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[key] = '2'
import hashlib
import json
import sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from parser import canon, parse_answer, vote

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    folder = ROOT / 'colab/results-colab/longer-answer'
    files = sorted(folder.glob('batch_*.json'))
    rows = [r for f in files for r in json.loads(f.read_text())['rows']]
    questions = json.loads((ROOT / 'colab/questions.json').read_text())
    expected = {r['item_index']: r for r in questions}
    assert len(rows) == len(expected) == 500
    assert len({r['item_index'] for r in rows}) == 500
    assert {r['item_index'] for r in rows} == set(expected)
    for r in rows:
        assert {k: r[k] for k in ('item_index', 'question', 'gold')} == expected[r['item_index']]
        assert len(r['samples']) == 8
    original = json.loads((ROOT / 'results/confirmatory_questions.json').read_text())
    assert {r['gsm8k_test_idx']: (r['question'], canon(r['gold'])) for r in original} == {i: (r['question'], canon(r['gold'])) for i, r in expected.items()}
    metadata = json.loads((folder / 'metadata.json').read_text())
    assert metadata['data_sha256'] == sha(ROOT / 'colab/questions.json')
    assert [r['item_index'] for r in rows] == [r['item_index'] for r in questions]
    items = []
    sample_failures = sample_truncations = 0
    for r in rows:
        gold = canon(r['gold']); assert gold is not None
        samples = [parse_answer(x['text']) for x in r['samples']]
        parsed = [parse_answer(r['greedy']['text']), vote(samples, 8), parse_answer(r['thinking']['text']) if '</think>' in r['thinking']['text'] else None]
        trunc = [r['greedy']['finish_reason'] == 'length', any(x['finish_reason'] == 'length' for x in r['samples']), r['thinking']['finish_reason'] == 'length']
        tokens = [r['greedy']['tokens'], sum(x['tokens'] for x in r['samples']), r['thinking']['tokens']]
        sample_failures += sum(x is None for x in samples)
        sample_truncations += sum(x['finish_reason'] == 'length' for x in r['samples'])
        items.append({'item_index': r['item_index'], 'correct': [int(x == gold) for x in parsed], 'parse_failure': [x is None for x in parsed], 'truncated': trunc, 'tokens': tokens})
    a = np.array([x['correct'] for x in items]); fail = np.array([x['parse_failure'] for x in items]); trunc = np.array([x['truncated'] for x in items]); tokens = np.array([x['tokens'] for x in items])
    # int64, batch-file order, and default quantile interpolation match analyze_longer.py.
    ix = np.random.default_rng(20261024).integers(0, 500, (10000, 500))
    def stats(v):
        return {'estimate': float(v.mean()), 'ci95': np.quantile(v[ix].mean(axis=1), [.025, .975]).tolist()}
    arms = {}
    for j, name in enumerate(('greedy', 'vote8', 'thinking_greedy')):
        arms[name] = dict(n=500, correct=int(a[:,j].sum()), accuracy=stats(a[:,j]), parse_failure_count=int(fail[:,j].sum()), parse_failure_rate=float(fail[:,j].mean()), truncation_count=int(trunc[:,j].sum()), truncation_rate=float(trunc[:,j].mean()), total_output_tokens=int(tokens[:,j].sum()), mean_output_tokens=float(tokens[:,j].mean()))
    contrasts = {name: stats(a[:,i]-a[:,j]) for name,i,j in [('thinking_minus_vote8',2,1), ('thinking_minus_greedy',2,0), ('vote8_minus_greedy',1,0)]}
    clean = ~fail[:,2] & ~trunc[:,2]
    rule = 'Paired 10,000-question bootstrap; support noninferiority only if lower bound of thinking minus voting exceeds -2 points.'
    assert rule in (ROOT / 'PLAN.md').read_text()
    s = {'n':500, 'bootstrap_draws':10000, 'bootstrap_seed':20261024, 'bootstrap_method':'Paired question percentile, NumPy default_rng int64 indices in sorted batch-file order; same indices for all contrasts. Arm intervals and secondary contrasts descriptive.', 'arms':arms, 'contrasts':contrasts, 'decision_rule_verbatim':rule, 'noninferiority_supported':contrasts['thinking_minus_vote8']['ci95'][0] > -.02, 'item_set':{'exact_match_questions_json':True, 'exact_match_original_evaluation':True, 'question_text_and_gold_match':True, 'data_hash_matches_metadata':True}, 'thinking_parsed_untruncated':{'n':int(clean.sum()), 'correct':int(a[clean,2].sum()), 'accuracy':float(a[clean,2].mean()), 'descriptive_only':True}, 'thinking_truncated_correct':int(a[trunc[:,2],2].sum()), 'thinking_truncated_parse_failures':int((trunc[:,2]&fail[:,2]).sum()), 'sample_level':{'n':4000,'parse_failure_count':sample_failures,'truncation_count':sample_truncations}, 'token_ratio_thinking_to_vote8':float(tokens[:,2].sum()/tokens[:,1].sum()), 'metadata':metadata, 'source_sha256':{str(p.relative_to(ROOT)):sha(p) for p in files+[folder/'metadata.json',ROOT/'colab/questions.json',ROOT/'scripts/parser.py',ROOT/'colab/analyze_longer.py']}}
    assert s['thinking_truncated_correct'] == 0
    # Compare only AFTER independent recomputation.
    prior = json.loads((folder/'comparison_summary.json').read_text())
    s['downloaded_summary_matches'] = all(np.allclose(prior[key], [arms[k][field] if field!='accuracy' else arms[k][field]['estimate'] for k in arms]) for key,field in [('accuracy','accuracy'),('mean_output_tokens','mean_output_tokens'),('parse_failure_rate','parse_failure_rate'),('truncation_rate','truncation_rate')]) and np.allclose(prior['ci95'],contrasts['thinking_minus_vote8']['ci95']) and bool(np.isclose(prior['thinking_minus_vote'],contrasts['thinking_minus_vote8']['estimate']))
    (folder.parent/'longer-answer-verified_summary.json').write_text(json.dumps(s,indent=2)+'\n')
    (ROOT/'verification/longer-answer-items.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in items))
    print(json.dumps({k:v for k,v in s.items() if k not in ('source_sha256','metadata')},indent=2))

if __name__ == '__main__':
    main()
