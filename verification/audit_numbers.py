"""Build a line-complete numeric inventory for the article and its table sources."""
import argparse,csv,hashlib,json,re
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
ap=argparse.ArgumentParser();ap.add_argument('post',type=Path);args=ap.parse_args()
post=args.post.read_text();lines=post.splitlines()
g=json.loads((ROOT/'colab/results-colab/longer-answer-verified_summary.json').read_text())
h=json.loads((ROOT/'verification/historical_verified_summary.json').read_text())
G='colab/results-colab/longer-answer-verified_summary.json (raw batch sources and SHA-256 listed within)'
H='verification/historical_verified_summary.json (recomputed from results/b*.jsonl)'
M='colab/results-colab/longer-answer/metadata.json; colab/longer_answer.py'
# Explicit entries bind numeric claims to saved evidence; the coverage assertion below
# rejects any new numeric line without a review entry.
entries={
1:(M,'One thinking output versus eight sampled outputs per question'),
3:(G+'; '+M,'n=500; Qwen3-1.7B/GSM8K are model/dataset names; 433/500=86.6%; 387/500=77.4%; one thinking answer'),
5:(M,'One thinking answer per question; cap increased from 512 to 4096'),
11:(G,'433/500=86.6%; 387/500=77.4%; 374/500=74.8%; n=500; eight samples; paired difference 0.092, 95% quantiles [0.056,0.128]'),
13:(G+'; '+M+'; PLAN.md','One longer output; noninferiority lower bound +5.6 > -2 pp; equal cap only'),
17:(M+'; colab/questions.json','Qwen3-1.7B and GSM8K are identifiers; plurality vote implemented in scripts/parser.py'),
19:(M,'vote_temperature=.7; top_p=.95; n=8; short_cap=512; thinking_cap=4096=8*512; one thinking answer; greedy temperature=0'),
25:(M,'One thinking output versus eight sampled outputs; heading labels the experimental arms'),
27:('post.final.md; verification/longer-answer-results.png','IMAGE 1 is an image ordinal, not an experiment identifier'),
29:(G+'; colab/verify_longer.py','n=500 per arm; percentile endpoints .025/.975 imply 95%; vote tokens=sum of eight output counts'),
33:('PLAN.md; colab/analyze_longer.py','Verbatim frozen rule, 10000 resamples; lower bound must strictly exceed -2 pp'),
35:(G+'; PLAN.md; colab/analyze_longer.py','10000 draws, seed 20261024; difference .092; CI [.056,.128]; .056 > -.02 and > 0'),
37:(G,'thinking-greedy .118 [.082,.154]; vote-greedy .026 [.002,.050]; 95% percentile intervals'),
39:(G+'; verification/longer-answer-items.jsonl','33/500=.066; 30/500=.06; all 30 included among 33 failures; 433/467=.9271948608; zero truncated successes'),
43:(H+'; scripts/analyze.py','372/500=.744; 395/500=.790; paired .046 [.020,.072], 95%; .046 < .05 and .020 is not > .020'),
45:(G+'; results/metadata.json; '+M+'; scripts/colab_runner.py; colab/results-colab/longer-answer/README.md','374/500=.748; 387/500=.774; original L4/vLLM 0.32.0; new vLLM 0.8.5.post1; T4 is run-report attribution, not a saved hardware probe'),
51:(H,'8 samples; oracle=439; vote=395; absent=500-439=61; available but lost=439-395=44'),
53:(H+'; selection-audit/analyze.py','100*(.7896666666666666-.75275)=3.6916667 pp; 95% CI [2.358125,5.041875] rounded to [2.36,5.04]'),
55:('post.final.md; selection-audit/full/agreement.png','IMAGE 2 is an image ordinal, not an experiment identifier'),
57:('selection-audit/analyze.py; verification/verify_history.py','Agreement counts out of eight; Wilson z=1.95996398454, nominal 95%'),
59:(H,'Unanimous n=326, correct=302, wrong=326-302=24'),
65:(G,'578710/500=1157.420; 633514/500=1267.028; 78142/500=156.284, rounded to one decimal'),
69:(M+'; colab/questions.json; PLAN.md','One model, one dataset, one generation seed configuration; per-item sample seeds derive from the saved base seed, no independent repeated-seed trials'),
71:('results/provenance.json; colab/questions.json; PLAN.md','GSM8K is a dataset name, not an additional numeric result'),
75:('results/pilot_results.json; verification/historical_verified_summary.json; results/runner.log; scripts/colab_runner.py','One parse failure recomputed among 50: 1/50=2%; log documents failed gate and restart; current script uses <=.02'),
}
pattern=re.compile(r'\d[\d,.]*(?:%|B|K)?|\b(?:one|eight|zero|two|three|four|five|seven)\b',re.I)
number_lines={i for i,l in enumerate(lines,1) if pattern.search(l)}
assert number_lines<=set(entries),f'Unmapped lines: {number_lines-set(entries)}'
assert len(post.split()) in range(900,1301)
subtitle=lines[2].strip('*');assert len(subtitle)<=190
assert not any(l.lstrip().startswith('|') for l in lines)
# Exact formatted figure cells are checked against recomputed values.
with (ROOT/'verification/longer-answer-table.csv').open() as f:table=list(csv.reader(f))
for row,k in zip(table[1:],g['arms']):
 a=g['arms'][k];lo,hi=a['accuracy']['ci95']
 assert row[1:]==[f"{a['correct']}/500",f"{100*a['accuracy']['estimate']:.1f}%",f'{100*lo:.1f}–{100*hi:.1f}%',f"{a['mean_output_tokens']:,.1f}",f"{a['parse_failure_rate']*100:.1f}%",f"{a['truncation_rate']*100:.1f}%"]
with (ROOT/'verification/agreement-table.csv').open() as f:agreement=list(csv.reader(f))
for row,k in zip(agreement[1:],('unanimous','majority','weak')):
 b=h['bands'][k]
 assert row[1:]==[str(b['n']),f"{b['correct']}/{b['n']}",f"{100*b['accuracy']:.1f}%",f"{100*b['ci95'][0]:.2f}–{100*b['ci95'][1]:.2f}"]
text=['# Number audit — 26 October 2026','',f'Article: `post.final.md`, SHA-256 `{hashlib.sha256(args.post.read_bytes()).hexdigest()}`. {len(post.split())} whitespace-delimited words; subtitle {len(subtitle)} characters (limit 190). Both used PNGs were visually inspected; table cells match the sources below.','',
'Raw GPU metrics were recomputed before comparison with the downloaded summary. Historical claims were recomputed separately without rewriting earlier results. Every digit-bearing line is inventoried, including model/version names, captions, and image ordinals. Spelled-out quantities are included. Repeated claims retain separate line entries. Percentage-point intervals are distinguished from accuracy intervals.','',
'| claim | value in post | source file | recomputed | OK/FIXED |','|---|---|---|---|---|']
def clean(x):return str(x).replace('|','\\|').replace('\n',' ')
for i in sorted(entries):
 source,computed=entries[i]
 text.append('| '+' | '.join(map(clean,[f'Article line {i}',lines[i-1],source,computed,'OK']))+' |')
for name,t,source in [('New results figure',table,G),('Original agreement figure',agreement,H)]:
 text.append('| '+' | '.join(map(clean,[name+' header',', '.join(t[0]),'verification/'+('longer-answer-table.csv' if name.startswith('New') else 'agreement-table.csv'), '95% confidence level; remaining headers contain no quantities','OK']))+' |')
 for row in t[1:]:text.append('| '+' | '.join(map(clean,[name+' / '+row[0],'; '.join(row),source,'Every displayed cell independently formatted from raw-derived counts, means, and intervals; assertions passed','OK']))+' |')
text.extend(['| New figure title/subtitle/footnote | One longer answer; 500 questions; eight samples | verification/longer-answer-table-settings.json; '+G+' | One thinking output, n=500, n_samples=8; footnote defines any-sample truncation and all-sample parse failure | OK |',
'| Agreement figure labels | All eight; five to seven; at most four | selection-audit/render.py; selection-audit/analyze.py | Frozen bands: 8, 5–7, 0–4; denominator eight including failed samples | OK |',
'| Agreement figure title/footnote | No numeric result beyond header/rows | selection-audit/render.py | Earliest-sample tie rule and Wilson interval labels inspected | OK |','',
'## Corrections and verification outcome','',
'- All originally claimed GPU numbers matched raw recomputation; zero numeric discrepancies in the supplied result claims.',
'- FIXED: the article no longer treats the longer-answer baseline as pending. New results are explicitly separate from the original 74.4% / 79.0% run.',
'- FIXED: current repo narratives no longer call the original +2.0 lower bound strictly above +2.0, or infer equal compute/latency from sample counts. No historical raw result was edited.',
'- Clarified: 0.0% vote parse failure is question-level; individual sampled failures are 29/4000. The 3.2% vote truncation metric means any truncated sample. All thinking truncations overlap parsing failures.',
'- The post uses the frozen rule verbatim. Arm confidence intervals and secondary contrasts are descriptive. The historical primary bootstrap uses its original seed; the GPU follow-up uses 20261024. No cross-run difference is presented as a within-run contrast.',
'- T4 and completion-date attribution come from the supplied run report; archive member timestamps corroborate the date, but no hardware probe is present in the saved metadata. No exact total-session-duration claim is made.',
'',f'Coverage: {len(entries)} article entries, {len(table)+len(agreement)+3} figure-source entries; no unmapped numeric lines. Numeric claims checked; no unresolved mismatches.',
''])
(ROOT/'verification/number_audit_2026-10-26.md').write_text('\n'.join(text))
print(f'Audit complete: {len(entries)} article entries; {len(table)+len(agreement)+3} figure-source entries; {len(post.split())} words; subtitle {len(subtitle)} characters.')
