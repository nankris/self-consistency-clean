"""Render the verified results table with the shared offline renderer."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='2'
import csv,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0, os.environ.get('TABLE2PNG_DIR', 'tig-tools'))  # optional local table renderer
from table2png import render_table
s=json.loads((ROOT/'colab/results-colab/longer-answer-verified_summary.json').read_text())
header=['Method','Correct','Accuracy','95% CI','Mean tokens','Parse failure','Truncation']
rows=[]
for key,label in [('greedy','Short greedy'),('vote8','Eight-answer vote'),('thinking_greedy','Thinking greedy')]:
 a=s['arms'][key];lo,hi=a['accuracy']['ci95']
 rows.append([label,f"{a['correct']}/500",f"{a['accuracy']['estimate']*100:.1f}%",f'{lo*100:.1f}–{hi*100:.1f}%',f"{a['mean_output_tokens']:,.1f}",f"{a['parse_failure_rate']*100:.1f}%",f"{a['truncation_rate']*100:.1f}%"])
p=ROOT/'verification/longer-answer-table.csv'
with p.open('w') as f:
 w=csv.writer(f);w.writerow(header);w.writerows(rows)
settings=dict(title='One longer thinking answer leads this comparison',subtitle='Same 500 GSM8K questions · equal maximum output allowance for thinking and voting',footnote='Question-bootstrap accuracy intervals. Vote truncation: any of eight samples hits its cap.\nVote parse failure: no sample yields an accepted answer. Actual tokens and compute are not matched.',width=1300,highlight=[3])
(ROOT/'verification/longer-answer-table-settings.json').write_text(json.dumps(settings,indent=2)+'\n')
render_table(header,rows,str(ROOT/'verification/longer-answer-results.png'),**settings)
# Retain a text source for the existing agreement figure used in the article.
h=json.loads((ROOT/'verification/historical_verified_summary.json').read_text())
with (ROOT/'verification/agreement-table.csv').open('w') as f:
 w=csv.writer(f);w.writerow(['Agreement','Questions','Correct votes','Accuracy','95% CI (%)'])
 for label,k in [('All eight agree','unanimous'),('Five to seven agree','majority'),('At most four agree','weak')]:
  b=h['bands'][k];w.writerow([label,b['n'],f"{b['correct']}/{b['n']}",f"{100*b['accuracy']:.1f}%",f"{100*b['ci95'][0]:.2f}–{100*b['ci95'][1]:.2f}"])
