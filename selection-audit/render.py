import os
import json,sys
from pathlib import Path
sys.path.insert(0, os.environ.get('TABLE2PNG_DIR', 'tig-tools'))  # optional local table renderer
from table2png import render_table
p=Path(__file__).resolve().parent;s=json.loads((p/'full/summary.json').read_text())
def interval(x):return f"{100*x[0]:.2f}–{100*x[1]:.2f}"
rows=[]
for label,k in [('Greedy','greedy'),('Random one of eight','random_one'),('Vote of three, averaged','vote_3'),('Vote of five, averaged','vote_5'),('Vote of eight, averaged','vote_8')]:
    m=s['metrics'][k];rows.append([label,f"{100*m['mean']:.2f}%",interval(m['ci95'])])
render_table(['Method','Accuracy','95% CI (%)'],rows,str(p/'full/accuracy.png'),title='Voting helps beyond selecting a random sample',footnote='500 questions. Subsets and tied winners averaged; question bootstrap intervals.',width=1000)
rows=[]
for label,key in [('All eight agree','unanimous'),('Five to seven agree','majority'),('At most four agree','weak')]:
    b=s['mechanism']['bands'][key];rows.append([label,str(b['n']),f"{b['correct']}/{b['n']}",f"{100*b['accuracy']:.1f}%",interval(b['ci95'])])
render_table(['Agreement','Questions','Correct votes','Accuracy','95% CI (%)'],rows,str(p/'full/agreement.png'),title='Agreement predicts accuracy, but does not guarantee it',footnote='Observed earliest-sample tie rule. Wilson intervals; descriptive groups.',width=1100)
