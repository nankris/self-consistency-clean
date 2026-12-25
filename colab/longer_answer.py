"""Checkpointed T4 comparison of equal maximum output-token allowances."""
import os
os.environ['VLLM_USE_V1']='0'
os.environ['OMP_NUM_THREADS']='2'
import json,time,hashlib,argparse
from pathlib import Path
MODEL='Qwen/Qwen3-1.7B'
REVISION='70d244cc86ccca08cf5af4e1e306ecf908b1ad5e'
SUFFIX='\n\nSolve briefly step by step. Conclude your answer on a new line with: The answer is [number].'
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',required=True);ap.add_argument('--data',required=True);a=ap.parse_args()
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    data=Path(a.data);rows=json.loads(data.read_text());assert len(rows)==500
    import torch
    torch.set_num_threads(2)
    from vllm import LLM,SamplingParams
    import importlib.metadata
    config={'model':MODEL,'revision':REVISION,'data_sha256':hashlib.sha256(data.read_bytes()).hexdigest(),'suffix':SUFFIX,'dtype':'float16','seed':20261024,'vote_temperature':0.7,'top_p':0.95,'top_k':-1,'short_cap':512,'thinking_cap':4096,'versions':{k:importlib.metadata.version(k) for k in ['vllm','torch','transformers','numpy']}}
    meta=out/'metadata.json'
    if meta.exists():assert json.loads(meta.read_text())==config,'Configuration changed; use a new output directory.'
    else:meta.write_text(json.dumps(config,indent=2))
    llm=LLM(model=MODEL,revision=REVISION,dtype='float16',max_model_len=6144,max_num_seqs=16,gpu_memory_utilization=.85,seed=20261024,enforce_eager=True)
    tok=llm.get_tokenizer()
    def pack(x):return {'text':x.text,'tokens':len(x.token_ids),'finish_reason':x.finish_reason}
    for offset in range(0,len(rows),10):
        dest=out/f'batch_{offset:04d}.json'
        if dest.exists():continue
        previous=[json.loads(f.read_text()) for f in out.glob('batch_*.json')]
        spent=sum(x['seconds'] for x in previous)
        if previous:
            projected=spent/sum(len(x['rows']) for x in previous)*len(rows)
            if projected>7*3600:raise SystemExit('Timing pilot projects more than seven generation hours; stopped. No full-sample claim.')
        if spent>7*3600:raise SystemExit('Generation budget reached.')
        batch=rows[offset:offset+10];start=time.monotonic()
        def prompts(thinking):return [tok.apply_chat_template([{'role':'user','content':r['question']+SUFFIX}],tokenize=False,add_generation_prompt=True,enable_thinking=thinking) for r in batch]
        p=prompts(False)
        g=llm.generate(p,SamplingParams(temperature=0,max_tokens=512),use_tqdm=False)
        v=llm.generate(p,[SamplingParams(n=8,temperature=.7,top_p=.95,top_k=-1,max_tokens=512,seed=20261024+r['item_index']) for r in batch],use_tqdm=False)
        t=llm.generate(prompts(True),SamplingParams(temperature=0,max_tokens=4096),use_tqdm=False)
        scored=[dict(r,greedy=pack(x.outputs[0]),samples=[pack(z) for z in y.outputs],thinking=pack(z.outputs[0])) for r,x,y,z in zip(batch,g,v,t)]
        temp=dest.with_suffix('.tmp');temp.write_text(json.dumps({'seconds':time.monotonic()-start,'rows':scored}));temp.replace(dest)
        print('Saved',dest.name,flush=True)
if __name__=='__main__':main()
