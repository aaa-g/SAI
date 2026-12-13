import json, numpy as np
from pathlib import Path
from sai.neural import Runner
import run_benchmarks as bench
r=Runner('c');r.load()
m=r.model;t=r.tokenizer
def states(ids,tail=1):
    m.reset()
    out=[]
    for i,k in enumerate(ids):
        m.step(k)
        if i>=len(ids)-tail:out.append(list(m.hidden))
    return out
def save(name,x,y):
    np.savez('scratch_'+name+'.npz',x=np.array(x)/2**20,y=y)
    print(name,len(x),flush=True)
for name in ['arc_easy','arc_challenge','mmlu','boolq','hellaswag','winogrande','gsm8k']:
    data=bench._load_jsonl(bench.BENCH_DIR/(name+'.jsonl'),0)
    x=[];y=[]
    for item in data[100:100+(12 if name in ['hellaswag','winogrande','gsm8k'] else 24)]:
        if item['kind']=='mc_qa':
            lines=['Question: '+item['question']]+[f'{bench.LETTERS[i]}. {txt}' for i,txt in enumerate(item['choices'])]+['Answer:']
            ids=t.encode('\n'.join(lines))
        elif name=='boolq':
            ids=t.encode("Passage: "+item['passage']+"\nQuestion: "+item['question']+"?\nAnswer (Yes or No):")
        elif name=='gsm8k':
            ids=t.chat([('user','Solve the math problem step by step and write the final numeric answer after ####.\n\nQuestion: '+item['question'])])
        else:
            ids=t.encode(item['prompt']+' '+item['choices'][item['answer_index']])
        tail=12 if item['kind']=='mc_continuation' else 1
        x.extend(states(ids,tail));y.append(item.get('answer_index',0))
    save(name,x,y)
