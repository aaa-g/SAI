from pathlib import Path
import numpy as np
from sai.neural import Runner
r=Runner('c');r.load();m=r.model;t=r.tokenizer
from run_benchmarks import _load_jsonl,BENCH_DIR
out=[]
for item,solution in zip(_load_jsonl(BENCH_DIR/'gsm8k.jsonl',105)[100:105],[
'3 + 5 = 8. 8 - 4 = 4.\n#### 4',
'300 + 250 = 550. 550 * 3 = 1650. 200 * 2 * 2 = 800. 1650 + 800 = 2450.\n#### 2450',
'',
'170 + 23 = 193. 20 + 13 = 33. 193 - 33 = 160.\n#### 160',
'12 * 3 / 3 = 12. 12 * 2 / 4 = 6. 12 + 6 = 18.\n#### 18']):
 if not solution:continue
 p='Solve the math problem step by step and write the final numeric answer after ####.\n\nQuestion: '+item['question']
 m.reset()
 for k in t.chat([('user',p)]):m.step(k)
 for k in t.encode(solution)+[2]:
    scores=m.scores()
    out.append((list(m.hidden),k,(max(scores)-scores[k])/2**20))
    m.step(k)
print([(t.decode([k]),round(s,1)) for h,k,s in out][:25])
import json
Path('scratch_math.json').write_text(json.dumps(out))
