import json
from pathlib import Path
from weditor.filters import keep_trace
ROOT=Path(__file__).resolve().parent.parent

def short(x,n=420):
 x=' '.join(str(x).split())
 return x[:n]+('...' if len(x)>n else '')

def excerpt(r):
 lines=[f"task={r['task_id']} reward={r['reward']:.4f} stop={r['stop_reason']}"]
 for t in r.get('turns',[])[:4]:
  lines.append(f"turn {t['turn']} reasoning: {short(t.get('reasoning') or '',520)}")
  for c in (t.get('tool_calls') or [])[:1]: lines.append(f"tool_call {c['name']} args={short(json.dumps(c.get('args',{}),separators=(',',':')),180)}")
 for c in r.get('env_log',[])[:4]: lines.append(f"tool_result {c['name']}: {short(c.get('result'),280)}")
 return '\n'.join(lines)

rows=[json.loads(x) for x in open(ROOT/'results/pilot_runs/mistral-large-4__checklist.jsonl')]
kept=[r for r in rows if keep_trace(r)[0]]
kept.sort(key=lambda r:(r['category']!='repair',r['task_id']))
text='\n\n'.join(('===== '+r['task_id']+' =====\n'+excerpt(r)) for r in kept[:2])+'\n'
(ROOT/'results/checklist_trace_excerpts.txt').write_text(text)
print(text)
