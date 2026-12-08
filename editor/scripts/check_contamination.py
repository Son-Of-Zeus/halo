import json,hashlib
from pathlib import Path
R=Path(__file__).resolve().parent.parent
def tasks(p):return [json.loads(x) for x in open(p) if x.strip()]
def sha(p):return hashlib.sha256((R/p).read_bytes()).hexdigest()
tr=tasks(R/'tasks/train/tasks.jsonl');te=tasks(R/'tasks/test/tasks.jsonl')
sh_tr={sha(t['net_file']) for t in tr};sh_te={sha(t['net_file']) for t in te}
ids_tr={t['id'] for t in tr};ids_te={t['id'] for t in te}
def key(t):
 g=t['grader'];keep={k:v for k,v in g.items() if k in ('layer','units','factor','order','a','b','feature','direction','threshold','forbidden_action')}
 return (sha(t['net_file']),json.dumps(keep,sort_keys=True))
pairs_tr={key(t) for t in tr};pairs_te={key(t) for t in te}
out={'train_tasks':len(tr),'test_tasks':len(te),'network_sha_overlap':sorted(sh_tr&sh_te),'task_id_overlap':sorted(ids_tr&ids_te),'spec_pair_overlap_count':len(pairs_tr&pairs_te),'ok':not(sh_tr&sh_te) and not(ids_tr&ids_te) and not(pairs_tr&pairs_te)}
print(json.dumps(out,indent=2,sort_keys=True));(R/'results/contamination_check.json').write_text(json.dumps(out,indent=2,sort_keys=True))
raise SystemExit(0 if out['ok'] else 1)
