import json
from collections import Counter, defaultdict
from pathlib import Path
from weditor.filters import keep_trace, EDIT_CALLS

ROOT=Path(__file__).resolve().parent.parent

def load(p): return [json.loads(x) for x in open(p) if x.strip()]
def mean(x): return sum(x)/len(x) if x else 0

def before_edit(r):
    n=0
    for c in r.get('env_log',[]):
        if c.get('name') in EDIT_CALLS: return n
        n+=1
    return n

def stats(rows):
    out={}
    groups=defaultdict(list)
    for r in rows: groups[f"{r.get('category')}/{r.get('subtype')}"].append(r)
    reasons=Counter()
    for r in rows:
        ok,rs=keep_trace(r); r['_keep']=ok;r['_reasons']=rs
        for x in rs: reasons[x]+=1
    for k,v in groups.items():
        out[k]={'n':len(v),'reward':mean([r.get('reward',0) for r in v]),'pass':mean([r.get('reward',0)>=.9 for r in v]),'keep':mean([r['_keep'] for r in v]),'turns':mean([len(r.get('turns',[])) for r in v]),'calls_before_edit':mean([before_edit(r) for r in v]),'cost':sum(r.get('total_cost_usd',0) for r in v)}
    overall={'n':len(rows),'reward':mean([r.get('reward',0) for r in rows]),'pass':mean([r.get('reward',0)>=.9 for r in rows]),'keep':mean([r['_keep'] for r in rows]),'turns':mean([len(r.get('turns',[])) for r in rows]),'calls_before_edit':mean([before_edit(r) for r in rows]),'cost':sum(r.get('total_cost_usd',0) for r in rows),'reasons':dict(reasons)}
    return out,overall,rows

def main():
    new=load(ROOT/'results/pilot_runs/mistral-large-4__checklist.jsonl')
    old=[r for r in load(ROOT/'results/pilot_runs/mistral-large-4__hint-off.jsonl') if r.get('category')!='compress']
    ns,no,nrows=stats(new);os,oo,orows=stats(old)
    lines=['subtype\tn\tnew_reward\told_reward\tnew_pass\told_pass\tnew_keep\told_keep\tnew_turns\told_turns\tnew_calls_before_edit\told_calls_before_edit\tnew_cost\told_cost']
    for k in sorted(ns):
        a,b=ns[k],os[k]
        lines.append('\t'.join(map(str,[k,a['n'],f"{a['reward']:.4f}",f"{b['reward']:.4f}",f"{a['pass']:.3f}",f"{b['pass']:.3f}",f"{a['keep']:.3f}",f"{b['keep']:.3f}",f"{a['turns']:.2f}",f"{b['turns']:.2f}",f"{a['calls_before_edit']:.2f}",f"{b['calls_before_edit']:.2f}",f"{a['cost']:.5f}",f"{b['cost']:.5f}"])))
    lines.append('OVERALL\t'+json.dumps({'new':no,'old':oo},sort_keys=True))
    text='\n'.join(lines)+'\n'
    (ROOT/'results/checklist_comparison.md').write_text(text)
    print(text)
    kept=[r for r in nrows if r['_keep']]
    print('kept_count',len(kept),'of',len(nrows))

if __name__=='__main__': main()
