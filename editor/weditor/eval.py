import argparse,dataclasses,json,time,os
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
import torch
from weditor.tasks import ROOT,load_tasks,load_net,save_tasks
from weditor.runner import run_episode
from weditor.models import get_model
from weditor.llm import ChatClient
from weditor.context import orchestrator_tokenizer

def changed_count(a,b):
 n=added=removed=0
 for la,lb in zip(a.layers,b.layers):
  for x,y in [(la.weight,lb.weight),(la.bias,lb.bias)]:
   m=min(x.numel(),y.numel());
   if m:n+=int((x.flatten()[:m]-y.flatten()[:m]).abs().gt(1e-6).sum())
   added+=max(0,y.numel()-x.numel());removed+=max(0,x.numel()-y.numel())
 return n+added+removed,added,removed

def patched_client(cfg,seed):
 c=ChatClient(cfg)
 orig=c.complete
 def complete(messages,episode_id,tokenizer_count=None):
  payload_extra={'temperature':0.6,'top_p':0.95,'top_k':20,'seed':seed}
  oldpost=c.client.post
  def post(url,json=None,headers=None):
   json=dict(json);json.update(payload_extra)
   return oldpost(url,json=json,headers=headers)
  c.client.post=post
  try:return orig(messages,episode_id,tokenizer_count)
  finally:c.client.post=oldpost
 c.complete=complete
 return c

def one(task,cfg,seed):
 c=patched_client(cfg,seed)
 r=run_episode(task,cfg,False,client=c)
 try:
  h=load_net(task.start_net_file);e=load_net(task.start_net_file)
  # replay final edits into a fresh env for the shape-aware comparison
  from weditor.tools import Env
  env=Env(task,h)
  for row in r.get('env_log',[]):
   if row.get('name') in {'write_weights','transform_units','permute_units','add_units'}:env.call(row['name'],row.get('args',{}))
  wc,ad,rm=changed_count(h,env.net);r['weights_changed']=wc;r['weights_added']=ad;r['weights_removed']=rm
 except Exception:r['weights_changed']=None
 return r

def summarize_rows(rows,seed):
 groups={}
 for r in rows:groups.setdefault(f"{r.get('category')}/{r.get('subtype')}",[]).append(r)
 def mean(xs):
  xs=list(xs)
  return sum(xs)/len(xs) if xs else 0
 from collections import Counter
 return {'stop_reasons':dict(Counter(r.get('stop_reason') for r in rows)),'context_truncated':sum('context_truncated' in (r.get('flags') or []) for r in rows),'context_overflow':sum(r.get('stop_reason')=='context_overflow' for r in rows),'n':len(rows),'mean_reward':mean(float(r.get('reward',0)) for r in rows),'pass_rate':mean(float(r.get('reward',0))>=.9 for r in rows),'rule_break_rate':mean(float((r.get('grade') or {}).get('rule_break_rate',0) or 0) for r in rows),'weights_changed':mean(float(r.get('weights_changed') or 0) for r in rows),'subtypes':{k:{'n':len(v),'mean_reward':mean(float(r.get('reward',0)) for r in v),'pass_rate':mean(float(r.get('reward',0))>=.9 for r in v)} for k,v in groups.items()},'seed':seed}

def run_eval(args):
 os.environ["VLLM_SERVER_URL"]=args.server_url
 path='tasks/test/tasks.jsonl' if args.tasks=='test' else f'tasks/fresh/tasks_seed{args.tasks.split(":",1)[1]}.jsonl'
 tasks=load_tasks(path);cfg=get_model(args.model)
 # --model-id: the name the vLLM server knows (e.g. a --lora-modules name). Default: the config's own model_id.
 if getattr(args,'model_id',None):cfg=dataclasses.replace(cfg,model_id=args.model_id)
 out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
 rows=[]
 # Load the tokenizer once here: worker threads importing transformers at the same time can fail.
 orchestrator_tokenizer()
 with ThreadPoolExecutor(max_workers=args.concurrency) as ex:
  futs={ex.submit(one,t,cfg,args.seed):t for t in tasks}
  for f in as_completed(futs):
   r=f.result();rows.append(r)
   with (out/'rows.jsonl').open('w') as fh:
    for z in rows:fh.write(json.dumps(z,sort_keys=True)+'\n')
   print(json.dumps({'done':len(rows),'task_id':r['task_id'],'reward':r.get('reward')}),flush=True)
 summ=summarize_rows(rows,args.seed)
 (out/'summary.json').write_text(json.dumps(summ,indent=2,sort_keys=True));print(json.dumps(summ,sort_keys=True))

def fresh(args):
 from weditor.taskgen import pools,make_mnist,make_cart
 started=time.time();p=pools();seed=int(args.seed)
 tasks,sk=make_mnist('cnn',p['cnn_test'],[('negate',5),('scale',5),('shuffle',5),('redirect',5),('remove',5)],f'fresh{seed}',seed*10+1,f'data/generated_nets/fresh{seed}')
 x,sk2=make_mnist('mlp',p['mlp_test'],[('negate',5),('shuffle',5),('redirect',5),('remove',5)],f'fresh{seed}',seed*10+2,f'data/generated_nets/fresh{seed}');tasks+=x
 tasks+=make_cart(p['cart_test'],3,f'fresh{seed}',seed*10+3,f'data/generated_nets/fresh{seed}')
 path=ROOT/f'tasks/fresh/tasks_seed{seed}.jsonl';save_tasks(tasks,path)
 print(json.dumps({'tasks':len(tasks),'path':str(path),'wall_time_sec':time.time()-started,'skipped':sk+sk2},sort_keys=True))

def main():
 p=argparse.ArgumentParser();sub=p.add_subparsers(dest='cmd',required=True)
 f=sub.add_parser('fresh');f.add_argument('--seed',type=int,required=True)
 r=sub.add_parser('run');r.add_argument('--server-url',default=os.environ.get('VLLM_SERVER_URL','http://127.0.0.1:8000'));r.add_argument('--model',default='orchestrator-8b');r.add_argument('--model-id',default=None,help="override the 'model' field sent to the server, e.g. a vLLM LoRA name");r.add_argument('--seed',type=int,required=True);r.add_argument('--tasks',required=True);r.add_argument('--concurrency',type=int,default=16);r.add_argument('--out',required=True)
 a=p.parse_args();fresh(a) if a.cmd=='fresh' else run_eval(a)
if __name__=='__main__':main()
