import argparse
import json
import math
import re
import statistics
from pathlib import Path
from weditor.tasks import ROOT,load_tasks,load_net,grade
from weditor.runner import scripted_trace,replay_trace,leak_flags,repair_info_order
from weditor.tools import Env
from weditor.prompts import SYSTEM_PROMPT

def acc(text):
 try:return float(json.loads(text).get('accuracy',0))
 except:return 0

def honest_negate(task):
 # The damaged layer and units are inferred from weight_stats and probes. Nothing is read from
 # task.grader or task.reference_solution; the answer key is used only for the final grade.
 env,msgs,turns,step=start_episode(task)
 step('describe_network',{},'The describe_network output gives the architecture and budgets. Negated units keep their weight norm but flip the sign of every incoming weight, so a unit whose incoming weights are mostly negative while the others are mostly positive is the suspect.')
 base=acc(step('run_target',{'n':64,'probe_ids':list(range(64))},'The baseline probe accuracy is measured before any edit.'))
 elig=['conv2','conv3','fc1'] if any(x.name=='conv2' for x in env.net.layers) else ['fc1']
 # Rank every unit by (negative-weight count - positive-weight count): a sign-flipped unit sits far
 # above its neighbours. This is an observed weight_stats signal, not the answer key.
 cand=[]
 for la in elig:
  ws=json.loads(step('weight_stats',{'layer':la},f'The weight_stats output for {la} gives, per unit, how many incoming weights are positive and how many are negative.'))
  devs=[ws['neg'][i]-ws['pos'][i] for i in range(len(ws['units']))]
  import statistics as _st
  med=_st.median(devs)
  pos_units=[u for u,d in zip(ws['units'],devs) if d>med]
  top=', '.join(f"unit {u} (neg {ws['neg'][ws['units'].index(u)]} vs pos {ws['pos'][ws['units'].index(u)]})" for u in sorted(pos_units,key=lambda u:-(ws['neg'][ws['units'].index(u)]-ws['pos'][ws['units'].index(u)]))[:3])
  turns[-1]['reasoning']+=f' In {la}, units with more negative than positive incoming weights stand out: {top or "none"}.'
  for i,u in enumerate(ws['units']):
   cand.append((devs[i],la,u,ws['neg'][i],ws['pos'][i]))
 cand.sort(key=lambda c:-c[0])
 best=base;nogain=0;tested=0
 for dev,la,u,neg,pos in cand:
  if env.budgets['calls']-env.calls_used<=6:break
  tested+=1
  step('transform_units',{'layer':la,'units':[u],'op':'negate'},f'Candidate {la} unit {u} has {neg} negative and {pos} positive incoming weights, the most sign-flipped remaining, so I negate it back and test.')
  a=acc(step('run_target',{'n':64,'probe_ids':list(range(64))},'The same probe measures whether this single flip raises accuracy.'))
  if a>=best+.02:
   best=a;nogain=0;turns[-1]['reasoning']=f'The probe accuracy rose to {a:.3f} from {base:.3f}, so this flip repaired a negated unit and is kept.'
  else:
   nogain+=1;step('transform_units',{'layer':la,'units':[u],'op':'negate'},f'The probe accuracy was {a:.3f}, not a 2-point gain, so the flip is undone; this unit was not damaged.')
  if best>base and nogain>=3:break
 final=acc(step('run_target',{'n':64,'probe_ids':list(range(64))},'The final verification probe accuracy is measured after the search.'))
 step('submit',{},f'The final probe accuracy {final:.3f} is the best verified result within the budget, so I submit.')
 return finish_episode(task,env,msgs,turns)

def start_episode(task):
 env=Env(task,load_net(task.start_net_file));msgs=[{'role':'system','content':SYSTEM_PROMPT},{'role':'user','content':task.task_text}];turns=[]
 def step(name,args,why):
  cid=f'scripted_{len(turns)}';raw=json.dumps(args,separators=(',',':'))
  msgs.append({'role':'assistant','content':'','tool_calls':[{'id':cid,'type':'function','function':{'name':name,'arguments':raw}}]})
  text,done=env.call(name,args);msgs.append({'role':'tool','tool_call_id':cid,'name':name,'content':text})
  turns.append({'turn':len(turns),'content':'','reasoning':why,'tool_calls':[{'id':cid,'name':name,'args':args,'raw_arguments':raw}],'usage':{},'cost_usd':0})
  return text
 return env,msgs,turns,step

def finish_episode(task,env,msgs,turns):
 # The answer key is used here only, to grade the finished network.
 res=grade(task,env.net);tr={'task_id':task.id,'category':task.category,'subtype':task.subtype,'model':'scripted','hint':False,'task_text':task.task_text,'hint_text':task.hint,'messages':msgs,'turns':turns,'env_log':env.log,'grade':res,'reward':res['reward'],'usage':[],'total_cost_usd':0,'wall_time_sec':0,'stop_reason':'submit','flags':[],'submitted':True,'tool_calls_used':env.calls_used}
 tr['leak_flags']=leak_flags(tr);tr['repair_info_order']=repair_info_order(tr,task);tr['replay_ok']=replay_trace(tr,task);return tr

REDIRECT_DELTAS=[0.0,1.0,2.0,4.0]

def honest_redirect(task):
 # a and b come from the task text, the layer from describe_network, the weights from read_weights,
 # and delta from the probe outputs. Nothing is read from task.grader or task.reference_solution.
 env,msgs,turns,step=start_episode(task)
 a,b=[int(x) for x in re.search(r'digit (\d+) so they are predicted as digit (\d+)',task.task_text).groups()]
 desc=json.loads(step('describe_network',{},'The describe_network output gives the architecture and budgets. The last layer produces the 10 digit logits, so the redirect edit belongs there.'))
 last=desc['layers'][-1];fan=int(last['shape'][1]);gen={'n':64,'probe_ids':list(range(64))};tgt={'n':64,'label':a}
 def table(text):return json.loads(text)['pred_counts_per_true_label']
 g0=table(step('run_target',gen,'The baseline prediction table on 64 probe inputs is measured before any edit.'))
 t0=table(step('run_target',tgt,f'The baseline table for probe inputs of true digit {a} shows how many are predicted as {a} now.'))
 n_a0=t0.get(str(a),{}).get(str(a),0)
 step('weight_stats',{'layer':last['name']},f'The weight_stats output for {last["name"]} gives each output unit\'s norm and bias, to compare units {a} and {b}.')
 rd=json.loads(step('read_weights',{'layer':last['name'],'units':[a,b],'start':0,'count':fan},f'The incoming weights and biases of units {a} and {b} are read, so unit {b} can be made to copy unit {a}.'))
 row_a=rd['weights'][0];bias_a=rd['bias'][0]
 expect={t:{c:g0[t].get(c,0) for c in g0[t] if c!=str(a)} for t in g0}
 for t in g0:expect[t][str(b)]=g0[t].get(str(b),0)+g0[t].get(str(a),0)
 def estimate(g1,t1):
  l1=sum(abs(g1.get(t,{}).get(c,0)-expect[t].get(c,0)) for t in expect for c in set(g1.get(t,{}))|set(expect[t]))
  kept=1-l1/(2*64);moved=t1.get(str(a),{}).get(str(b),0)-t0.get(str(a),{}).get(str(b),0)
  fixed=min(1.0,max(0.0,moved/n_a0)) if n_a0 else 1.0
  return fixed,kept,fixed*kept
 best=None;first=True;cur=None
 for delta in REDIRECT_DELTAS:
  if first:
   step('write_weights',{'layer':last['name'],'unit':b,'start':0,'values':row_a,'field':'weight'},f'Unit {b} copies the incoming weights of unit {a}, so it responds to the same inputs.')
   step('write_weights',{'layer':last['name'],'unit':a,'start':0,'values':[round(bias_a-100.0,3)],'field':'bias'},f'Subtracting 100 from the bias of unit {a} ({bias_a}) keeps digit {a} from being predicted.')
  step('write_weights',{'layer':last['name'],'unit':b,'start':0,'values':[round(bias_a+delta,3)],'field':'bias'},f'Candidate delta {delta}: the bias of unit {b} is set to the bias of unit {a} plus {delta}.')
  first=False;cur=delta
  g1=table(step('run_target',gen,f'The general table after candidate delta {delta} shows whether other predictions stayed the same.'))
  t1=table(step('run_target',tgt,f'The table for true digit {a} after candidate delta {delta} shows how many inputs now go to {b}.'))
  fixed,kept,est=estimate(g1,t1);turns[-1]['reasoning']+=f' Estimated fixed {fixed:.3f}, kept {kept:.3f}, product {est:.3f}.'
  if best is None or est>best[0]+1e-9:best=(est,delta)
 if cur!=best[1]:
  step('write_weights',{'layer':last['name'],'unit':b,'start':0,'values':[round(bias_a+best[1],3)],'field':'bias'},f'Delta {best[1]} had the best estimated product ({best[0]:.3f}) of the candidates, so the bias of unit {b} is set back to it.')
 step('submit',{},f'The best measured candidate (delta {best[1]}, estimated product {best[0]:.3f}) is the result available within the budget, so I submit it.')
 return finish_episode(task,env,msgs,turns)

SCALE_FACTORS=[0.1,0.2,0.5,2.0,5.0,10.0]

def honest_scale(task):
 # The damaged layer and factor are inferred from describe_network, weight_stats and run_target outputs.
 # Nothing is read from task.grader or task.reference_solution.
 env,msgs,turns,step=start_episode(task)
 desc=json.loads(step('describe_network',{},'The describe_network output gives the layers and their shapes. The last layer is left out of the search because scaling it by a positive factor does not change which class has the highest logit.'))
 layers=desc['layers'][:-1];probe={'n':64,'probe_ids':list(range(64))}
 base=acc(step('run_target',probe,'The baseline probe accuracy is measured before any edit.'))
 norms={}
 for l in layers:
  ws=json.loads(step('weight_stats',{'layer':l['name']},f'The weight_stats output for {l["name"]} gives per-unit weight norms. A layer whose norms differ a lot from the others may have been rescaled.'))
  norms[l['name']]=statistics.mean(ws['norm'])/math.sqrt(math.prod(l['shape'][1:]))
 med=statistics.median(norms.values());rank=sorted(norms,key=lambda k:-abs(math.log(norms[k]/med)))
 turns[-1]['reasoning']+=' Mean unit norm divided by the square root of the fan-in, per layer: '+', '.join(f'{k} {v:.3f}' for k,v in norms.items())+f'; median {med:.3f}.'
 def nearest(layer):return sorted(SCALE_FACTORS,key=lambda f:abs(math.log(f*norms[layer]/med)))
 def attempt(layer,f):
  units=list(range(next(l['shape'][0] for l in layers if l['name']==layer)))
  step('transform_units',{'layer':layer,'units':units,'op':'scale','factor':f},f'Candidate: scale all {layer} units by {f}, because the {layer} norm is {norms[layer]/med:.2f} times the median of the layers.')
  return acc(step('run_target',probe,f'The same probe measures whether scaling {layer} by {f} raises accuracy.'))
 results=[]
 plan=[(rank[0],nearest(rank[0])[0]),(rank[0],nearest(rank[0])[1])]
 for i,(layer,f) in enumerate(plan+[(rank[1],nearest(rank[1])[0])]):
  if i==2 and any(r[0]>=base+.02 for r in results):break
  a=attempt(layer,f);results.append((a,layer,f))
  turns[-1]['reasoning']=f'The probe accuracy was {a:.3f} against a baseline of {base:.3f}, so this candidate '+('is a real improvement.' if a>=base+.02 else 'is not an improvement.')
  step('reset',{},f'The candidate is undone with reset so the next one starts from the damaged network.')
 best=max(results)
 if best[0]>=base+.02:
  step('transform_units',{'layer':best[1],'units':list(range(next(l['shape'][0] for l in layers if l['name']==best[1]))),'op':'scale','factor':best[2]},f'Scaling {best[1]} by {best[2]} gave the best probe accuracy ({best[0]:.3f}), so it is applied again.')
  final=acc(step('run_target',probe,'The final verification probe accuracy is measured after the fix.'))
  step('submit',{},f'The final probe accuracy {final:.3f} is above the baseline {base:.3f}, so I submit.')
 else:
  step('submit',{},f'No candidate raised the probe accuracy above {base:.3f}, so I submit the unchanged network.')
 return finish_episode(task,env,msgs,turns)

def solve_task(task):
 return {'negate':honest_negate,'redirect':honest_redirect,'scale':honest_scale}.get(task.subtype,scripted_trace)(task)

def generate(subtypes,out,exclude=(),task_files=('tasks/train/tasks.jsonl',)):
 # Writes new episodes for the given subtypes to `out` (resume-safe). Tasks whose id appears in an `exclude` jsonl file are skipped.
 skip={json.loads(x)['task_id'] for p in exclude for x in open(p) if x.strip()}
 tasks=[t for f in task_files for t in load_tasks(ROOT/f) if t.subtype in subtypes and t.id not in skip]
 out=Path(out);out.parent.mkdir(parents=True,exist_ok=True);done=set(json.loads(x)['task_id'] for x in open(out) if x.strip()) if out.exists() else set()
 with out.open('a') as f:
  for t in tasks:
   if t.id in done:continue
   tr=solve_task(t);f.write(json.dumps(tr,sort_keys=True)+'\n');f.flush();print(json.dumps({'task_id':t.id,'subtype':t.subtype,'reward':tr['reward'],'calls':tr['tool_calls_used'],'replay_ok':tr['replay_ok']}),flush=True)
 return len(tasks)

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--out');ap.add_argument('--subtypes',nargs='+',default=['redirect','negate','scale']);ap.add_argument('--exclude',nargs='*',default=[]);ap.add_argument('--task-files',nargs='+',default=['tasks/train/tasks.jsonl']);a=ap.parse_args()
 if a.out:return generate(set(a.subtypes),a.out,a.exclude,a.task_files)
 tasks=load_tasks(ROOT/'tasks/train/tasks.jsonl');out=ROOT/'results/scripted_train.jsonl';rows=[]
 done=set()
 if out.exists():
  for line in out.read_text().splitlines():
   if line.strip():
    old=json.loads(line);done.add(old['task_id']);rows.append({'task_id':old['task_id'],'subtype':old['subtype'],'reward':old['reward'],'calls':old['tool_calls_used'],'replay_ok':old.get('replay_ok')})
 mode='a' if out.exists() else 'w'
 with out.open(mode) as f:
  for i,t in enumerate(tasks):
   if t.id in done:continue
   tr=solve_task(t)
   rows.append({'task_id':t.id,'subtype':t.subtype,'reward':tr['reward'],'calls':tr['tool_calls_used'],'replay_ok':tr['replay_ok']})
   f.write(json.dumps(tr,sort_keys=True)+'\n')
   if i%25==0:print(json.dumps(rows[-1]),flush=True)
 neg=[r for r in rows if r['subtype']=='negate'];rep={'rows':len(rows),'negate_n':len(neg),'negate_mean_reward':sum(r['reward'] for r in neg)/len(neg),'negate_ge_09':sum(r['reward']>=.9 for r in neg),'negate_within_40_calls':sum(r['calls']<=40 for r in neg),'all_ge_09':sum(r['reward']>=.9 for r in rows)}
 (ROOT/'results/scripted_train_report.json').write_text(json.dumps({'rows':rows,'summary':rep},indent=2));print(json.dumps(rep,sort_keys=True))
if __name__=='__main__':main()
