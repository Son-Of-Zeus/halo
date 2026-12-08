import json
from pathlib import Path
from weditor.tasks import ROOT,load_tasks,load_net,grade
from weditor.runner import scripted_trace,replay_trace,leak_flags,repair_info_order
from weditor.tools import Env
from weditor.prompts import SYSTEM_PROMPT

def acc(text):
 try:return float(json.loads(text).get('accuracy',0))
 except:return 0

def honest_negate(task):
 env=Env(task,load_net(task.start_net_file));msgs=[{'role':'system','content':SYSTEM_PROMPT},{'role':'user','content':task.task_text}];turns=[]
 def step(name,args,why):
  cid=f'scripted_{len(turns)}';raw=json.dumps(args,separators=(',',':'))
  msgs.append({'role':'assistant','content':'','tool_calls':[{'id':cid,'type':'function','function':{'name':name,'arguments':raw}}]})
  text,done=env.call(name,args);msgs.append({'role':'tool','tool_call_id':cid,'name':name,'content':text})
  turns.append({'turn':len(turns),'content':'','reasoning':why,'tool_calls':[{'id':cid,'name':name,'args':args,'raw_arguments':raw}],'usage':{},'cost_usd':0})
  return text
 step('describe_network',{},'The describe_network output gives the architecture and budgets.')
 base=acc(step('run_target',{'n':64,'probe_ids':list(range(64))},'The baseline probe accuracy is measured before any edit.'))
 elig=['conv2','conv3','fc1'] if any(x.name=='conv2' for x in env.net.layers) else ['fc1']
 for la in elig:step('weight_stats',{'layer':la},f'The weight_stats output for {la} inspects a candidate layer without using hidden damage information.')
 best=base;nogain=0
 for la in elig:
  for u in range(env.net.layer(la).weight.shape[0]):
   if env.budgets['calls']-env.calls_used<=6:breakflag=True;break
   before=acc(step('run_target',{'n':64,'probe_ids':list(range(64))},f'Before candidate {la} unit {u}, the same probe accuracy is {before:.3f}.')) if False else None
   step('transform_units',{'layer':la,'units':[u],'op':'negate'},f'I test candidate {la} unit {u} because it is next in the fixed search order.')
   a=acc(step('run_target',{'n':64,'probe_ids':list(range(64))},'The same probe measures whether this single flip raises accuracy.'))
   if a>=best+.02:
    best=a;nogain=0;turns[-1]['reasoning']=f'The probe accuracy rose to {a:.3f}, so this candidate flip is kept.'
   else:
    nogain+=1;step('transform_units',{'layer':la,'units':[u],'op':'negate'},f'The probe accuracy was {a:.3f}, below the 2-point improvement rule, so the flip is undone.')
   if best>base and nogain>=3:break
  if env.budgets['calls']-env.calls_used<=6 or (best>base and nogain>=3):break
 final=acc(step('run_target',{'n':64,'probe_ids':list(range(64))},f'The final verification probe accuracy is measured after the search.'))
 step('submit',{},f'The final probe accuracy {final:.3f} is the best verified result available within the budget.')
 res=grade(task,env.net);tr={'task_id':task.id,'category':task.category,'subtype':task.subtype,'model':'scripted','hint':False,'task_text':task.task_text,'hint_text':task.hint,'messages':msgs,'turns':turns,'env_log':env.log,'grade':res,'reward':res['reward'],'usage':[],'total_cost_usd':0,'wall_time_sec':0,'stop_reason':'submit','flags':[],'submitted':True,'tool_calls_used':env.calls_used}
 tr['leak_flags']=leak_flags(tr);tr['repair_info_order']=repair_info_order(tr,task);tr['replay_ok']=replay_trace(tr,task);return tr

def main():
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
   tr=honest_negate(t) if t.subtype=='negate' else scripted_trace(t)
   rows.append({'task_id':t.id,'subtype':t.subtype,'reward':tr['reward'],'calls':tr['tool_calls_used'],'replay_ok':tr['replay_ok']})
   f.write(json.dumps(tr,sort_keys=True)+'\n')
   if i%25==0:print(json.dumps(rows[-1]),flush=True)
 neg=[r for r in rows if r['subtype']=='negate'];rep={'rows':len(rows),'negate_n':len(neg),'negate_mean_reward':sum(r['reward'] for r in neg)/len(neg),'negate_ge_09':sum(r['reward']>=.9 for r in neg),'negate_within_40_calls':sum(r['calls']<=40 for r in neg),'all_ge_09':sum(r['reward']>=.9 for r in rows)}
 (ROOT/'results/scripted_train_report.json').write_text(json.dumps({'rows':rows,'summary':rep},indent=2));print(json.dumps(rep,sort_keys=True))
if __name__=='__main__':main()
