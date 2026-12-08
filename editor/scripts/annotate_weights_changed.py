import json,sys
from weditor.tasks import load_tasks,load_net
from weditor.tools import Env
from weditor.eval import changed_count
path=sys.argv[1];taskpath=sys.argv[2]
tasks={t.id:t for t in load_tasks(taskpath)};rows=[json.loads(x) for x in open(path) if x.strip()]
out=[]
for r in rows:
 try:
  t=tasks[r['task_id']];start=load_net(t.start_net_file);env=Env(t,start)
  for x in r.get('env_log',[]):
   if x.get('name') in {'write_weights','transform_units','permute_units','add_units'}:env.call(x['name'],x.get('args',{}))
  r['weights_changed'],r['weights_added'],r['weights_removed']=changed_count(start,env.net)
 except Exception as e:r['weights_changed']=None
 out.append(r)
with open(path,'w') as f:
 for r in out:f.write(json.dumps(r,sort_keys=True)+'\n')
print({'rows':len(out),'annotated':sum(r.get('weights_changed') is not None for r in out)})
