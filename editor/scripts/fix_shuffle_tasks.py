import json
from pathlib import Path
from weditor.tasks import ROOT,load_tasks,save_tasks,load_net,make_repair

def fix(path):
 tasks=load_tasks(path);out=[];n=0
 for t in tasks:
  if t.subtype=='shuffle':
   h=load_net(t.net_file);start=ROOT/t.start_net_file
   damaged,ref,hint,gspec=make_repair(t.id,h,t.net_file,start,'shuffle','fc2',t.seed+999000)
   t.grader={'layer':'fc2',**gspec};t.reference_solution=ref;t.hint=hint;n+=1
  out.append(t)
 save_tasks(tasks,path);print({'path':path,'fixed_shuffle':n})
if __name__=='__main__':
 fix(ROOT/'tasks/train/tasks.jsonl');fix(ROOT/'tasks/test/tasks.jsonl')
