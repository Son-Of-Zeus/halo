import json,random,hashlib
from pathlib import Path
import torch
import weditor.pilot as P
from weditor.tasks import ROOT,Task,save_tasks,load_net,load_mlp_run
from weditor.nets import Net

RULES=[('a','x',1,1),('b','x',-1,0),('c','x_dot',1,1),('d','theta_dot',-1,0),('e','theta',1,1)]

def rows(path): return [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]
def rel(p): return str(Path(p).relative_to(ROOT))
def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def pools():
 cn=rows(ROOT/'data/nets/cnn135/manifest.jsonl')
 cm=[json.loads(x) for x in (ROOT/'data/nets/cartpole/manifest.jsonl').read_text().splitlines()]
 ml=rows(ROOT/'data/nets/mlp/manifest.jsonl') if (ROOT/'data/nets/mlp/manifest.jsonl').exists() else []
 return {
 'cnn_train':cn[15:115],'cnn_test':cn[115:135],
 'cart_train':[r for r in cm if 10<=r['seed']<40],'cart_test':[r for r in cm if 100<=r['seed']<110],
 'mlp_test':[r for r in ml if 100<=r['seed']<120]}

def load_pool_net(kind,row):
 if kind=='cnn':return load_net(ROOT/'data/nets/cnn135'/row['file'])
 if kind=='mlp':return load_mlp_run(ROOT/'data/nets/mlp'/row['file'])
 return Net.load(ROOT/'data/nets/cartpole'/row['file'])

def one_repair(tid,arch,net,subtype,rng,out):
 layer={'cnn':{'negate':['conv2','conv3','fc1'],'scale':['conv1','conv2','conv3','fc1'],'shuffle':['conv2','conv3','fc1','fc2']},'mlp':{'negate':['fc1'],'shuffle':['fc1','fc2']}}[arch][subtype]
 la=rng.choice(layer); factor=rng.choice([.1,.2,5,10]) if subtype=='scale' else None
 old=P.PILOT_NETS;P.PILOT_NETS=ROOT/out
 try:return P.repair_task(tid,arch,net,subtype,la,rng.randrange(1<<30),factor)
 finally:P.PILOT_NETS=old

def make_mnist(kind,pool,counts,prefix,seed,out):
 rng=random.Random(seed);tasks=[];skipped=[];i=0
 for subtype,count in counts:
  for j in range(count):
   tries=0
   while tries<len(pool):
    row=pool[(i+j+tries)%len(pool)];net=load_pool_net(kind,row);nid=row.get('sha256',row.get('run_id','x'))[:8]
    tid=f'{prefix}-{kind}-{subtype}-{j:03d}-{nid}'
    try:
     if subtype in ('negate','scale','shuffle'):t=one_repair(tid,kind,net,subtype,rng,out)
     else:
      a=rng.randrange(10);b=rng.randrange(9);b+=b>=a
      old=P.PILOT_NETS;P.PILOT_NETS=ROOT/out
      try:t=P.edit_task(tid,kind,net,subtype,a,b if subtype=='redirect' else None,rng.randrange(1<<30))
      finally:P.PILOT_NETS=old
     tasks.append(t);break
    except Exception as e:
     tries+=1
     if tries>=len(pool):skipped.append({'task':tid,'error':str(e)[:200]})
   i+=1
 return tasks,skipped

def make_cart(pool,per_type,prefix,seed,out):
 rng=random.Random(seed);tasks=[];k=0
 for typ,feature,direction,forbid in RULES:
  for j in range(per_type):
   row=pool[(k+j)%len(pool)];net=load_pool_net('cartpole',row);ps=int(row['seed'])
   old=P.PILOT_NETS;P.PILOT_NETS=ROOT/out
   try:t=P.cartpole_rule_task(f'{prefix}-cart-rule{typ}-{j:03d}-s{ps}',net,feature,direction,forbid,ps,rng.randrange(1<<30))
   finally:P.PILOT_NETS=old
   tasks.append(t)
  k+=1
 return tasks

def generate(out_train='tasks/train/tasks.jsonl',out_test='tasks/test/tasks.jsonl'):
 torch.set_num_threads(1);P.PILOT_NETS.mkdir(parents=True,exist_ok=True)
 p=pools();allsk=[]
 tr,sk=make_mnist('cnn',p['cnn_train'],[('negate',80),('scale',60),('shuffle',40),('redirect',80),('remove',60)],'train',12345,'data/generated_nets/train');allsk+=sk
 tr+=make_cart(p['cart_train'],20,'train',12346,'data/generated_nets/train')
 te,sk=make_mnist('cnn',p['cnn_test'],[('negate',5),('scale',5),('shuffle',5),('redirect',5),('remove',5)],'test',22345,'data/generated_nets/test');allsk+=sk
 x,sk=make_mnist('mlp',p['mlp_test'],[('negate',5),('shuffle',5),('redirect',5),('remove',5)],'test',22346,'data/generated_nets/test');te+=x;allsk+=sk
 te+=make_cart(p['cart_test'],3,'test',22347,'data/generated_nets/test')
 save_tasks(tr,ROOT/out_train);save_tasks(te,ROOT/out_test)
 rep={'train':len(tr),'test':len(te),'skipped':allsk,'pool_counts':{k:len(v) for k,v in p.items()},'pool_sha256':{k:[r.get('sha256') for r in v] for k,v in p.items()}}
 (ROOT/'results/pool_taskgen_report.json').write_text(json.dumps(rep,indent=2,sort_keys=True))
 print(json.dumps({k:(len(v) if isinstance(v,list) else v) for k,v in rep.items() if k!='pool_sha256'},sort_keys=True))

if __name__=='__main__':generate()
