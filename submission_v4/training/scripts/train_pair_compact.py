"""Multitask LoRA: training-only pair preferences plus SQL repair retention."""
import os
os.environ['USE_TF']='0'
import sys,json,random,time,math,hashlib
from pathlib import Path
from collections import defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch,sqlglot
from transformers import AutoTokenizer,AutoModelForCausalLM
from peft import PeftModel
from repair_agent.live import messages as repair_messages,REPO,REVISION
from repair_agent.judge import messages as pair_messages

root=Path.cwd();out=root/'training/pair-lora-compact';out.mkdir(parents=True,exist_ok=True)
torch.set_num_threads(4);random.seed(7507);torch.manual_seed(7507);torch.cuda.set_per_process_memory_fraction(.4)
tok=AutoTokenizer.from_pretrained(root/'models/qwen3-0.6b',local_files_only=True,trust_remote_code=False)
rows=[json.loads(l) for l in (root/'mp3_sql/data/train.jsonl').read_text(encoding='utf8').splitlines()]
pred=json.loads((root/'outputs/rank-training-1.json').read_text(encoding='utf8'))['predictions']
gold={x['id']:x['gold_sql'] for x in [json.loads(l) for l in (root/'mp3_sql/data/train_memory.jsonl').read_text(encoding='utf8').splitlines()]}
observations={r['id']:{'task':{'id':r['id'],'question':r['question']},'issue_sql':r['issue_sql'],'example':r['example'],'history':p['trace'][:-1]} for r,p in zip(rows,pred)}
assert len(observations)==480 and all(k.startswith('train-') for k in observations)
samples=[]
def add(messages,target,kind):
    prefix=tok.encode(tok.apply_chat_template(messages,tokenize=False,add_generation_prompt=True,enable_thinking=False),add_special_tokens=False)
    answer=tok.encode(target+tok.eos_token,add_special_tokens=False)
    room=1536-len(answer)
    if len(prefix)>room:prefix=prefix[:512]+prefix[-(room-512):]
    samples.append((prefix+answer,[-100]*len(prefix)+answer,kind))
for r,p in zip(rows,pred):add(repair_messages(observations[r['id']],p['sql']),'```sql\n'+gold[r['id']].strip()+'\n```','sql')
groups=defaultdict(dict)
raw=json.loads((root/'outputs/rank-training-samples.json').read_text(encoding='utf8'))
for row in raw:
    assert row['id'].startswith('train-')
    if row['x'][3]:groups[row['id']][row['sql']]=row
informative=0;pair_count=0
for task,group in groups.items():
    positive=[x for x in group.values() if x['y']];negative=[x for x in group.values() if not x['y']]
    if not positive or not negative:continue
    informative+=1
    for p in positive:
        for n in negative:
            pair_count+=1
            for pretty in [False,True]:
                a,b=p['sql'],n['sql']
                if pretty:
                    try:a=sqlglot.parse_one(a,read='sqlite').sql(dialect='sqlite',pretty=True);b=sqlglot.parse_one(b,read='sqlite').sql(dialect='sqlite',pretty=True)
                    except Exception:pass
                add(pair_messages(observations[task],a,b),'A','pair')
                add(pair_messages(observations[task],b,a),'B','pair')
model=AutoModelForCausalLM.from_pretrained(root/'models/qwen3-0.6b',local_files_only=True,trust_remote_code=False,use_safetensors=True,torch_dtype=torch.bfloat16,attn_implementation='sdpa').to('cuda')
model=PeftModel.from_pretrained(model,root/'training/lora/epoch-3',is_trainable=True,local_files_only=True)
trainable=[(n,p) for n,p in model.named_parameters() if p.requires_grad]
assert all('.lora_A.' in n or '.lora_B.' in n for n,p in trainable)
config={'base_repo':REPO,'revision':REVISION,'starting_adapter':'training/lora/epoch-3','seed':7507,'epochs':2,'micro_batch':1,'gradient_accumulation':16,'learning_rate':.0001,
        'max_sequence':1536,'gpu_memory_fraction':.4,'unique_training_tasks':480,'informative_pair_tasks':informative,'unique_pairs':pair_count,'sql_examples':480,'pair_examples':len(samples)-480,
        'trainable_parameters':sum(p.numel() for n,p in trainable),'actual_parameters':sum(p.numel() for p in model.parameters()),
        'label_source':'Official training-only three-instance scores; no validation/test labels',
        'data_hashes':{name:hashlib.sha256((root/name).read_bytes()).hexdigest() for name in ['outputs/rank-training-samples.json','mp3_sql/data/train_memory.jsonl']}}
(out/'training-config.json').write_text(json.dumps(config,indent=2),encoding='utf8')
model.peft_config['default'].base_model_name_or_path=REPO;model.peft_config['default'].revision=REVISION
model.config.use_cache=False;model.enable_input_require_grads();model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False});model.train()
optimizer=torch.optim.AdamW([p for n,p in trainable],lr=config['learning_rate'],weight_decay=0)
total_steps=math.ceil(len(samples)/16)*2;step=0;start=time.perf_counter();optimizer.zero_grad()
print(json.dumps(config),flush=True)
for epoch in range(2):
    random.shuffle(samples);losses=[]
    for i,(ids,labels,kind) in enumerate(samples):
        inputs=torch.tensor([ids],device='cuda');target=torch.tensor([labels],device='cuda')
        loss=model(input_ids=inputs,labels=target,attention_mask=torch.ones_like(inputs)).loss
        if not torch.isfinite(loss):raise RuntimeError('Non-finite loss')
        losses.append(float(loss.detach()));(loss/16).backward()
        if (i+1)%16==0 or i+1==len(samples):
            torch.nn.utils.clip_grad_norm_([p for n,p in trainable],1);step+=1
            rate=.0001*min(1,step/5)*(.5+.5*math.cos(math.pi*step/total_steps))
            for group in optimizer.param_groups:group['lr']=rate
            optimizer.step();optimizer.zero_grad()
            if step%5==0:
                entry={'step':step,'epoch':epoch+1,'loss':sum(losses[-80:])/len(losses[-80:]),'seconds':time.perf_counter()-start,'peak_gpu_bytes':torch.cuda.max_memory_allocated()}
                with (out/'training-log.jsonl').open('a',encoding='utf8') as stream:stream.write(json.dumps(entry)+'\n')
                print(json.dumps(entry),flush=True)
    model.save_pretrained(out/f'epoch-{epoch+1}',safe_serialization=True)
    print('Saved',out/f'epoch-{epoch+1}',flush=True)
