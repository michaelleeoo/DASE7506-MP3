"""Train only LoRA A/B matrices on the 480 official training tasks."""
import os
os.environ['USE_TF']='0'
import sys,json,random,time,hashlib,math
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer,AutoModelForCausalLM
from peft import LoraConfig,get_peft_model
from repair_agent.live import messages,REPO,REVISION

root=Path.cwd()
torch.set_num_threads(4);random.seed(7506);torch.manual_seed(7506)
config={'base_repo':REPO,'revision':REVISION,'seed':7506,'epochs':3,'micro_batch':2,'gradient_accumulation':8,
        'learning_rate':.0002,'r':16,'alpha':32,'dropout':.05,'max_sequence':4096,
        'target_modules':['q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj'],
        'training_split':'train','labels':'official train_memory.jsonl gold_sql only','trainable':'LoRA A/B only','torch':torch.__version__}
out=root/'training/lora';out.mkdir(parents=True,exist_ok=True)
tok=AutoTokenizer.from_pretrained(root/'models/qwen3-0.6b',local_files_only=True,trust_remote_code=False)
rows=[json.loads(l) for l in (root/'mp3_sql/data/train.jsonl').read_text(encoding='utf8').splitlines()]
gold={x['id']:x['gold_sql'] for x in [json.loads(l) for l in (root/'mp3_sql/data/train_memory.jsonl').read_text(encoding='utf8').splitlines()]}
predictions=json.loads((root/'outputs/rank-training-1.json').read_text(encoding='utf8'))['predictions']
assert len(rows)==480 and all(x['id'].startswith('train-') for x in rows)
samples=[];truncated=0
for row,pred in zip(rows,predictions):
    assert row['id']==pred['id']
    obs={'task':{'id':row['id'],'question':row['question']},'issue_sql':row['issue_sql'],'example':row['example'],'history':pred['trace'][:-1]}
    prompt=tok.apply_chat_template(messages(obs,pred['sql']),tokenize=False,add_generation_prompt=True,enable_thinking=False)
    prefix=tok.encode(prompt,add_special_tokens=False)
    target=tok.encode('```sql\n'+gold[row['id']].strip()+'\n```'+tok.eos_token,add_special_tokens=False)
    room=config['max_sequence']-len(target)
    if len(prefix)>room:
        prefix=prefix[:512]+prefix[-(room-512):];truncated+=1
    samples.append({'ids':prefix+target,'labels':[-100]*len(prefix)+target})
config['truncated_contexts']=truncated
config['data_hashes']={name:hashlib.sha256((root/name).read_bytes()).hexdigest() for name in ['mp3_sql/data/train.jsonl','mp3_sql/data/train_memory.jsonl','outputs/rank-training-1.json']}
model=AutoModelForCausalLM.from_pretrained(root/'models/qwen3-0.6b',local_files_only=True,trust_remote_code=False,use_safetensors=True,torch_dtype=torch.bfloat16,attn_implementation='sdpa').to('cuda')
config['base_actual_parameters']=sum(p.numel() for p in model.parameters())
lora=LoraConfig(r=config['r'],lora_alpha=config['alpha'],lora_dropout=config['dropout'],bias='none',target_modules=config['target_modules'],task_type='CAUSAL_LM',revision=REVISION)
model=get_peft_model(model,lora)
model.peft_config['default'].base_model_name_or_path=REPO
model.peft_config['default'].revision=REVISION
trainable=[(n,p) for n,p in model.named_parameters() if p.requires_grad]
assert all('.lora_A.' in n or '.lora_B.' in n for n,p in trainable)
config['trainable_parameters']=sum(p.numel() for n,p in trainable)
assert config['base_actual_parameters']+config['trainable_parameters']<=1_000_000_000
model.config.use_cache=False
model.enable_input_require_grads()
model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
(out/'training-config.json').write_text(json.dumps(config,indent=2),encoding='utf8')
def collate(batch):
    width=max(len(x['ids']) for x in batch)
    return {'input_ids':torch.tensor([x['ids']+[tok.pad_token_id]*(width-len(x['ids'])) for x in batch]),
            'labels':torch.tensor([x['labels']+[-100]*(width-len(x['ids'])) for x in batch]),
            'attention_mask':torch.tensor([[1]*len(x['ids'])+[0]*(width-len(x['ids'])) for x in batch])}
loader=DataLoader(samples,batch_size=config['micro_batch'],shuffle=True,num_workers=0,collate_fn=collate,generator=torch.Generator().manual_seed(7506))
optimizer=torch.optim.AdamW([p for n,p in trainable],lr=config['learning_rate'],weight_decay=0)
total_steps=math.ceil(len(loader)/config['gradient_accumulation'])*config['epochs']
start=time.perf_counter();step=0;optimizer.zero_grad();model.train()
print('Training configuration',json.dumps(config),flush=True)
for epoch in range(config['epochs']):
    losses=[]
    for i,batch in enumerate(loader):
        batch={k:v.to('cuda') for k,v in batch.items()}
        loss=model(**batch).loss
        if not torch.isfinite(loss):raise RuntimeError('Non-finite training loss')
        losses.append(float(loss.detach()))
        (loss/config['gradient_accumulation']).backward()
        if (i+1)%config['gradient_accumulation']==0 or i+1==len(loader):
            torch.nn.utils.clip_grad_norm_([p for n,p in trainable],1)
            step+=1
            rate=config['learning_rate']*min(1,step/10)*(.5+.5*math.cos(math.pi*step/total_steps))
            for group in optimizer.param_groups:group['lr']=rate
            optimizer.step();optimizer.zero_grad()
            if step%5==0:
                entry={'step':step,'epoch':epoch+1,'loss':sum(losses[-40:])/len(losses[-40:]),'learning_rate':rate,'seconds':time.perf_counter()-start,'peak_gpu_bytes':torch.cuda.max_memory_allocated()}
                with (out/'training-log.jsonl').open('a',encoding='utf8') as stream:stream.write(json.dumps(entry)+'\n')
                print(json.dumps(entry),flush=True)
    checkpoint=out/f'epoch-{epoch+1}'
    model.save_pretrained(checkpoint,safe_serialization=True)
    print('Saved',checkpoint,flush=True)
