"""Recreate train-only causal feedback and candidate labels, never test labels."""
import sys,json,importlib.util
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from mp3_sql.common import load_bank,digest,PROTOCOL,BUDGET,write_json
from mp3_sql.environment import Tools,rollout
from mp3_sql.score import load_cases,score_document
from repair_agent.features import features

path=Path(__file__).with_name('training_snapshot.py')
spec=importlib.util.spec_from_file_location('training_snapshot',path);snapshot=importlib.util.module_from_spec(spec);spec.loader.exec_module(snapshot)
class Select(snapshot.RepairAgent):
    def act(self,obs):
        action=super().act(obs)
        if action['tool']=='submit':
            checks=[e for e in obs['history'] if e['tool']=='check']
            return {'tool':'submit','sql':checks[self.config['index']%len(checks)]['sql']}
        return action
rows,manifest,folder=load_bank('train');cases,case_root=load_cases('train',folder)
assert len(rows)==480 and all(r['id'].startswith('train-') for r in rows)
samples=[]
for index in range(8):
    tools=Tools(folder,manifest)
    with ThreadPoolExecutor(max_workers=4) as pool:
        predictions=list(pool.map(lambda row:rollout(row,tools,Select({'original_bonus':.6,'index':index})),rows))
    document={'protocol':PROTOCOL,'split':'train','budget':BUDGET,'bank_sha256':digest(folder/'train.jsonl'),'manifest_sha256':digest(folder/'manifest.json'),'predictions':predictions}
    write_json(f'outputs/rank-training-{index}.json',document)
    score=score_document(document,rows,manifest,folder,cases,case_root)
    write_json(f'outputs/rank-training-{index}-score.json',score)
    for row,pred,result in zip(rows,predictions,score['per_question']):
        obs={'task':{'question':row['question']},'issue_sql':row['issue_sql'],'example':row['example'],'history':pred['trace'][:-1]}
        samples.append({'id':row['id'],'sql':pred['sql'],'x':features(pred['sql'],obs),'y':int(result['passed'])})
    write_json('outputs/rank-training-samples.json',samples)
    print(index,score['correct'],flush=True)
