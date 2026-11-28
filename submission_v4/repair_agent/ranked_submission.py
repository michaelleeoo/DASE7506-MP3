import json
import sqlglot
from sqlglot import exp
from pathlib import Path
from repair_agent.live_submission import LiveAgent
from repair_agent.base import canonical
from repair_agent.judge import compare,preference


class RankedAgent(LiveAgent):
    def act(self,observation):
        action=super().act(observation)
        if self.config.get('retrieve_recovery') and action['tool']=='check' and observation['remaining']==1:
            history=observation['history']
            passing=any(e['tool']=='check' and e['observation'].get('matches_example') for e in history)
            schema=next((e['observation'] for e in history if e['tool']=='schema'),[])
            if not passing and not any(e['tool']=='retrieve' for e in history) and invalid_schema_reference(action['sql'],schema):
                return {'tool':'retrieve','query':observation['task']['question'][:2000]}
        if action['tool']!='submit':return action
        passing=[];seen=set()
        for e in observation['history']:
            if e['tool']=='check' and e['observation'].get('matches_example'):
                key=canonical(e['sql'])
                if key not in seen:seen.add(key);passing.append(e['sql'])
        if len(passing)<2:return action
        champion=action['sql'];challengers=[s for s in passing if canonical(s)!=canonical(champion)]
        available=max(0,6-getattr(self,'_reviews',0))
        for sql in challengers[:min(5,self.config.get('max_comparisons',5))]:
            if available<=0:break
            if self.config.get('bidirectional'):
                probability=preference(observation,champion,sql,self.config);available-=1
                if probability is not None and probability>=self.config.get('judge_threshold',.8) and available:
                    reverse=preference(observation,sql,champion,self.config);available-=1
                    if reverse is not None and reverse<=1-self.config.get('judge_threshold',.8):champion=sql
            else:
                if compare(observation,champion,sql,self.config):champion=sql
                available-=1
        return {'tool':'submit','sql':champion}


def invalid_schema_reference(sql,schema):
    try:
        tree=sqlglot.parse_one(sql,read='sqlite')
        if any(tree.find_all(exp.Subquery,exp.CTE)):return False
        known={t['name'].lower():{c['name'].lower() for c in t['columns']} for t in schema}
        aliases={t.alias_or_name.lower():t.name.lower() for t in tree.find_all(exp.Table)}
        if any(name and name not in known for name in aliases.values()):return True
        for c in tree.find_all(exp.Column):
            if c.table and (c.table.lower() not in aliases or c.name.lower() not in known.get(aliases[c.table.lower()],set())):
                return True
    except Exception:return True
    return False


def create_agent(checkpoint=None):
    return RankedAgent(json.loads(Path(checkpoint).read_text(encoding='utf8')) if checkpoint else {})
