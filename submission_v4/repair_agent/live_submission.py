import json
import re
import sqlglot
from sqlglot import exp
from pathlib import Path
from repair_agent.submission import Agent
from repair_agent.base import canonical
from repair_agent.live import review


def consistent(sql,preferred,question):
    """Reject new numeric restrictions unsupported by the question or prior SQL."""
    try:
        candidate=sqlglot.parse_one(sql,read='sqlite'); prior=sqlglot.parse_one(preferred,read='sqlite')
        kinds=(exp.EQ,exp.NEQ,exp.GT,exp.GTE,exp.LT,exp.LTE)
        supported={c.expression.this for c in prior.find_all(*kinds) if isinstance(c.expression,exp.Literal)}
        numbers={str(i) for i,w in enumerate(['zero','one','two','three','four','five','six','seven','eight','nine','ten']) if re.search(r'\b'+w+r'\b',question.lower())}
        numbers.update(re.findall(r'\b\d+(?:\.\d+)?\b',question))
        for node in candidate.find_all(*kinds):
            if not isinstance(node.expression,exp.Literal):continue
            literal=node.expression.this
            if re.fullmatch(r'\d+(?:\.\d+)?',literal) and literal not in supported|numbers:
                return False
            if node.this.find(exp.Count):
                if re.search(r'at most|no more than',question.lower()) and isinstance(node,(exp.GT,exp.GTE)):return False
                if re.search(r'at least|no fewer than',question.lower()) and isinstance(node,(exp.LT,exp.LTE)):return False
        return True
    except Exception:return False


class LiveAgent(Agent):
    def act(self,observation):
        action=super().act(observation)
        checks=[e for e in observation['history'] if e['tool']=='check']
        passing=[e for e in checks if e['observation'].get('matches_example')]
        trigger=(action['tool']=='submit' and observation['example']['row_count']==0) or (not passing and observation['remaining']<=2 and checks)
        if self.config.get('only_failed'):trigger=not passing and observation['remaining']<=2 and checks
        if self.config.get('late_only'):trigger=action['tool']=='submit' and not passing
        can_review=observation['remaining'] or (self.config.get('submit_unchecked') and not passing)
        if trigger and can_review and getattr(self,'_reviews',0)<self.config.get('max_reviews',1):
            self._reviews=getattr(self,'_reviews',0)+1
            preferred=action.get('sql',checks[-1]['sql'])
            config=dict(self.config)
            if self._reviews>1 and self.config.get('retry_thinking'):
                config.update(thinking=True,max_new_tokens=1536)
            candidate=review(observation,preferred,config)
            if candidate and self.config.get('semantic_guard') and not consistent(candidate,preferred,observation['task']['question']):
                candidate=None
            if candidate and canonical(candidate) not in {canonical(e['sql']) for e in checks}:
                self._live_candidate=candidate
                if not observation['remaining']:
                    return {'tool':'submit','sql':candidate}
                return {'tool':'check','sql':candidate}
        if getattr(self,'_live_candidate',None):
            result=next((e for e in checks if e['sql']==self._live_candidate),None)
            if result and result['observation'].get('matches_example'):
                return {'tool':'submit','sql':self._live_candidate}
        return action


def create_agent(checkpoint=None):
    return LiveAgent(json.loads(Path(checkpoint).read_text(encoding='utf8')) if checkpoint else {'original_bonus':.6})
