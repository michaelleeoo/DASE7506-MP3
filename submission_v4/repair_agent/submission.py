import json
import re
import sqlglot
from sqlglot import exp
from pathlib import Path
from repair_agent.base import RepairAgent, canonical, variants
from repair_agent.features import features,tree_score
from repair_agent.semantic import lookups,join_variants

_MODEL = None


class Agent(RepairAgent):
    def act(self, observation):
        history=observation['history']
        schema=next((e['observation'] for e in history if e['tool']=='schema'),None)
        if self.config.get('adaptive_results') and schema and history and observation['remaining']:
            last=history[-1]
            tested={canonical(e['sql']) for e in history if e['tool']=='check'}
            pool_complete=hasattr(self,'_pool') and set(self._pool[0])<=tested
            has_passing=any(e['tool']=='check' and e['observation'].get('matches_example') for e in history)
            if pool_complete and not has_passing and last['tool']=='check' and last['observation'].get('ok'):
                t=sqlglot.parse_one(last['sql'],read='sqlite');changed=False
                for eq in t.find_all(exp.EQ):
                    if isinstance(eq.expression,exp.Literal) and eq.expression.is_string:
                        text=eq.expression.this
                        if re.fullmatch(r'\d+(?:\.\d+)?',text):
                            eq.set('this',exp.Cast(this=eq.this.copy(),to=exp.DataType.build('REAL')));eq.set('expression',exp.Literal.number(text))
                        else:
                            eq.set('this',exp.Lower(this=eq.this.copy()));eq.set('expression',exp.Lower(this=eq.expression.copy()))
                        changed=True
                sql=t.sql(dialect='sqlite')
                if changed and canonical(sql) not in tested:return {'tool':'check','sql':sql}
        if (self.config.get('semantic_lookups') or self.config.get('extra_semantics')) and schema and not hasattr(self,'_pool'):
            hint=next((e['observation'] for e in history if e['tool']=='repair_hint'),[])
            # Build the normal pool, then add independently derived simple lookups.
            super().act(observation)
            if hasattr(self,'_pool'):
                unique,votes=self._pool
                for sql in (lookups(observation,schema,hint+[observation['issue_sql']]) if self.config.get('semantic_lookups') else []):
                    key=canonical(sql); unique.setdefault(key,sql); votes[key]=4.5
                if self.config.get('extra_semantics'):
                    for s in list(unique.values()):
                        for sql in join_variants(s,observation['task']['question'],schema,self.config.get('drop_unused_root',False)):
                            key=canonical(sql);unique.setdefault(key,sql);votes[key]=max(votes[key],votes[canonical(s)]+.1)
        if self.config.get('adaptive_errors') and schema and history and observation['remaining']:
            last=history[-1]
            tested={canonical(e['sql']) for e in history if e['tool']=='check'}
            pool_complete=hasattr(self,'_pool') and set(self._pool[0]) <= tested
            has_passing=any(e['tool']=='check' and e['observation'].get('matches_example') for e in history)
            if pool_complete and not has_passing and last['tool']=='check' and last['observation'].get('error'):
                tested={canonical(e['sql']) for e in history if e['tool']=='check'}
                for sql in variants(last['sql'],observation,schema):
                    if canonical(sql) not in tested:
                        return {'tool':'check','sql':sql}
        action=super().act(observation)
        if action['tool']!='submit': return action
        if self.config.get('empty_probe') and observation['example']['row_count']==0:
            if hasattr(self,'_empty_probe'):
                probe_sql,source,column=self._empty_probe
                event=next((e for e in history if e['tool']=='execute' and e['sql']==probe_sql),None)
                if event and observation['remaining']:
                    values=[r[0] for r in event['observation'].get('rows',[]) if isinstance(r[0],str)]
                    t=sqlglot.parse_one(source,read='sqlite'); changed=False
                    for node in t.find_all(exp.EQ,exp.In):
                        if not isinstance(node.this,exp.Column) or node.this.name!=column:continue
                        literals=[node.expression] if isinstance(node,exp.EQ) else node.expressions
                        actual=[v for v in values if re.search(r'\b'+re.escape(v.lower())+r'\b',observation['task']['question'].lower())]
                        if isinstance(node,exp.In) and literals and all(isinstance(v,exp.Literal) and re.fullmatch(r'\d\d?:\d\d',v.this) for v in literals) and len(actual)==len(literals):
                            node.set('expressions',[exp.Literal.string(v) for v in actual]);changed=True
                        else:
                            for literal in literals:
                                if not isinstance(literal,exp.Literal) or not literal.is_string:continue
                                matches=[v for v in values if v.lower()==literal.this.lower()]
                                if len(matches)==1 and matches[0]!=literal.this:
                                    literal.set('this',matches[0]);changed=True
                    sql=t.sql(dialect='sqlite')
                    tested={canonical(e['sql']) for e in history if e['tool']=='check'}
                    if changed and canonical(sql) not in tested:return {'tool':'check','sql':sql}
            elif observation['remaining']>=2:
                try:
                    t=sqlglot.parse_one(action['sql'],read='sqlite')
                    aliases={x.alias_or_name.lower():x.name for x in t.find_all(exp.Table)}
                    for node in t.find_all(exp.EQ,exp.In):
                        literals=[node.expression] if isinstance(node,exp.EQ) else node.expressions
                        if isinstance(node.this,exp.Column) and any(isinstance(v,exp.Literal) and v.is_string for v in literals):
                            owner=aliases.get(node.this.table.lower())
                            if not owner:
                                owner=next((tab['name'] for tab in schema or [] if any(c['name'].lower()==node.this.name.lower() for c in tab['columns'])),None)
                            if owner:
                                sql=exp.select(exp.column(node.this.name)).distinct().from_(owner).limit(30).sql(dialect='sqlite')
                                if not any(e['tool']=='execute' and e['sql']==sql for e in history):
                                    self._empty_probe=(sql,action['sql'],node.this.name)
                                    return {'tool':'execute','sql':sql}
                except Exception:pass
        checks=[e for e in observation['history'] if e['tool']=='check']
        if 'selection_index' in self.config:
            return {'tool':'submit','sql':checks[self.config['selection_index']%len(checks)]['sql']}
        global _MODEL
        if self.config.get('rank_weight',0):
            if _MODEL is None:
                _MODEL=json.loads((Path(__file__).parent/self.config.get('rank_model','ranker.json')).read_text(encoding='utf8'))
            passing=[e['sql'] for e in checks if e['observation'].get('matches_example')]
            if len(passing)>1:
                preferred=canonical(action['sql'])
                chosen=max(passing,key=lambda s:tree_score(_MODEL,features(s,observation))*self.config['rank_weight']+(canonical(s)==preferred)*self.config.get('baseline_bonus',0))
                return {'tool':'submit','sql':chosen}
        return action


def create_agent(checkpoint=None):
    return Agent(json.loads(Path(checkpoint).read_text(encoding='utf8')) if checkpoint else {'original_bonus':.6})

