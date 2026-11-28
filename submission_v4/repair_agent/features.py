"""Task-independent rank features; no benchmark files or labels at inference."""
import re
import math
import difflib
from collections import Counter
import sqlglot
from sqlglot import exp
from .base import canonical, quality, stem


def features(sql, observation):
    q = observation['task']['question'].lower()
    history = observation['history']
    schema = next((e['observation'] for e in history if e['tool']=='schema'), [])
    checked = next((e['observation'] for e in history if e['tool']=='check' and canonical(e['sql'])==canonical(sql)), {})
    hints = next((e['observation'] for e in history if e['tool']=='repair_hint'), [])
    qwords = set(stem(w) for w in re.findall('[a-z]+',q))
    def overlap(name):
        words = set(stem(w) for w in re.findall('[a-z]+',name.lower()))
        return len(words & qwords)/max(1,len(words))
    f = [float(canonical(sql)==canonical(observation['issue_sql'])),
         sum(canonical(s)==canonical(sql) for s in hints),
         float(checked.get('ok',False)), float(checked.get('matches_example',False)),
         math.log1p(checked.get('row_count',0)),
         float(observation['example']['row_count']==0),
         float(checked.get('row_count')==observation['example']['row_count']),
         difflib.SequenceMatcher(None,canonical(sql),canonical(observation['issue_sql'])).ratio(),
         quality(sql,observation['issue_sql'],q,schema)]
    try: t=sqlglot.parse_one(sql,read='sqlite')
    except Exception: return f+[0]*53
    kinds = [exp.Join,exp.Select,exp.Subquery,exp.Union,exp.Intersect,exp.Except,
             exp.Count,exp.Sum,exp.Avg,exp.Min,exp.Max,exp.Distinct,exp.Group,
             exp.Having,exp.Order,exp.Limit,exp.Where,exp.EQ,exp.NEQ,exp.GT,
             exp.GTE,exp.LT,exp.LTE,exp.Like,exp.In,exp.Not,exp.Exists,
             exp.And,exp.Or,exp.Cast]
    f += [min(10,len(list(t.find_all(k)))) for k in kinds]
    tables=list(t.find_all(exp.Table)); columns=list(t.find_all(exp.Column))
    f += [sum(overlap(x.name) for x in tables)/max(1,len(tables)),
          sum(overlap(x.name) for x in columns)/max(1,len(columns)),
          len(tables),len(columns),len(list(t.find_all(exp.Literal))),len(sql)/1000]
    patterns=['distinct|unique|different','how many|number of|count','each|per|every',
              'most|highest|largest|maximum|greatest','least|lowest|smallest|minimum',
              'never|not|without|except','both','either| or ','average|mean','total|sum',
              'at least|more than','at most|less than','first|last|top', 'order|alphabetical']
    f += [float(bool(re.search(p,q))) for p in patterns]
    f += [float(bool(t.args.get('limit'))),float(bool(t.args.get('order'))),
          float(bool(t.args.get('group')))]
    return f


def tree_score(model, vector):
    if model.get('type')=='pairwise_logistic':
        vector=vector+[a*b for a in vector[45:59] for b in vector[9:39]]
        return sum(a*b for a,b in zip(model['coefficients'],vector))
    score=model['initial']
    for tree in model['trees']:
        i=0
        while tree['left'][i]!=-1:
            i=tree['left'][i] if vector[tree['feature'][i]]<=tree['threshold'][i] else tree['right'][i]
        score += model['learning_rate']*tree['value'][i]
    return score
