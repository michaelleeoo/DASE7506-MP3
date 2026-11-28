"""Generic schema-guided lookup alternatives, derived only from observations."""
import re
from collections import deque
import sqlglot
from sqlglot import exp
from .base import stem


def lookups(observation, schema, sqls):
    q=observation['task']['question'].lower()
    if re.search(r'how many|number|each|per |most|least|average|total|both|never|not |all |\d|lower|higher|below|above',q): return []
    words={stem(x) for x in re.findall('[a-z]+',q)}
    labels=observation['example']['columns']
    if not all(re.fullmatch(r'\w+',label) for label in labels): return []
    literals=[]
    for sql in sqls:
        try:
            t=sqlglot.parse_one(sql,read='sqlite')
            for v in t.find_all(exp.Literal):
                if v.is_string and v.this not in literals: literals.append(v.this)
        except Exception: pass
    if len(literals)!=1: return []
    out=[]
    for table in schema:
        if not {stem(x) for x in re.findall('[a-z]+',table['name'].lower())}&words: continue
        names={c['name'].lower():c['name'] for c in table['columns']}
        if not all(label.lower() in names for label in labels): continue
        for col in table['columns']:
            if 'name' in col['name'].lower():
                query=exp.select(*[exp.column(names[x.lower()]) for x in labels]).from_(table['name']).where(exp.EQ(this=exp.column(col['name']),expression=exp.Literal.string(literals[0])))
                out.append(query.sql(dialect='sqlite'))
    return out


def join_variants(sql, question, schema,drop_root=False):
    out=[]
    try:
        tree=sqlglot.parse_one(sql,read='sqlite')
        if not isinstance(tree,exp.Select):return out
        q=question.lower()
        each=re.search(r'\b(?:each|per)\s+(\w+)',q)
        if each and tree.args.get('having') and tree.args.get('group') and not any(x.find(exp.AggFunc) for x in tree.expressions):
            target=stem(each.group(1))
            from_clause=tree.args.get('from') or tree.args.get('from_')
            if from_clause and isinstance(from_clause.this,exp.Table):
                base=from_clause.this
                tab=next((t for t in schema if t['name'].lower()==base.name.lower()),None)
                if tab:
                    for c in tab['columns']:
                        if c['name'].lower() not in (target+'_id',target+'id'):continue
                        if any(x.unalias().name.lower()==c['name'].lower() for x in tree.expressions):continue
                        key=exp.column(c['name'],table=base.alias_or_name)
                        inner=tree.copy();inner.set('expressions',[key.copy()]);inner.set('distinct',None);inner.set('group',exp.Group(expressions=[key.copy()]));inner.set('order',None);inner.set('limit',None)
                        outer=tree.copy();outer.set('group',None);outer.set('having',None)
                        predicate=exp.In(this=key.copy(),query=exp.Subquery(this=inner))
                        old=outer.args.get('where')
                        outer.set('where',exp.Where(this=exp.and_(old.this.copy(),predicate) if old else predicate))
                        out.append(outer.sql(dialect='sqlite'))
        if re.search(r'never|\bnot\b',q) and len(tree.expressions)==1 and isinstance(tree.expressions[0].unalias(),exp.Column) and tree.args.get('where'):
            where=tree.args['where'].this
            positives=[x.copy() for x in where.find_all(exp.EQ) if isinstance(x.expression,exp.Literal)]
            if positives and any(where.find_all(exp.Exists)):
                source=tree.copy();source.set('where',exp.Where(this=exp.and_(*positives)));source.set('distinct',None)
                outer=tree.copy();outer.set('where',exp.Where(this=exp.Not(this=exp.In(this=tree.expressions[0].unalias().copy(),query=exp.Subquery(this=source)))))
                out.append(outer.sql(dialect='sqlite'))
                folded=outer.copy()
                for eq in list(folded.find_all(exp.EQ)):
                    if isinstance(eq.expression,exp.Literal) and eq.expression.is_string:
                        eq.set('this',exp.Lower(this=eq.this.copy()));eq.set('expression',exp.Lower(this=eq.expression.copy()))
                out.append(folded.sql(dialect='sqlite'))
        if not re.search(r'\ball\b|including|without|zero|even|no ',q):
            t=tree.copy();changed=False
            for join in t.args.get('joins',[]):
                if join.args.get('side')=='LEFT':
                    join.set('side',None);join.set('kind',None);changed=True
            if changed:out.append(t.sql(dialect='sqlite'))
        from_clause=tree.args.get('from') or tree.args.get('from_')
        if not from_clause or not isinstance(from_clause.this,exp.Table):return out
        base=from_clause.this
        tables=[base]+[j.this for j in tree.args.get('joins',[]) if isinstance(j.this,exp.Table)]
        alias_to_table={x.alias_or_name.lower():x.name.lower() for x in tables}
        table_to_alias={x.name.lower():x.alias_or_name for x in tables}
        stripped=tree.copy();stripped.set('joins',[])
        referenced={alias_to_table[c.table.lower()] for c in stripped.find_all(exp.Column) if c.table.lower() in alias_to_table}
        needed={base.name.lower()}|referenced
        if drop_root and referenced and base.name.lower() not in referenced and not any(not c.table for c in stripped.find_all(exp.Column)):
            joins=tree.args.get('joins',[])
            simple=all(isinstance(j.args.get('on'),exp.EQ) and isinstance(j.args['on'].this,exp.Column) and isinstance(j.args['on'].expression,exp.Column) and not j.args.get('side') for j in joins)
            if simple:
                base=next(t for t in tables if t.name.lower() in referenced)
                needed=referenced
        graph={}
        for tab in schema:
            for fk in tab.get('foreign_keys',[]):
                a,b=tab['name'].lower(),fk['table'].lower()
                graph.setdefault(a,[]).append((b,fk['from'],fk['to']))
                graph.setdefault(b,[]).append((a,fk['to'],fk['from']))
        t=tree.copy();t.set('joins',[]);t.from_(base.copy(),copy=False);connected={base.name.lower()};valid=True
        for target in sorted(needed-connected):
            queue=deque((name,[]) for name in sorted(connected));seen=set(connected);path=None
            while queue:
                node,chain=queue.popleft()
                if node==target:path=chain;break
                for neighbor,left,right in graph.get(node,[]):
                    if neighbor not in seen:
                        seen.add(neighbor);queue.append((neighbor,chain+[(node,neighbor,left,right)]))
            if path is None:valid=False;break
            for a,b,left,right in path:
                if b in connected:continue
                table_to_alias.setdefault(b,b)
                actual=next((x.copy() for x in tables if x.name.lower()==b),exp.to_table(b))
                t.join(actual,on=exp.EQ(this=exp.column(left,table=table_to_alias[a]),expression=exp.column(right,table=table_to_alias[b])),copy=False)
                connected.add(b)
        if valid:out.append(t.sql(dialect='sqlite'))
    except Exception:pass
    return out
