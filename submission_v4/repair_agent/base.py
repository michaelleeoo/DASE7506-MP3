"""Feedback-driven SQL repair; no direct benchmark file access."""
import json
from collections import Counter
from collections import deque
import sqlglot
import re
import difflib
from sqlglot import exp


def label_key(s):
    s = re.sub(r'\b\w+\.', '', s.lower())
    return re.sub(r'[^a-z0-9_*]', '', s)


def stem(s):
    return s[:-3]+'y' if s.endswith('ies') else s.rstrip('s')


def project(sql, example, schema=None):
    """Align output expressions with the public output schema, never literal rows."""
    try:
        tree = sqlglot.parse_one(sql, read='sqlite')
        if not isinstance(tree, exp.Select):
            return sql
        expressions = tree.expressions
        selected = []
        used = set()
        for label in example['columns']:
            key = label_key(label)
            matches = [x for x in expressions if id(x) not in used and key in
                       (label_key(x.alias_or_name), label_key(x.unalias().sql()))]
            if not matches and key.startswith('count'):
                matches = [x for x in expressions if isinstance(x.unalias(), exp.Count)]
            if not matches:
                if schema:
                    owners = [(tab, c) for tab in schema for c in tab['columns'] if c['name'].lower() == label.lower()]
                    aliases = {x.name.lower(): x.alias_or_name for x in tree.find_all(exp.Table)}
                    present = [(tab,c) for tab,c in owners if tab['name'].lower() in aliases]
                    if present:
                        tab,c = present[0]
                        selected.append(exp.column(c['name'], table=aliases[tab['name'].lower()]))
                        continue
                    if key == 'count*':
                        selected.append(exp.Count(this=exp.Star())); continue
                return sql
            used.add(id(matches[0]))
            selected.append(matches[0].copy())
        aliases = {x.alias: x.unalias() for x in expressions if x.alias}
        if tree.args.get('order'):
            for col in list(tree.args['order'].find_all(exp.Column)):
                if not col.table and col.name in aliases:
                    col.replace(aliases[col.name].copy())
        tree.set('expressions', selected)
        return tree.sql(dialect='sqlite')
    except Exception:
        return sql


def variants(sql, observation, schema):
    try:
        tree = sqlglot.parse_one(sql, read='sqlite')
        if not isinstance(tree, exp.Select):
            return []
    except Exception:
        return []
    result = []
    def add(t):
        result.append(project(t.sql(dialect='sqlite'), observation['example'], schema))
    # Add missing output columns only from the declared public output schema.
    t = tree.copy()
    labels = observation['example']['columns']
    if len(labels) > len(t.expressions):
        existing = {label_key(x.unalias().sql()) for x in t.expressions}
        for label in labels:
            if label_key(label) not in existing and re.fullmatch(r'[a-zA-Z_][a-zA-Z_0-9]*', label):
                t.select(exp.column(label), append=True, copy=False)
        add(t)
    # Resolve misspelled/incorrectly qualified columns from the actual schema.
    tables = {t['name'].lower(): t for t in schema}
    fixed = tree.copy()
    aliases = {t.alias_or_name.lower(): t.name.lower() for t in fixed.find_all(exp.Table)}
    changed = False
    for col in fixed.find_all(exp.Column):
        owners = [alias for alias, name in aliases.items() if any(
            c['name'].lower() == col.name.lower() for c in tables.get(name, {}).get('columns', []))]
        if not owners:
            options = [(difflib.SequenceMatcher(None, col.name.lower(), c['name'].lower()).ratio(), alias, c['name'])
                       for alias,name in aliases.items() for c in tables.get(name,{}).get('columns', [])]
            options.sort(reverse=True)
            if options and options[0][0] >= .65:
                _, alias, name = options[0]
                col.set('this', exp.to_identifier(name)); owners = [alias]; changed = True
        if owners and ((col.table and col.table.lower() not in owners) or (not col.table and len(owners)>1)):
            col.set('table', exp.to_identifier(owners[0])); changed = True
    if changed:
        add(fixed)
    # Reconstruct joins through declared foreign keys, including bridge tables.
    graph = {}
    for table in schema:
        for fk in table.get('foreign_keys', []):
            a, b = table['name'].lower(), fk['table'].lower()
            graph.setdefault(a, []).append((b, fk['from'], fk['to']))
            graph.setdefault(b, []).append((a, fk['to'], fk['from']))
    base_tables = list(fixed.find_all(exp.Table)) if not any(fixed.find_all(exp.Subquery)) else []
    if len(base_tables) > 1:
        t = fixed.copy(); t.set('joins', [])
        connected = {base_tables[0].name.lower()}
        table_alias = {x.name.lower(): x.alias_or_name for x in base_tables}
        valid = True
        for target in base_tables[1:]:
            end = target.name.lower()
            if end in connected: continue
            queue = deque((name, []) for name in sorted(connected)); seen = set(connected)
            path = None
            while queue:
                node, chain = queue.popleft()
                if node == end: path = chain; break
                for neighbor, left, right in graph.get(node, []):
                    if neighbor not in seen:
                        seen.add(neighbor); queue.append((neighbor, chain+[(node, neighbor, left, right)]))
            if path is None: valid = False; break
            for a,b,left,right in path:
                if b in connected: continue
                table_alias.setdefault(b,b)
                actual = next((x.copy() for x in base_tables if x.name.lower()==b), exp.to_table(b))
                on = exp.EQ(this=exp.column(left, table=table_alias[a]), expression=exp.column(right, table=table_alias[b]))
                t.join(actual, on=on, copy=False); connected.add(b)
        if valid: add(t)
    # Duplicate elimination changes multiset semantics; only retain it when requested.
    q = observation['task']['question'].lower()
    # Attribute-level cardinality: e.g. locations having several entities.
    number_words = {'one':1,'two':2,'three':3,'four':4,'five':5}
    cardinality = re.search(r'(at least|more than|at most|exactly)\s+(\d+|one|two|three|four|five)\s+(\w+)', q)
    if cardinality and len(observation['example']['columns']) == 1:
        relation, amount, noun = cardinality.groups()
        amount = number_words.get(amount, int(amount) if amount.isdigit() else 0)
        for table in schema:
            if stem(table['name'].lower()) != stem(noun): continue
            label = observation['example']['columns'][0]
            if any(c['name'].lower() == label.lower() for c in table['columns']):
                cmp = {'at least':exp.GTE, 'more than':exp.GT, 'at most':exp.LTE, 'exactly':exp.EQ}[relation]
                t = exp.select(exp.column(label)).from_(table['name']).group_by(exp.column(label)).having(cmp(this=exp.Count(this=exp.Star()), expression=exp.Literal.number(amount)))
                add(t)
    if 'both' in q and fixed.args.get('where') and isinstance(fixed.args['where'].this, exp.And):
        condition = fixed.args['where'].this
        left, right = fixed.copy(), fixed.copy()
        left.set('where', exp.Where(this=condition.this.copy()))
        right.set('where', exp.Where(this=condition.expression.copy()))
        add(exp.Intersect(this=left, expression=right, distinct=True))
    for node in fixed.find_all(exp.EQ):
        if isinstance(node.expression, exp.Literal) and node.expression.is_string and re.fullmatch(r'\d+(\.\d+)?', node.expression.this):
            t = fixed.copy()
            for eq in t.find_all(exp.EQ):
                if eq == node:
                    eq.set('this', exp.Cast(this=eq.this.copy(), to=exp.DataType.build('REAL')))
                    eq.set('expression', exp.Literal.number(node.expression.this))
            add(t)
    # A per-entity aggregate must group by that entity, not necessarily the selected id.
    each = re.search(r'(?:for each|per|each) (\w+)', q)
    if each and fixed.args.get('group'):
        token = each.group(1).rstrip('s')
        for table in fixed.find_all(exp.Table):
            for col in tables.get(table.name.lower(), {}).get('columns', []):
                if col['name'].lower().rstrip('s') in (token+'_id', token+'id', token):
                    t = fixed.copy(); t.set('group', exp.Group(expressions=[exp.column(col['name'], table=table.alias_or_name)])); add(t)
    if re.search(r'never|\bnot\b', q) and fixed.args.get('joins') and fixed.args.get('where'):
        t = fixed.copy(); joins = t.args.pop('joins')
        sub = exp.select('1').from_(joins[0].this.copy())
        conditions = [j.args['on'].copy() for j in joins if j.args.get('on')]
        for join in joins[1:]: sub.join(join.this.copy(), copy=False)
        predicate = t.args['where'].this.copy()
        for node in list(predicate.find_all(exp.NEQ)):
            node.replace(exp.EQ(this=node.this.copy(), expression=node.expression.copy()))
        if isinstance(predicate, exp.NEQ): predicate = exp.EQ(this=predicate.this.copy(), expression=predicate.expression.copy())
        if isinstance(predicate, exp.Not): predicate = predicate.this.copy()
        sub = sub.where(exp.and_(*conditions, predicate))
        t.set('where', exp.Where(this=exp.Not(this=exp.Exists(this=sub)))); add(t)
    # Comparison direction is determined by the question; generate a checked alternative.
    if re.search(r'at most|no more than|at least|no fewer than', q):
        t = fixed.copy()
        for node in list(t.find_all(exp.GT, exp.GTE, exp.LT, exp.LTE)):
            if isinstance(node.expression, exp.Literal) and not node.expression.is_string:
                kind = exp.LTE if re.search(r'at most|no more than', q) else exp.GTE
                node.replace(kind(this=node.this.copy(), expression=node.expression.copy()))
        add(t)
    if 'older than average' in q or 'above average' in q:
        for table in fixed.find_all(exp.Table):
            columns = tables.get(table.name.lower(), {}).get('columns', [])
            for col in columns:
                if col['name'].lower() == 'age':
                    t = fixed.copy()
                    t.set('where', exp.Where(this=exp.GT(this=exp.column(col['name']), expression=exp.Subquery(this=exp.select(exp.Avg(this=exp.column(col['name']))).from_(table.name)))))
                    add(t)
    if tree.args.get('distinct') and not re.search(r'distinct|different|unique', q):
        t = tree.copy(); t.set('distinct', None); add(t)
    for count in fixed.find_all(exp.Count):
        t = fixed.copy()
        for node in list(t.find_all(exp.Count)):
            node.replace(exp.Count(this=exp.Star()))
        add(t)
    # Case and substring variants are checked, never assumed correct.
    for partial in (False, True):
        t = fixed.copy(); changed = False
        for node in list(t.find_all(exp.EQ)):
            if isinstance(node.expression, exp.Literal) and node.expression.is_string:
                if partial:
                    replacement = exp.Like(this=node.this.copy(), expression=exp.Literal.string('%'+node.expression.this.strip('%')+'%'))
                else:
                    replacement = exp.EQ(this=exp.Lower(this=node.this.copy()), expression=exp.Lower(this=node.expression.copy()))
                node.replace(replacement); changed = True
        if changed: add(t)
    # Simplification proposals preserve expressions but remove potentially spurious constraints.
    if tree.args.get('where'):
        t = fixed.copy(); t.set('where', None); add(t)
    joins = fixed.args.get('joins', [])
    for i in range(len(joins)):
        t = fixed.copy(); t.set('joins', [j.copy() for k,j in enumerate(joins) if k != i]); add(t)
    if fixed.args.get('group'):
        for target in fixed.args['group'].expressions:
            if isinstance(target, exp.Column):
                for col in fixed.find_all(exp.Column):
                    if col.name != target.name and 'id' in col.name.lower():
                        t = fixed.copy(); t.set('group', exp.Group(expressions=[col.copy()])); add(t)
    # Single-table projection is useful when the draft invents filters or joins.
    for table in fixed.find_all(exp.Table):
        t = exp.select(*[x.copy() for x in fixed.expressions]).from_(table.copy())
        add(t)
    return result


def quality(sql, original, question, schema):
    try:
        t = sqlglot.parse_one(sql, read='sqlite')
    except Exception:
        return -100
    score = 0
    if t.args.get('distinct') and not re.search(r'distinct|different|unique', question.lower()):
        score -= 2
    aliases = {x.alias_or_name.lower(): x.name.lower() for x in t.find_all(exp.Table)}
    fks = set()
    for table in schema:
        for fk in table.get('foreign_keys', []):
            a = (table['name'].lower(), fk['from'].lower())
            b = (fk['table'].lower(), fk['to'].lower())
            fks.add(frozenset((a,b)))
    for eq in t.find_all(exp.EQ):
        if isinstance(eq.this, exp.Column) and isinstance(eq.expression, exp.Column):
            a,b = eq.this,eq.expression
            if a.name.lower()==b.name.lower() and a.table.lower()==b.table.lower():
                score -= 3
            pair = frozenset(((aliases.get(a.table.lower(), ''), a.name.lower()), (aliases.get(b.table.lower(), ''), b.name.lower())))
            score += 0 if pair in fks else -0.5
    # Penalize tables used only to restrict existence when the question does not
    # mention them. Keep this a ranking feature, not an unconditional rewrite.
    qwords = {stem(w) for w in re.findall(r'[a-z]+', question.lower())}
    for join in t.args.get('joins', []):
        if not isinstance(join.this, exp.Table): continue
        alias = join.this.alias_or_name.lower()
        namewords = {stem(w) for w in re.findall(r'[a-z]+', join.this.name.lower())}
        other = t.copy()
        other.set('joins', [])
        uses = any(c.table.lower() == alias for c in other.find_all(exp.Column))
        if not uses and not namewords.intersection(qwords):
            score -= .4
    # An entity identifier is not a substitute for an enrollment/count ranking.
    if re.search(r'most|least|largest|smallest|greatest|fewest', question.lower()):
        order = t.args.get('order')
        if order and not any(order.find_all(exp.Count, exp.Sum)):
            if re.search(r'number|enroll|common|frequen', question.lower()):
                score -= 1
    return score


def semantic_candidates(sql, question, schema):
    """Small structural alternatives even when a sparse public example passes."""
    output = []
    try:
        tree = sqlglot.parse_one(sql, read='sqlite')
        if not isinstance(tree, exp.Select): return output
        q = question.lower()
        if tree.args.get('order') and not tree.args.get('limit'):
            top = re.search(r'\b(?:top|first)\s+(\d+)\b', q)
            if top or re.search(r'\b(?:most|least|highest|lowest|greatest|largest|smallest|maximum|minimum)\b', q):
                t = tree.copy().limit(int(top.group(1)) if top else 1)
                output.append(t.sql(dialect='sqlite'))
        # Exact cardinality differs from an inclusive lower bound.
        if not re.search(r'at least|at most|more than|less than|no fewer|no more|over|under', q):
            if re.search(r'\b(?:two|three|four|five|\d+)\b', q):
                t = tree.copy(); changed = False
                for cmp in list(t.find_all(exp.GTE)):
                    if isinstance(cmp.this, exp.Count):
                        cmp.replace(exp.EQ(this=cmp.this.copy(), expression=cmp.expression.copy())); changed=True
                if changed: output.append(t.sql(dialect='sqlite'))
        if not re.search(r'contain|substring|like|include', q):
            t = tree.copy(); changed = False
            for node in list(t.find_all(exp.Not)):
                inner = node.this
                if isinstance(inner, exp.Like) and isinstance(inner.expression, exp.Literal):
                    node.replace(exp.NEQ(this=inner.this.copy(), expression=exp.Literal.string(inner.expression.this.strip('%')))); changed = True
            if changed: output.append(t.sql(dialect='sqlite'))
        # Remove a leaf join whose columns are unused outside its own join predicate.
        if not any(tree.find_all(exp.Subquery)):
            joins = tree.args.get('joins', [])
            for i,j in enumerate(joins):
                if j.args.get('side'): continue
                alias = j.this.alias_or_name.lower()
                other = tree.copy(); other.set('joins', [x.copy() for k,x in enumerate(joins) if k!=i])
                if any(c.table.lower()==alias for c in other.find_all(exp.Column)): continue
                if any(not c.table and any(c.name.lower()==col['name'].lower() for tab in schema if tab['name'].lower()==j.this.name.lower() for col in tab['columns']) for c in other.find_all(exp.Column)): continue
                output.append(other.sql(dialect='sqlite'))
    except Exception:
        pass
    return output


def canonical(sql):
    try:
        tree = sqlglot.parse_one(sql, read='sqlite')
        if not any(tree.find_all(exp.Subquery)):
            tables = list(tree.find_all(exp.Table))
            names = [x.name.lower() for x in tables]
            if len(set(names)) == len(names):
                aliases = {x.alias_or_name.lower(): x.name.lower() for x in tables}
                for col in tree.find_all(exp.Column):
                    if col.table.lower() in aliases:
                        col.set('table', exp.to_identifier(aliases[col.table.lower()]))
                for table in tables: table.set('alias', None)
        for identifier in tree.find_all(exp.Identifier): identifier.set('this', identifier.this.lower())
        return tree.sql(dialect='sqlite')
    except Exception:
        return sql.strip()


class RepairAgent:
    def __init__(self, config):
        self.config = config

    def act(self, observation):
        history = observation['history']
        original = observation['issue_sql']
        if not history:
            return {'tool': 'check', 'sql': original}
        if self.config.get('original_only'):
            return {'tool': 'submit', 'sql': original}
        hint = next((e for e in history if e['tool'] == 'repair_hint'), None)
        if hint is None:
            return {'tool': 'repair_hint'}
        schema_event = next((e for e in history if e['tool'] == 'schema'), None)
        if schema_event is None and not self.config.get('no_variants'):
            return {'tool': 'schema'}
        schema = schema_event['observation'] if schema_event else []
        if hasattr(self, '_pool'):
            unique, votes = self._pool
        else:
            candidates = [s for s in hint['observation'] if isinstance(s, str) and s.strip()]
            candidates = [project(s, observation['example'], schema) for s in candidates]
            votes = Counter(canonical(s) for s in candidates)
            unique = {}
            for s in candidates:
                unique.setdefault(canonical(s), s)
            if not self.config.get('no_variants'):
                for s in list(unique.values()):
                    for alternative in semantic_candidates(s, observation['task']['question'], schema):
                        key = canonical(alternative)
                        unique.setdefault(key, alternative)
                        votes[key] = max(votes[key], votes[canonical(s)] + .1)
                    try:
                        before = sqlglot.parse_one(s, read='sqlite')
                        old_tables = {x.name.lower() for x in before.find_all(exp.Table)}
                        literals = sorted(x.sql() for x in before.find_all(exp.Literal))
                        for alternative in variants(s, observation, schema):
                            after = sqlglot.parse_one(alternative, read='sqlite')
                            if (old_tables <= {x.name.lower() for x in after.find_all(exp.Table)}
                                and sorted(x.sql() for x in after.find_all(exp.Literal)) == literals
                                and quality(alternative, original, observation['task']['question'], schema) > quality(s, original, observation['task']['question'], schema) + .4):
                                key = canonical(alternative)
                                unique.setdefault(key, alternative)
                                votes[key] = max(votes[key], votes[canonical(s)])
                    except Exception:
                        pass
            if not self.config.get('no_variants'):
                for s in list(unique.values()):
                    try:
                        t = sqlglot.parse_one(s, read='sqlite')
                        if t.args.get('distinct') and not re.search(r'distinct|different|unique', observation['task']['question'].lower()):
                            t.set('distinct', None)
                            alternative = t.sql(dialect='sqlite')
                            key = canonical(alternative)
                            unique.setdefault(key, alternative)
                            votes[key] = max(votes[key], votes[canonical(s)])
                    except Exception:
                        pass
            self._pool = (unique, votes)
        tested = {canonical(e['sql']): e for e in history if e['tool'] == 'check'}
        ordered = sorted(unique, key=lambda s: -votes[s])
        if not self.config.get('no_candidate_check'):
            for key in ordered:
                if key not in tested and observation['remaining']:
                    return {'tool': 'check', 'sql': unique[key]}
            passing = [k for k in ordered if tested.get(k, {}).get('observation', {}).get('matches_example')]
            extra_passing = [e['sql'] for e in history if e['tool']=='check' and e['observation'].get('matches_example') and canonical(e['sql']) not in ordered and canonical(e['sql']) != canonical(original)]
            if extra_passing:
                return {'tool': 'submit', 'sql': extra_passing[0]}
            orig_pass = tested[canonical(original)]['observation'].get('matches_example')
            if passing or orig_pass:
                choices = [(unique[k], votes[k]) for k in passing]
                if orig_pass: choices.append((original, 0))
                choices.sort(key=lambda x: (quality(x[0], original, observation['task']['question'], schema) + .25*x[1] + (self.config.get('original_bonus', 0) if x[0] == original else 0), x[1]), reverse=True)
                return {'tool': 'submit', 'sql': choices[0][0]}
            if not self.config.get('no_variants'):
                # Inspect actual enum values when a string predicate fails the example.
                probes = [e for e in history if e['tool']=='execute']
                if not probes and observation['remaining'] >= 2 and ordered:
                    try:
                        t = sqlglot.parse_one(unique[ordered[0]], read='sqlite')
                        alias_map = {x.alias_or_name.lower(): x.name for x in t.find_all(exp.Table)}
                        for eq in t.find_all(exp.EQ):
                            if isinstance(eq.this, exp.Column) and isinstance(eq.expression, exp.Literal) and eq.expression.is_string:
                                owner = alias_map.get(eq.this.table.lower())
                                if not owner:
                                    owner = next((tab['name'] for tab in schema if any(c['name'].lower()==eq.this.name.lower() for c in tab['columns'])), None)
                                if owner:
                                    probe = exp.select(exp.column(eq.this.name)).distinct().from_(owner).limit(30)
                                    return {'tool':'execute', 'sql':probe.sql(dialect='sqlite')}
                    except Exception:
                        pass
                proposals = []
                for s in list(unique.values()) + [original]:
                    if probes:
                        try:
                            t = sqlglot.parse_one(s, read='sqlite')
                            probe_tree = sqlglot.parse_one(probes[0]['sql'], read='sqlite')
                            column = probe_tree.expressions[0].name.lower()
                            values = [row[0] for row in probes[0]['observation'].get('rows', []) if isinstance(row[0], str)]
                            for eq in list(t.find_all(exp.EQ)):
                                if isinstance(eq.this, exp.Column) and eq.this.name.lower()==column and isinstance(eq.expression, exp.Literal) and eq.expression.is_string:
                                    old = eq.expression.this
                                    ranked = sorted(values, key=lambda v: difflib.SequenceMatcher(None, old.lower(), v.lower()).ratio(), reverse=True)
                                    if ranked and ranked[0]!=old:
                                        eq.set('expression', exp.Literal.string(ranked[0]))
                                        proposals.append(t.sql(dialect='sqlite'))
                        except Exception:
                            pass
                    proposals.extend(variants(s, observation, schema))
                for s in proposals:
                    if canonical(s) not in tested and observation['remaining']:
                        return {'tool': 'check', 'sql': s}
                extras = [e for e in history if e['tool']=='check' and e['observation'].get('matches_example')]
                if extras:
                    return {'tool':'submit', 'sql':extras[0]['sql']}
            if passing:
                return {'tool': 'submit', 'sql': unique[passing[0]]}
            if tested[canonical(original)]['observation'].get('matches_example'):
                return {'tool': 'submit', 'sql': original}
        return {'tool': 'submit', 'sql': unique[ordered[0]] if ordered else original}


def create_agent(checkpoint=None):
    config = json.loads(checkpoint.read_text(encoding='utf-8')) if checkpoint else {}
    return RepairAgent(config)
