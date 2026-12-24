"""Cognate lab: e-graph matching of recurring mistakes, exact census.

Self-defined model inspired by the abstract of arXiv:2612.38348.
Expressions are tuples: ('var', name), ('const', Fraction),
('add'|'mul'|'sub'|'div', left, right).  Semantic ground truth for
add/mul/sub expressions is the expanded polynomial (dict monomial ->
Fraction coefficient).  An e-graph (union-find + hash-consing +
congruence rebuild) is saturated with rewrite rules; a mistake schema
is a concrete wrong claim (lhs, rhs) and e-matching fires when a later
claim's sides land in the same e-classes as the schema's sides.
"""
from fractions import Fraction
from itertools import product

F = Fraction


def var(name):
    return ('var', name)


def const(value):
    return ('const', F(value))


def add(a, b):
    return ('add', a, b)


def mul(a, b):
    return ('mul', a, b)


def sub(a, b):
    return ('sub', a, b)


def div(a, b):
    return ('div', a, b)


def size(expr):
    if expr[0] in ('var', 'const'):
        return 1
    return 1 + size(expr[1]) + size(expr[2])


def show(expr):
    op = expr[0]
    if op == 'var':
        return expr[1]
    if op == 'const':
        v = expr[1]
        return str(v.numerator) if v.denominator == 1 else f'{v.numerator}/{v.denominator}'
    sym = {'add': '+', 'mul': '*', 'sub': '-', 'div': '/'}[op]
    return f'({show(expr[1])}{sym}{show(expr[2])})'


def evaluate(expr, env):
    """Exact value, or None when undefined (division by zero)."""
    op = expr[0]
    if op == 'var':
        return env[expr[1]]
    if op == 'const':
        return expr[1]
    a = evaluate(expr[1], env)
    b = evaluate(expr[2], env)
    if a is None or b is None:
        return None
    if op == 'add':
        return a + b
    if op == 'mul':
        return a * b
    if op == 'sub':
        return a - b
    if op == 'div':
        return None if b == 0 else a / b
    raise ValueError(op)


def polynomial(expr):
    """Expanded polynomial dict {monomial tuple sorted (var,exp): coeff}."""
    op = expr[0]
    if op == 'const':
        return {(): expr[1]} if expr[1] else {}
    if op == 'var':
        return {((expr[1], 1),): F(1)}
    if op == 'div':
        raise ValueError('division has no polynomial form')
    p, q = polynomial(expr[1]), polynomial(expr[2])
    if op in ('add', 'sub'):
        out = dict(p)
        for m, c in q.items():
            out[m] = out.get(m, F(0)) + (c if op == 'add' else -c)
            if out[m] == 0:
                del out[m]
        return out
    out = {}
    for m1, c1 in p.items():
        for m2, c2 in q.items():
            d = dict(m1)
            for v, e in m2:
                d[v] = d.get(v, 0) + e
            m = tuple(sorted(d.items()))
            out[m] = out.get(m, F(0)) + c1 * c2
            if out[m] == 0:
                del out[m]
    return out


def expressions_by_size(leaves, max_size, ops=('add', 'mul')):
    """All expressions with node count <= max_size (odd sizes only)."""
    by_size = {1: list(leaves)}
    s = 3
    while s <= max_size:
        cur = []
        for ls in range(1, s - 1, 2):
            rs = s - 1 - ls
            if rs < 1 or rs not in by_size:
                continue
            for op in ops:
                for a in by_size[ls]:
                    for b in by_size[rs]:
                        cur.append((op, a, b))
        by_size[s] = cur
        s += 2
    out = []
    for s in sorted(by_size):
        out.extend(by_size[s])
    return out


class EGraph:
    def __init__(self):
        self.parent = {}
        self.hashcons = {}   # canonical enode -> class id
        self.enodes = set()  # all enodes ever added (children may be stale)
        self.next_id = 0
        self.expr_cache = {}

    def find(self, x):
        root = x
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[x] != root:
            self.parent[x], x = root, self.parent[x]
        return root

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return False
        self.parent[max(ra, rb)] = min(ra, rb)
        return True

    def _canon(self, enode):
        if enode[0] in ('var', 'const'):
            return enode
        return (enode[0], self.find(enode[1]), self.find(enode[2]))

    def add_enode(self, enode):
        enode = self._canon(enode)
        if enode in self.hashcons:
            return self.find(self.hashcons[enode])
        cid = self.next_id
        self.next_id += 1
        self.parent[cid] = cid
        self.hashcons[enode] = cid
        self.enodes.add(enode)
        return cid

    def add_expr(self, expr):
        cached = self.expr_cache.get(expr)
        if cached is not None:
            return self.find(cached)
        if expr[0] in ('var', 'const'):
            root = self.add_enode(expr)
        else:
            left = self.add_expr(expr[1])
            right = self.add_expr(expr[2])
            root = self.add_enode((expr[0], left, right))
        self.expr_cache[expr] = root
        return self.find(root)

    def rebuild(self):
        """Congruence closure: merge classes whose enodes became equal."""
        changed = True
        merges = 0
        while changed:
            changed = False
            new_hash = {}
            for enode, cid in list(self.hashcons.items()):
                canon = self._canon(enode)
                root = self.find(cid)
                if canon in new_hash:
                    if self.union(root, new_hash[canon]):
                        changed = True
                        merges += 1
                else:
                    new_hash[canon] = root
            self.hashcons = new_hash
        return merges

    def class_count(self):
        return len({self.find(c) for c in self.parent})

    def classes(self):
        out = {}
        for enode, cid in self.hashcons.items():
            out.setdefault(self.find(cid), []).append(self._canon(enode))
        return out

    def extract_costs(self):
        """Cheapest expression size per class (fixpoint; cycles safe)."""
        classes = self.classes()
        cost = {root: None for root in classes}
        changed = True
        while changed:
            changed = False
            for root, enodes in classes.items():
                for enode in enodes:
                    if enode[0] in ('var', 'const'):
                        c = 1
                    else:
                        cl, cr = cost.get(enode[1]), cost.get(enode[2])
                        if cl is None or cr is None:
                            continue
                        c = 1 + cl + cr
                    if cost[root] is None or c < cost[root]:
                        cost[root] = c
                        changed = True
        return cost

    def representative(self, root):
        """One cheapest expression for a class."""
        classes = self.classes()
        costs = self.extract_costs()
        memo = {}

        def build(r, seen):
            if r in memo:
                return memo[r]
            best = None
            for enode in classes.get(r, []):
                if enode[0] in ('var', 'const'):
                    cand = (1, enode)
                else:
                    if enode[1] in seen or enode[2] in seen:
                        continue
                    if costs.get(enode[1]) is None or costs.get(enode[2]) is None:
                        continue
                    cand = (1 + costs[enode[1]] + costs[enode[2]], enode)
                if best is None or cand[0] < best[0]:
                    best = cand
            if best is None:
                return None
            enode = best[1]
            if enode[0] in ('var', 'const'):
                memo[r] = enode
            else:
                left = build(enode[1], seen | {r})
                right = build(enode[2], seen | {r})
                memo[r] = (enode[0], left, right)
            return memo[r]

        return build(self.find(root), frozenset())

    def representatives(self):
        classes = self.classes()
        costs = self.extract_costs()
        memo = {}

        def build(r, seen):
            if r in memo:
                return memo[r]
            best = None
            for enode in classes.get(r, []):
                if enode[0] in ('var', 'const'):
                    cand = (1, enode)
                else:
                    if enode[1] in seen or enode[2] in seen:
                        continue
                    if costs.get(enode[1]) is None or costs.get(enode[2]) is None:
                        continue
                    cand = (1 + costs[enode[1]] + costs[enode[2]], enode)
                if best is None or cand[0] < best[0]:
                    best = cand
            if best is None:
                return None
            enode = best[1]
            if enode[0] in ('var', 'const'):
                memo[r] = enode
            else:
                memo[r] = (enode[0], build(enode[1], seen | {r}),
                           build(enode[2], seen | {r}))
            return memo[r]

        return {root: build(root, frozenset()) for root in classes}


ZERO = const(0)
ONE = const(1)


def _is_const_class(eg, root, value):
    for enode in eg.classes().get(eg.find(root), []):
        if enode == ('const', F(value)):
            return True
    return False


def saturate(eg, rules, max_rounds=30, max_enodes=60000, nonzero=frozenset()):
    """Apply rewrite rules until fixpoint or caps. Returns stats dict.

    rules: subset of {'comm','assoc','identity','distrib','fold',
    'cancel','selfdiv'}.  'cancel'/'selfdiv' are the unsound-without-
    side-condition division rules; `nonzero` names variables assumed
    nonzero, which guards them.
    """
    rounds = 0
    capped = False
    for rounds in range(1, max_rounds + 1):
        eg.rebuild()
        classes = eg.classes()
        reps = eg.representatives()
        snapshot = [(enode, root) for root, enodes in classes.items()
                    for enode in enodes]
        consts = {}
        for root, enodes in classes.items():
            for enode in enodes:
                if enode[0] == 'const':
                    consts[root] = enode[1]

        def rep(root):
            return reps.get(eg.find(root))

        def const_value(root):
            return consts.get(eg.find(root))

        def is_nonzero(root):
            def nz(expr):
                if expr is None:
                    return False
                if expr[0] == 'const':
                    return expr[1] != 0
                if expr[0] == 'var':
                    return expr[1] in nonzero
                if expr[0] == 'mul':
                    return nz(expr[1]) and nz(expr[2])
                return False
            return nz(rep(root))

        actions = []  # (lhs_root, rhs_expr)
        for enode, root in snapshot:
            if enode[0] in ('var', 'const'):
                continue
            op, lc, rc = enode
            x, y = rep(lc), rep(rc)
            if x is None or y is None:
                continue
            if 'comm' in rules and op in ('add', 'mul'):
                actions.append((root, (op, y, x)))
            if 'fold' in rules and op in ('add', 'mul', 'sub'):
                vx, vy = const_value(lc), const_value(rc)
                if vx is not None and vy is not None:
                    v = {'add': vx + vy, 'mul': vx * vy, 'sub': vx - vy}[op]
                    actions.append((root, const(v)))
            if 'identity' in rules:
                if op == 'add':
                    if const_value(rc) == 0:
                        actions.append((root, x))
                    if const_value(lc) == 0:
                        actions.append((root, y))
                    actions.append((root, add((op, x, y), ZERO)))
                if op == 'mul':
                    if const_value(rc) == 1:
                        actions.append((root, x))
                    if const_value(lc) == 1:
                        actions.append((root, y))
                    if const_value(rc) == 0 or const_value(lc) == 0:
                        actions.append((root, ZERO))
                    actions.append((root, mul((op, x, y), ONE)))
            if 'assoc' in rules and op in ('add', 'mul'):
                if x[0] == op:
                    actions.append((root, (op, x[1], (op, x[2], y))))
                if y[0] == op:
                    actions.append((root, (op, (op, x, y[1]), y[2])))
            if 'distrib' in rules:
                if op == 'mul' and y[0] == 'add':
                    actions.append((root, add(mul(x, y[1]), mul(x, y[2]))))
                if op == 'mul' and x[0] == 'add':
                    actions.append((root, add(mul(x[1], y), mul(x[2], y))))
                if op == 'add' and x[0] == 'mul' and y[0] == 'mul':
                    if x[1] == y[1]:
                        actions.append((root, mul(x[1], add(x[2], y[2]))))
                    if x[2] == y[2]:
                        actions.append((root, mul(add(x[1], y[1]), x[2])))
            if 'selfdiv' in rules and op == 'div' and lc == rc:
                if not nonzero or is_nonzero(lc):
                    actions.append((root, ONE))
            if 'cancel' in rules and op == 'div':
                if x[0] == 'mul':
                    for keep, drop in ((x[1], x[2]), (x[2], x[1])):
                        if eg.find(eg.add_expr(drop)) == eg.find(rc):
                            if not nonzero or is_nonzero(rc):
                                actions.append((root, keep))
        changed = False
        for root, rhs in dict.fromkeys(actions):
            if len(eg.enodes) > max_enodes:
                capped = True
                break
            rhs_root = eg.add_expr(rhs)
            if eg.union(root, rhs_root):
                changed = True
        eg.rebuild()
        if not changed or capped:
            break
    return {'rounds': rounds, 'enodes': len(eg.enodes),
            'classes': eg.class_count(), 'capped': capped}


SOUND_RULES = frozenset({'comm', 'assoc', 'identity', 'distrib', 'fold'})


def census_rule_sets(max_size=5, leaves=None):
    """Semantic-equal pair recall/precision per rule set, exact counts."""
    if leaves is None:
        leaves = [var('a'), var('b'), ZERO, ONE]
    exprs = expressions_by_size(leaves, max_size)
    polys = [tuple(sorted(polynomial(e).items())) for e in exprs]
    semantic_pairs = 0
    groups = {}
    for i, p in enumerate(polys):
        groups.setdefault(p, []).append(i)
    for idxs in groups.values():
        semantic_pairs += len(idxs) * (len(idxs) - 1) // 2
    rule_sets = [
        ('none', frozenset()),
        ('comm', frozenset({'comm'})),
        ('comm+assoc', frozenset({'comm', 'assoc'})),
        ('+identity', frozenset({'comm', 'assoc', 'identity'})),
        ('+fold', frozenset({'comm', 'assoc', 'identity', 'fold'})),
        ('full sound', SOUND_RULES),
        ('distrib only', frozenset({'distrib'})),
    ]
    rows = []
    for name, rules in rule_sets:
        eg = EGraph()
        roots = [eg.add_expr(e) for e in exprs]
        stats = saturate(eg, rules)
        by_class = {}
        for i, r in enumerate(roots):
            by_class.setdefault(eg.find(r), []).append(i)
        proved = 0
        false_pairs = 0
        for idxs in by_class.values():
            proved += len(idxs) * (len(idxs) - 1) // 2
            sub = {}
            for i in idxs:
                sub[polys[i]] = sub.get(polys[i], 0) + 1
            same = sum(c * (c - 1) // 2 for c in sub.values())
            false_pairs += len(idxs) * (len(idxs) - 1) // 2 - same
        costs = eg.extract_costs()
        extract_total = sum(costs[eg.find(r)] for r in roots)
        rows.append({
            'name': name, 'exprs': len(exprs),
            'semantic_classes': len(groups), 'semantic_pairs': semantic_pairs,
            'proved_pairs': proved, 'false_pairs': false_pairs,
            'recall': F(proved - false_pairs, semantic_pairs) if semantic_pairs else F(1),
            'enodes': stats['enodes'], 'classes': stats['classes'],
            'rounds': stats['rounds'], 'capped': stats['capped'],
            'extract_total': extract_total,
            'size_total': sum(size(e) for e in exprs),
        })
    return rows


# --- mistake schemas -------------------------------------------------------

A, B, C = var('a'), var('b'), var('c')

TEMPLATES = [
    ('square-sum', mul(add(A, B), add(A, B)), add(mul(A, A), mul(B, B))),
    ('distrib-drop', mul(A, add(B, C)), add(mul(A, B), C)),
    ('double-square', add(A, A), mul(A, A)),
    ('factor-drop', add(mul(A, B), mul(A, C)), add(A, add(B, C))),
]

CORRECT_CLAIMS = [
    ('square-expand', mul(add(A, B), add(A, B)),
     add(add(mul(A, A), mul(mul(const(2), A), B)), mul(B, B))),
    ('distrib-full', mul(A, add(B, C)), add(mul(A, B), mul(A, C))),
    ('double-linear', add(A, A), mul(const(2), A)),
    ('factor-full', add(mul(A, B), mul(A, C)), mul(A, add(B, C))),
]


def _subexpr_paths(expr, path=()):
    yield path, expr
    if expr[0] not in ('var', 'const'):
        yield from _subexpr_paths(expr[1], path + (1,))
        yield from _subexpr_paths(expr[2], path + (2,))


def _replace(expr, path, new):
    if not path:
        return new
    if path[0] == 1:
        return (expr[0], _replace(expr[1], path[1:], new), expr[2])
    return (expr[0], expr[1], _replace(expr[2], path[1:], new))


def _one_step_variants(expr):
    out = set()
    for path, sub_expr in _subexpr_paths(expr):
        op = sub_expr[0]
        if op in ('add', 'mul'):
            x, y = sub_expr[1], sub_expr[2]
            out.add(_replace(expr, path, (op, y, x)))                    # commute
            out.add(_replace(expr, path, add(sub_expr, ZERO)))           # +0
            out.add(_replace(expr, path, mul(sub_expr, ONE)))            # *1
            if x[0] == op:
                out.add(_replace(expr, path, (op, x[1], (op, x[2], y))))  # assoc
            if y[0] == op:
                out.add(_replace(expr, path, (op, (op, x, y[1]), y[2])))
            if op == 'mul' and y[0] == 'add':
                out.add(_replace(expr, path, add(mul(x, y[1]), mul(x, y[2]))))
            if op == 'mul' and x[0] == 'add':
                out.add(_replace(expr, path, add(mul(x[1], y), mul(x[2], y))))
            if op == 'add' and x[0] == 'mul' and y[0] == 'mul' and x[1] == y[1]:
                out.add(_replace(expr, path, mul(x[1], add(x[2], y[2]))))
        if op == 'const' and sub_expr[1] == 2:
            out.add(_replace(expr, path, add(ONE, ONE)))                 # unfold 2
    out.discard(expr)
    return out


def claim_variants(lhs, rhs, steps):
    """Claims reachable by <=steps equivalence rewrites on either side,
    grouped by exact step count (BFS layers, deduplicated)."""
    seen = {(lhs, rhs)}
    layers = [{(lhs, rhs)}]
    frontier = {(lhs, rhs)}
    for _ in range(steps):
        nxt = set()
        for l, r in frontier:
            for nl in _one_step_variants(l):
                if (nl, r) not in seen:
                    nxt.add((nl, r))
            for nr in _one_step_variants(r):
                if (l, nr) not in seen:
                    nxt.add((l, nr))
            if (r, l) not in seen:
                nxt.add((r, l))                                          # swap sides
        seen |= nxt
        layers.append(nxt)
        frontier = nxt
    return layers


def syntactic_match(claim, template):
    return claim == template or claim == (template[1], template[0])


def _tokens(expr):
    if expr[0] == 'var':
        return [expr[1]]
    if expr[0] == 'const':
        return [show(expr)]
    return [expr[0]] + _tokens(expr[1]) + _tokens(expr[2])


def similarity(claim, template):
    """Multiset Jaccard of tokens over both sides (learned-matcher proxy)."""
    from collections import Counter
    ca = Counter(_tokens(claim[0]) + _tokens(claim[1]))
    cb = Counter(_tokens(template[0]) + _tokens(template[1]))
    inter = sum((ca & cb).values())
    union = sum((ca | cb).values())
    return F(inter, union)


def ematch(claim, template, rules=SOUND_RULES):
    eg = EGraph()
    cl, cr = eg.add_expr(claim[0]), eg.add_expr(claim[1])
    tl, tr = eg.add_expr(template[0]), eg.add_expr(template[1])
    saturate(eg, rules)
    return ((eg.find(cl) == eg.find(tl) and eg.find(cr) == eg.find(tr)) or
            (eg.find(cl) == eg.find(tr) and eg.find(cr) == eg.find(tl)))


def recognition_census(steps=2, threshold=F(3, 4)):
    rows = []
    for name, tl, tr in TEMPLATES:
        layers = claim_variants(tl, tr, steps)
        for step, layer in enumerate(layers):
            claims = sorted(layer, key=lambda c: (size(c[0]) + size(c[1]), show(c[0])))
            syn = sum(1 for c in claims if syntactic_match(c, (tl, tr)))
            sim = sum(1 for c in claims if similarity(c, (tl, tr)) >= threshold)
            em = sum(1 for c in claims if ematch(c, (tl, tr)))
            rows.append({'template': name, 'step': step, 'claims': len(claims),
                         'syntactic': syn, 'similarity': sim, 'ematch': em})
    return rows


def false_fire_census(steps=2, threshold=F(3, 4)):
    """Correct claims (and variants) against every mistake template."""
    rows = []
    for name, tl, tr in TEMPLATES:
        total = syn = sim = em = 0
        for _, cl, cr in CORRECT_CLAIMS:
            for layer in claim_variants(cl, cr, steps):
                for claim in layer:
                    total += 1
                    syn += syntactic_match(claim, (tl, tr))
                    sim += similarity(claim, (tl, tr)) >= threshold
                    em += ematch(claim, (tl, tr))
        rows.append({'template': name, 'correct_claims': total,
                     'syntactic_fire': syn, 'similarity_fire': sim,
                     'ematch_fire': em})
    return rows


def repair_census(values=(F(-2), F(-1), F(-1, 2), F(0), F(1, 2), F(1), F(2), F(3))):
    """Wrong claim vs entailed value on a parameter grid; repair replaces
    the claimed rhs by the evaluated lhs, certificate residual exactly 0.
    Counts accidental correctness (wrong formula, right value)."""
    rows = []
    for name, tl, tr in TEMPLATES:
        total = accidental = repaired = 0
        max_err = F(0)
        for a, b, c in product(values, repeat=3):
            env = {'a': a, 'b': b, 'c': c}
            lv, rv = evaluate(tl, env), evaluate(tr, env)
            total += 1
            if lv == rv:
                accidental += 1
            else:
                repaired += 1  # replace rv by lv; residual lv-lv = 0
                max_err = max(max_err, abs(lv - rv))
        rows.append({'template': name, 'grid': total, 'accidental': accidental,
                     'repaired': repaired, 'max_error': max_err})
    return rows


def division_census():
    """Unsound cancellation: merged pairs checked on an assignment grid
    including zeros, where definedness itself can differ."""
    exprs = [A, B, ONE, div(A, B), div(mul(A, B), B), div(B, B), div(A, A),
             div(add(A, B), B), add(div(A, B), ONE), div(mul(A, A), A)]
    values = [F(-2), F(-1), F(0), F(1), F(2)]
    envs = [{'a': a, 'b': b} for a, b in product(values, repeat=2)]
    configs = [
        ('sound only', SOUND_RULES, frozenset()),
        ('+selfdiv', SOUND_RULES | {'selfdiv'}, frozenset()),
        ('+cancel', SOUND_RULES | {'cancel'}, frozenset()),
        ('+both unguarded', SOUND_RULES | {'cancel', 'selfdiv'}, frozenset()),
        ('+both guarded b!=0', SOUND_RULES | {'cancel', 'selfdiv'}, frozenset({'b'})),
        ('+both guarded a,b!=0', SOUND_RULES | {'cancel', 'selfdiv'},
         frozenset({'a', 'b'})),
    ]
    rows = []
    for name, rules, nonzero in configs:
        eg = EGraph()
        roots = [eg.add_expr(e) for e in exprs]
        saturate(eg, rules, nonzero=nonzero)
        merged = false_value = false_defined = 0
        for i in range(len(exprs)):
            for j in range(i + 1, len(exprs)):
                if eg.find(roots[i]) != eg.find(roots[j]):
                    continue
                merged += 1
                bad_v = bad_d = False
                for env in envs:
                    if nonzero and any(env[v] == 0 for v in nonzero):
                        continue
                    vi, vj = evaluate(exprs[i], env), evaluate(exprs[j], env)
                    if (vi is None) != (vj is None):
                        bad_d = True
                    elif vi is not None and vi != vj:
                        bad_v = True
                false_value += bad_v
                false_defined += bad_d
        rows.append({'name': name, 'merged_pairs': merged,
                     'false_value_pairs': false_value,
                     'false_defined_pairs': false_defined,
                     'classes': eg.class_count()})
    return rows


def rename_vars(expr, mapping):
    if expr[0] == 'var':
        return var(mapping.get(expr[1], expr[1]))
    if expr[0] == 'const':
        return expr
    return (expr[0], rename_vars(expr[1], mapping), rename_vars(expr[2], mapping))


def family_transfer():
    """Same schema under renamed families; plus a side-condition trap:
    adding times is right sequentially, wrong for parallel work."""
    # schema: total = rate*(t1+t2) mis-claimed as rate*t1 + t2
    families = [('speed', 'd', 'v'), ('flow', 'V', 'q'), ('work', 'W', 'P')]
    rows = []
    for fam, total_v, rate_v in families:
        rate, t1, t2 = var(rate_v), var('t1'), var('t2')
        claim = (mul(rate, add(t1, t2)), add(mul(rate, t1), t2))
        template = (mul(A, add(B, C)), add(mul(A, B), C))  # distrib-drop
        renamed = (rename_vars(template[0], {'a': rate_v, 'b': 't1', 'c': 't2'}),
                   rename_vars(template[1], {'a': rate_v, 'b': 't1', 'c': 't2'}))
        rows.append({'family': fam, 'syntactic': syntactic_match(claim, template),
                     'similarity': similarity(claim, template),
                     'ematch_after_rename': ematch(claim, renamed)})
    # parallel vs sequential times on a grid
    values = [F(1), F(2), F(3), F(4), F(6), F(12)]
    seq_ok = par_accidental = par_total = 0
    max_rel = F(0)
    for t1, t2 in product(values, repeat=2):
        seq_ok += (t1 + t2) == (t1 + t2)
        par_total += 1
        true_t = 1 / (1 / t1 + 1 / t2)
        if t1 + t2 == true_t:
            par_accidental += 1
        max_rel = max(max_rel, (t1 + t2) / true_t)
    return rows, {'grid': par_total, 'sequential_correct': seq_ok,
                  'parallel_accidental': par_accidental,
                  'parallel_max_overestimate_ratio': max_rel}


def chain_census(length=6, values=(F(1, 2), F(1), F(2), F(3))):
    """Algebraic step chain x_{k+1}=x_k+c; one mistaken step multiplies
    instead of adding.  Repair at the mistaken step vs at the end:
    final error as a function of position, exact over a grid."""
    rows = []
    for pos in range(length):
        total = accidental = 0
        max_err = F(0)
        err_sum = F(0)
        for x0, c in product(values, repeat=2):
            true_x = x0 + length * c
            x = x0
            for k in range(length):
                x = x * c if k == pos else x + c
            total += 1
            err = abs(x - true_x)
            err_sum += err
            max_err = max(max_err, err)
            accidental += err == 0
        rows.append({'mistake_position': pos, 'grid': total,
                     'accidental': accidental, 'mean_error': err_sum / total,
                     'max_error': max_err})
    return rows


def threshold_sweep(steps=2):
    pos, neg = [], []
    for name, tl, tr in TEMPLATES:
        for layer in claim_variants(tl, tr, steps):
            for claim in layer:
                pos.append(similarity(claim, (tl, tr)))
        for _, cl, cr in CORRECT_CLAIMS:
            for layer in claim_variants(cl, cr, steps):
                for claim in layer:
                    neg.append(similarity(claim, (tl, tr)))
    rows = []
    for t in (F(1, 2), F(3, 5), F(2, 3), F(3, 4), F(4, 5), F(9, 10), F(1)):
        rows.append({'threshold': t, 'recognized': sum(s >= t for s in pos),
                     'positives': len(pos), 'false_fire': sum(s >= t for s in neg),
                     'negatives': len(neg)})
    return rows


def ablation_census(max_size=5, leaves=None):
    """Leave-one-rule-out recall from the full sound rule set."""
    if leaves is None:
        leaves = [var('a'), var('b'), var('c'), ZERO, ONE]
    exprs = expressions_by_size(leaves, max_size)
    polys = [tuple(sorted(polynomial(e).items())) for e in exprs]
    groups = {}
    for p in polys:
        groups[p] = groups.get(p, 0) + 1
    semantic_pairs = sum(c * (c - 1) // 2 for c in groups.values())
    rows = []
    for drop in (None, 'comm', 'assoc', 'identity', 'distrib', 'fold'):
        rules = SOUND_RULES if drop is None else SOUND_RULES - {drop}
        eg = EGraph()
        roots = [eg.add_expr(e) for e in exprs]
        stats = saturate(eg, rules)
        by_class = {}
        for i, r in enumerate(roots):
            by_class.setdefault(eg.find(r), []).append(i)
        proved = sum(len(v) * (len(v) - 1) // 2 for v in by_class.values())
        rows.append({'dropped': drop or '-', 'proved_pairs': proved,
                     'semantic_pairs': semantic_pairs,
                     'recall': F(proved, semantic_pairs),
                     'enodes': stats['enodes'], 'classes': stats['classes'],
                     'rounds': stats['rounds']})
    return rows
