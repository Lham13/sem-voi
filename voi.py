"""One-step cost-aware acquisition and specimen-level evaluation. Standard library only."""
from itertools import permutations, product
from math import exp, sqrt
from statistics import mean, pstdev

START = 'bse_low'
EXTRA = ('se_low', 'bse_high', 'se_high')
PRICES = (0, 0.5, 1, 2, 5, 10)
TOL = 5.0


def avg(values):
    values = [v for v in values if v is not None]
    return mean(values) if values else None


def err(row, view):
    return abs(row['observations'][view]['fraction'] - row['reference'])


def risks(inner, features, observed):
    """Expected absolute errors from the eight cross-fitted training regions.

    The query carries only features of the currently acquired view. The same
    weights apply to every outcome, so predicted differences are paired gains.
    """
    vectors = [r['observations'][observed]['features'] for r in inner]
    scale = [max(pstdev(col), 1e-6) for col in zip(*vectors)]
    ds = [mean(((a-b)/s)**2 for a,b,s in zip(x,features,scale)) for x in vectors]
    weights = [exp(-0.5*(d-min(ds))) for d in ds]
    return {v: sum(w*err(r,v) for r,w in zip(inner,weights))/sum(weights)
            for v in (START, *EXTRA)}


def decide(predicted, costs, price):
    """Prices in pp per million dwell-microseconds × pixels. Zero gain means stop."""
    net = {v: predicted[START]-predicted[v]-price*costs[v] for v in EXTRA}
    choice = max(net, key=net.get)
    return choice if net[choice] > 0 else START


def replay(folds, price=1.0, policy='voi', gate=None, plans=None, prior=False):
    if price < 0:
        raise ValueError('Negative prices are invalid')
    out = []
    for fold in folds:
        for row in fold['test']:
            # The policy sees a BSE report and available prices. Test outcomes
            # and the other reports are not passed to the decision function.
            first = row['observations'][START]
            cost = row['cost']
            pre = risks(fold['inner'], first['features'], START)
            if prior:
                # Exploratory safeguard against outlying initial estimates.
                # Ignore image similarity for current risk only.
                pre[START] = mean(abs(first['fraction']-t['reference']) for t in fold['inner'])
            if plans is not None:
                view = plans[row['roi']]
            elif policy=='voi':
                view = decide(pre, cost, price)
            elif policy=='training_mean':
                view = START
            elif policy in (START, *EXTRA):
                view = policy
            else:
                raise ValueError(policy)
            final = row['observations'][view]
            post = pre[START] if view==START else risks(fold['inner'], final['features'], view)[view]
            estimate = fold['mean'] if policy=='training_mean' else final['fraction']
            accepted = gate is None or post <= gate
            extra = cost[view] if view != START else 0.0
            # Evaluation starts here. No reference is passed to decide().
            ref = row['reference']
            error = abs(estimate-ref)
            out.append(dict(specimen=fold['held_out'], roi=row['roi'], first_pct=first['fraction'],
                            view=view, cost_M=cost[START]+extra, extra_M=extra,
                            prior_risk_pp=pre[START], predicted_gain_pp=pre[START]-pre[view],
                            net_pp=pre[START]-pre[view]-price*extra,
                            **{f'gain_{v}_pp':pre[START]-pre[v] for v in EXTRA},
                            **{f'cost_{v}_M':cost[v] for v in EXTRA},
                            final_risk_pp=post if policy!='training_mean' else None,
                            accepted=accepted, estimate_pct=estimate, reference_pct=ref,
                            error_pp=error, actual_gain_pp=abs(first['fraction']-ref)-error,
                            wrong=accepted and error>TOL))
    return out


def summarize(rows):
    """Equally weight specimens. Skip empty folds for conditional statistics."""
    groups = [[r for r in rows if r['specimen']==s] for s in sorted({r['specimen'] for r in rows})]
    kept = [[r for r in g if r['accepted']] for g in groups]
    n = len(rows)
    wrong = sum(r['wrong'] for r in rows)
    accepted = sum(map(len,kept))
    return dict(regions=n, upgrades=sum(r['view']!=START for r in rows),
                accepted=accepted, correct=accepted-wrong, wrong=wrong,
                coverage=mean(len(k)/len(g) for k,g in zip(kept,groups)),
                wrong_all=mean(mean(r['wrong'] for r in g) for g in groups),
                wrong_accepted=avg(avg(r['wrong'] for r in k) for k in kept),
                pooled_wrong_accepted=wrong/accepted if accepted else None,
                mae_pp=avg(avg(r['error_pp'] for r in k) for k in kept),
                cost_M=mean(mean(r['cost_M'] for r in g) for g in groups),
                total_M=sum(r['cost_M'] for r in rows), nonempty_folds=sum(bool(k) for k in kept))


def match(folds, rows):
    """Enumerate every distinct cost-matched permutation of the chosen views.

    Match both detector counts and exact spend in each specimen. The risk
    alternative prioritizes the highest predicted BSE errors for upgrades.
    """
    alternatives, high_risk, random_mae = [], {}, []
    for fold in folds:
        subset = [r for r in rows if r['specimen']==fold['held_out']]
        roi = [r['roi'] for r in subset]
        options = sorted(set(permutations(r['view'] for r in subset)))
        target = sum(r['extra_M'] for r in subset)
        feasible = [p for p in options if abs(sum(r[f'cost_{v}_M'] for v,r in zip(p,subset)
                                                  if v!=START)-target)<1e-8]
        alternatives.append(len(feasible))
        def priority(p):
            return sum(r['prior_risk_pp'] for v,r in zip(p,subset) if v!=START)
        high_risk.update(zip(roi,max(feasible,key=priority)))
        errors = {r['roi']:{v:err(r,v) for v in (START,*EXTRA)} for r in fold['test']}
        random_mae.append([mean(errors[i][v] for i,v in zip(roi,p)) for p in feasible])
    distribution = [mean(values) for values in product(*random_mae)]
    return dict(plans=len(distribution), by_fold=alternatives, mean_pp=mean(distribution),
                min_pp=min(distribution), max_pp=max(distribution)), high_risk


def experiment(folds, price=1.0, gate=5.0, prior=False):
    paths = {p:replay(folds,price,policy=p) for p in ('training_mean', START, *EXTRA)}
    paths['voi'] = replay(folds,price,prior=prior)
    paths['voi_gate'] = replay(folds,price,gate=gate,prior=prior)
    random, plan = match(folds,paths['voi'])
    paths['risk_matched'] = replay(folds,price,plans=plan,prior=prior)
    return paths, random
