"""Run with python3 run.py in VS Code. No packages or network required."""
import argparse
import csv
import json
from pathlib import Path
from voi import PRICES, experiment, summarize

ROOT = Path(__file__).resolve().parent


def save_csv(path, rows):
    with path.open('w',newline='',encoding='utf8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def show(paths, random):
    print(f"{'Policy':<18} {'Extra':>5} {'Accept':>7} {'Wrong':>6} {'MAE pp':>8} {'Cost M':>8}")
    for name, rows in paths.items():
        s = summarize(rows)
        mae = '—' if s['mae_pp'] is None else f"{s['mae_pp']:.2f}"
        print(f"{name:<18} {s['upgrades']:>5} {s['accepted']:>7} {s['wrong']:>6} {mae:>8} {s['cost_M']:>8.3f}")
    print(f"Matched random MAE {random['mean_pp']:.2f} pp over {random['plans']} possible plans.")
    print("MAE is conditional on acceptance. Cost includes every acquired view.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--price',type=float,default=1.0,help='Error points per million proxy units')
    parser.add_argument('--gate',type=float,default=5.0,help='Abstain above this estimated error in pp')
    parser.add_argument('--out',type=Path,default=ROOT/'results')
    args = parser.parse_args()
    if not (0<=args.price<1e6 and 0<=args.gate<=100):
        parser.error('Expected a finite price from 0 to <1e6 and gate from 0 to 100.')
    folds = json.loads((ROOT/'data'/'folds.json').read_text())
    out = args.out
    out.mkdir(exist_ok=True,parents=True)
    paths, random = experiment(folds,args.price,args.gate)
    print('Primary • similarity-weighted VOI')
    show(paths,random)
    alt, other = experiment(folds,args.price,args.gate,prior=True)
    print('\nExploratory • prior-based VOI')
    show(alt,other)
    paths.update({'prior_'+k:v for k,v in alt.items() if k in ('voi','voi_gate','risk_matched')})
    summary = dict(price=args.price, gate_pp=args.gate, matched_random=random, prior_random=other,
                   policies={k:summarize(rows) for k,rows in paths.items()})
    (out/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    save_csv(out/'roi_results.csv',[dict(policy=k,**r) for k,rows in paths.items() for r in rows])
    save_csv(out/'specimens.csv', [dict(policy=k,specimen=f['held_out'],
        **summarize([r for r in rows if r['specimen']==f['held_out']]))
        for k,rows in paths.items() for f in folds])
    sweep, bundle, alt_bundle = [], [], []
    for prior, group in [(False,bundle), (True,alt_bundle)]:
        prefix = 'prior_' if prior else ''
        for p in sorted(set([*PRICES,args.price])):
            scenarios, baseline = experiment(folds,p,args.gate,prior=prior)
            stats = {k:summarize(v) for k,v in scenarios.items()}
            for mode in ('voi','voi_gate','risk_matched'):
                sweep.append(dict(price=p,policy=prefix+mode,**stats[mode],
                                  random_full_pp=baseline['mean_pp'],plans=baseline['plans']))
            group.append(dict(price=p,rows=scenarios['voi'],random=baseline,stats=stats))
    save_csv(out/'sweep.csv',sweep)
    template = (ROOT/'report.html.in').read_text()
    data = dict(default=args.price,gate=args.gate,runs=bundle,prior=alt_bundle,
                pics=json.loads((ROOT/'data'/'thumbnails.json').read_text()))
    (out/'index.html').write_text(template.replace('__RESULTS__',json.dumps(data,allow_nan=False)))
    print('Open',out/'index.html')


if __name__=='__main__':
    main()
