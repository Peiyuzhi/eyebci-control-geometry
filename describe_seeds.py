"""Describe shared-seed variation on the fixed simulation grid; no inference."""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from statistics import fmean, quantiles

ROOT = Path(__file__).resolve().parent
INPUT = ROOT / 'figure_data/simulation.json'
METHODS = [('eog_regression', 'LS-EOG regression', 'Eogreg'),
 ('oracle_gevd_k4', 'Oracle GEVD, $k{=}4$', 'Oracle'),
 ('overaggressive_k12', 'Oracle GEVD, $k{=}12$', 'Overagg'),
 ('uniform_gevd_k4', 'Uniform GEVD', 'Unigevd'),
 ('raw', 'Raw (no removal)', 'Raw'), ('random_rank4', 'Random rank-$4$', 'Randfour'),
 ('guarded_gevd_k4', 'Guarded GEVD', 'Guagevd')]
FIELDS = [('rho_residual_ocular','Rho'),('delta_brain_distortion','Delta'),('U_equal','U')]


def summarize(data: dict) -> tuple[list, dict]:
    """Check units, recompute descriptive quartiles, and emit a native table."""
    groups: dict[int, list[dict]] = defaultdict(list)
    for cell in data['cells']:
        groups[cell['seed']].append(cell)
    assert len(data['cells']) == 360 and len(groups) == 20
    conditions = {(c['occupancy'],c['sd_ratio'],c['association']) for c in data['cells']}
    assert len(conditions) == 18
    for cells in groups.values():
        assert len(cells) == 18
        assert {(c['occupancy'],c['sd_ratio'],c['association']) for c in cells} == conditions
    rows, summary = [], {}
    for method, _, prefix in METHODS:
        summary[method] = {}
        for field, suffix in FIELDS:
            vals = [fmean(c['truth'][method][field] for c in groups[seed]) for seed in sorted(groups)]
            q1, _, q3 = quantiles(vals, n=4, method='inclusive')
            mean = fmean(c['truth'][method][field] for c in data['cells'])
            assert abs(fmean(vals)-mean) < 1e-12
            summary[method][field] = dict(mean=mean,q1=q1,q3=q3,iqr=q3-q1)
            for seed,value in zip(sorted(groups),vals):
                rows.append([method,field,seed,18,value])
    return rows, summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize the archived Table 1 simulation grid.")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    data = json.loads(INPUT.read_text())
    rows, summary = summarize(data)
    with (out/'seed_means.csv').open('w', newline='') as f:
        w=csv.writer(f);w.writerow(['method','endpoint','seed','n_conditions','mean']);w.writerows(rows)
    result = {'source_sha256':hashlib.sha256(INPUT.read_bytes()).hexdigest(),
              'unit':'seed mean over 18 equally weighted fixed conditions',
              'n_seeds':20,'n_conditions':18,'n_cell_runs':360,
              'quantile_method':'inclusive / linear interpolation, h=(n-1)p',
              'interpretation':'descriptive quartiles; not a confidence interval','summary':summary}
    (out/'seed_summary.json').write_text(json.dumps(result,indent=2)+'\n')
    lines = [r'\begin{table}[htbp]',r'\centering',
        r'\caption{Archived simulation means and seed quartiles [Q1,Q3], ordered by $U$. Each of 20 seeds first averages 18 fixed conditions equally. Quartiles describe those seed means, not confidence intervals or 360 independent samples; lower is better.}',
        r'\label{tab:seed-quartiles}',r'\setlength{\tabcolsep}{5pt}',r'\begin{tabular}{@{}lccc@{}}',r'\toprule',
        r'Method & $\rho$ & $\delta$ & $U=\rho+\delta$ \\',r'\midrule']
    for method,label,prefix in METHODS:
        cells=[]
        for field,suffix in FIELDS:
            d=summary[method][field]

            cells.append(r'\Tru'+prefix+suffix+'{} ['+f"{d['q1']:.3f},{d['q3']:.3f}"+']')
        lines.append(label+' & '+' & '.join(cells)+r' \\')
    lines += [r'\bottomrule',r'\end{tabular}',r'\end{table}']
    (out/'seed_quartiles.tex').write_text('\n'.join(lines)+'\n')
    # The published table layout references the original macro names.
    (out / "table1.tex").write_bytes((ROOT / "generated/seed_table_final.tex").read_bytes())
    macros = [
        rf"\newcommand{{\Tru{prefix}{suffix}}}{{{summary[method][field]['mean']:.4f}}}"
        for method, _, prefix in METHODS for field, suffix in FIELDS
    ]
    (out / "table1_numbers.tex").write_text("\n".join(macros) + "\n")
    weights = [('U_equal',1,1),('U_w25_75',.25,.75),('U_w75_25',.75,.25)]
    sensitivity = [r'\begin{table}[htbp]',r'\centering',
        r'\caption{Mean costs read from the archived composite fields. No weighting was fitted in this revision.}',
        r'\begin{tabular}{@{}lrrr@{}}',r'\toprule',
        r'Method & $U$ & $U_{25,75}$ & $U_{75,25}$ \\',r'\midrule']
    for method,label in [('raw','Raw'),('guarded_gevd_k4','Guarded GEVD')]:
        values=[]
        for field,a,b in weights:
            for cell in data['cells']:
                truth=cell['truth'][method]
                assert abs(truth[field]-a*truth['rho_residual_ocular']
                           -b*truth['delta_brain_distortion']) < 1e-12
            values.append(fmean(c['truth'][method][field] for c in data['cells']))
        sensitivity.append(label+' & '+' & '.join(f'{v:.4f}' for v in values)+r' \\')
    sensitivity += [r'\bottomrule',r'\end{tabular}',r'\end{table}']
    (out/'weight_sensitivity.tex').write_text('\n'.join(sensitivity)+'\n')
    print('360 cells; 20 seeds; 18 conditions per seed; 21 endpoint summaries written.')


if __name__ == '__main__':
    main()
