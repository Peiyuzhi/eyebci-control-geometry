"""Frozen exploratory EyeBCI geometry validation; original project is read-only."""
from __future__ import annotations
import argparse
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np

from src.thresholds import value

HERE = Path(__file__).resolve().parent
PROJECT = HERE
BASE = PROJECT
DATA_ROOT = Path(os.environ.get("EYEBCI_DERIVED_ROOT", "data/derived"))
sys.path.insert(0, str(BASE))
sys.path.insert(0, str(BASE / 'scripts'))
import run_eyebci_full_label_audit as old
from src.data.session import load_session, epoch_trials
from src.data.ocular_supervision import detect_eog_event_times, _events_inside_windows
from src.method.ocular_cov import blink_cov
from geometry import matched_random, diagnostics

ARMS = ('raw', 'uniform', 'random_rank6', 'random_R')
OLD = json.loads((HERE / 'figure_data/eye_full.json').read_text())
OLD_ENERGY = json.loads((HERE / 'figure_data/surrogate_energy.json').read_text())


def sha(path: Path) -> str:
    """Hash source or input bytes."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def energy_cov(subject: dict, subject_path: Path, channels: list[str]) -> dict:
    """Compute event-matched and original event-union covariance diagnostics."""
    totals = {'aligned': None, 'original': None}
    counts = {'aligned': 0, 'original': 0}
    session_counts = {}
    for session_name in subject['included_sessions']:
        session = load_session(subject_path / f'{session_name}.npz')
        _, _, starts = epoch_trials(session, 'ME', old.TMIN, old.TMAX)
        all_heog = detect_eog_event_times(session.heo, session.sfreq)
        aligned = _events_inside_windows(all_heog, np.column_stack((starts, starts + old.TMAX - old.TMIN)), value("half_window_s"))
        original = np.sort(np.concatenate((all_heog, np.asarray(session.blink_t).ravel())))
        index = [list(map(str, session.ch_names)).index(c) for c in channels]
        x = session.X.astype(np.float64)[index]
        session_counts[session_name] = {}
        for endpoint, events in [('aligned', aligned), ('original', original)]:
            cov, n = blink_cov(x, session.sfreq, events, half_win_s=value("half_window_s"))
            if n == 0:
                raise ValueError('zero event covariance')
            totals[endpoint] = cov * n if totals[endpoint] is None else totals[endpoint] + cov * n
            counts[endpoint] += n
            session_counts[session_name][endpoint] = int(n)
    assert counts['aligned'] == subject['n_heog_full_events']
    return {'cov': {e: totals[e] / counts[e] for e in totals}, 'counts': counts, 'sessions': session_counts}


def fit_seed(seed: int, channels: np.ndarray) -> dict:
    """Refit original GEVD models and verify historical filter fingerprints."""
    paths = old._subject_paths(DATA_ROOT / 'MI', old.DEVELOPMENT_SUBJECTS)
    models, diag = old._fit_seed_models(paths, channels, seed)
    reference = next(r for r in OLD['seed_records'] if r['event_seed'] == seed)
    assert diag['filter_sha256'] == reference['development']['filter_sha256'], f'filter drift seed={seed}'
    model = models['uniform']
    # 从 A=RW 恢复同次拟合的正则化 R；不用测试集估计。
    r = np.linalg.solve(model.filters_.T, model.patterns_.T).T
    r = (r + r.T) / 2
    for other in models.values():
        np.testing.assert_allclose(r @ other.filters_, other.patterns_, atol=1e-10, rtol=1e-10)
    keep = np.setdiff1d(np.arange(len(channels)), model.ocular_idx_)
    random = old.fixed_rank_random_projection(len(channels), old.SELECTED_K,
        seed=old.derive_session_seed(seed, 'random_rank6'))
    matrices = {'raw': np.eye(len(channels)),
                'uniform': model.patterns_[:, keep] @ model.filters_[:, keep].T,
                'random_rank6': random, 'random_R': matched_random(r, random)}
    diag['matrices'] = {a: diagnostics(matrices[a], r, old.SELECTED_K) for a in ('uniform', 'random_R')}
    diag['R_sha256'] = old._array_sha256(r)
    return {'seed': seed, 'matrices': matrices, 'diagnostics': diag}


def evaluate_subject(index: int, channels: list[str], fitted: list[dict], out: str) -> dict:
    """Evaluate all fixed seeds for one held-out subject on unchanged labels/folds."""
    name = old.AUDIT_SUBJECTS[index]
    path = DATA_ROOT / 'ME' / name
    records = []
    energy = None
    started = time.time()
    for fit in fitted:
        seed = fit['seed']
        subject = old.load_subject_full_label_audit(path, 'ME', old.TMIN, old.TMAX, seed=seed, fixed_channels=channels)
        ref = next(s for s in next(r for r in OLD['seed_records'] if r['event_seed'] == seed)['subjects'] if s['subject'] == name)
        assert subject['full_label_sha256'] == ref['full_label_sha256']
        assert subject['included_sessions'] == ref['included_sessions']
        if energy is None:
            energy = energy_cov(subject, path, channels)
        fold_seed = seed + index * 100
        probes, energies, drift = {}, {}, {}
        front = [channels.index(c) for c in ('Fp1', 'Fpz', 'AF3', 'AF4')]
        for arm in ARMS:
            matrix = fit['matrices'][arm]
            transformed = old._apply_matrix(matrix, subject['epochs'])
            arm_index = old.EVALUATION_ARMS.index('random_rank6' if arm == 'random_R' else arm)
            probe = old.empirical_null_probe(transformed, subject['y_ocular'], subject['groups'], subject['session_ids'],
                n_splits=len(np.unique(subject['groups'])), n_permutations=value("probe_null_permutations"),
                seed=fold_seed + arm_index, fold_seed=fold_seed)
            assert probe['fold_test_indices'] == ref['fold_test_indices']
            probes[arm] = old._compact_probe(probe)
            if arm != 'random_R':
                drift[arm] = {key: float(probes[arm][key] - ref['probes'][arm][key])
                             for key in ('observed_auroc', 'null_median', 'auroc_excess')}
                assert max(map(abs, drift[arm].values())) < 1e-10, (name, seed, arm, drift[arm])
            energies[arm] = {}
            for endpoint, sigma in energy['cov'].items():
                ratio = float(np.trace((matrix @ sigma @ matrix.T)[np.ix_(front, front)]) / np.trace(sigma[np.ix_(front, front)]))
                energies[arm][endpoint] = ratio
                if arm == 'raw':
                    assert abs(ratio - 1) < 1e-10
            if arm != 'random_R':
                eold = next(s for s in OLD_ENERGY['per_subject'] if s['subject'] == name)
                oldval = eold['rho_by_seed'][arm][list(old.EVENT_SEEDS).index(seed)]
                assert abs(energies[arm]['original'] - oldval) < 1e-10, ('energy drift', name, arm, seed)
        records.append({'seed': seed, 'probes': probes, 'energy_ratio': energies, 'historical_probe_difference': drift})
        print(f'{name} {seed}: complete ({time.time()-started:.1f}s)', flush=True)
    result = {'subject': name, 'label_sha256': subject['full_label_sha256'],
              'n_epochs': len(subject['y_ocular']), 'n_positive': int(sum(subject['y_ocular'])),
              'energy_event_counts': energy['counts'], 'session_event_counts': energy['sessions'], 'records': records}
    Path(out, f'{name}.json').write_text(json.dumps(result, indent=2))
    return result


def bootstrap(values: list[float]) -> dict:
    """Subject-only percentile interval after averaging seeds within subject."""
    x = np.asarray(values)
    draws = np.random.default_rng(old.BOOTSTRAP_SEED).integers(0, len(x), (old.BOOTSTRAP_RESAMPLES, len(x)))
    return {'mean': float(x.mean()), 'median': float(np.median(x)),
            'ci95': np.percentile(x[draws].mean(axis=1), [2.5, 97.5]).tolist(),
            'per_subject': x.tolist(), 'n_positive': int(sum(x > 0)), 'n': len(x)}


def main(out: Path) -> None:
    """Run one fully frozen exploratory configuration through adapter-local."""
    out.mkdir(parents=True, exist_ok=True)
    evidence = json.loads((HERE / 'experiments/EXP001-geometry/input_verification.json').read_text())
    assert len(evidence['files']) == 55
    assert all(v['matches_r0016'] for v in evidence['files'].values())
    assert all(v['matches_r0016'] for v in evidence['code'].values())
    geometry_archive = 'experiments/EXP001-geometry/runs/r0003/metrics.json'
    for line in (HERE / 'archive.sha256').read_text().splitlines():
        expected, path = line.split('  ', 1)
        if path in ('figure_data/eye_full.json', 'figure_data/surrogate_energy.json', geometry_archive):
            assert sha(HERE / path) == expected
    pinned = []
    for relative, info in evidence['files'].items():
        path = DATA_ROOT / relative
        handle = path.open('rb')
        assert hashlib.sha256(handle.read()).hexdigest() == info['sha256']
        pinned.append(handle)
    for line in (HERE / 'config/geometry_code.sha256').read_text().splitlines():
        expected, relative = line.split('  ', 1)
        assert sha(BASE / relative) == expected
    print('runtime', sys.version, 'numpy', np.__version__, flush=True)
    channels = old.derive_shared_good_channels(old._subject_paths(DATA_ROOT / 'MI', old.DEVELOPMENT_SUBJECTS))
    assert list(map(str, channels)) == OLD['design']['common_channels']
    started = time.time()
    with ProcessPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(fit_seed, seed, channels) for seed in old.EVENT_SEEDS]
        fitted = []
        for future in futures:
            item = future.result(); fitted.append(item)
            print('verified fit', item['seed'], flush=True)
    np.savez_compressed(out / 'operator_matrices.npz', **{f"{f['seed']}_{a}":m for f in fitted for a,m in f['matrices'].items()})
    with ProcessPoolExecutor(max_workers=8) as pool:
        futures = [pool.submit(evaluate_subject, i, list(map(str, channels)), fitted, str(out)) for i in range(len(old.AUDIT_SUBJECTS))]
        subjects = [f.result() for f in futures]
    comparisons = {}
    for endpoint in ('auroc_excess', 'aligned', 'original'):
        means = {}
        for arm in ARMS:
            means[arm] = [float(np.mean([r['probes'][arm]['auroc_excess'] if endpoint == 'auroc_excess' else r['energy_ratio'][arm][endpoint] for r in s['records']])) for s in subjects]
        comparisons[endpoint] = {'arm_means': {a: bootstrap(v) for a,v in means.items()}, 'contrasts': {}}
        for a,b in [('random_R','uniform'),('random_rank6','uniform'),('random_R','random_rank6'),('uniform','raw'),('random_R','raw')]:
            comparisons[endpoint]['contrasts'][f'{a}_minus_{b}'] = bootstrap((np.asarray(means[a])-means[b]).tolist())
    ci = comparisons['auroc_excess']['contrasts']['random_R_minus_uniform']['ci95']
    result = {'status': 'EXPLORATORY', 'primary_verdict': 'positive_separation' if ci[0]>0 else 'negative_reversal' if ci[1]<0 else 'unresolved',
              'comparisons': comparisons, 'subjects': subjects,
              'operator_diagnostics': {str(f['seed']): f['diagnostics'] for f in fitted},
              'all_historical_baseline_checks_passed': True,
              'plan_sha256': json.loads((HERE / geometry_archive).read_text())['plan_sha256'], 'wall_seconds': time.time()-started,
              'input_verification_sha256': sha(HERE/'experiments/EXP001-geometry/input_verification.json'),
              'code_sha256': {p.name:sha(p) for p in HERE.glob('*.py')}}
    (out/'metrics.json').write_text(json.dumps(result, indent=2))
    print(result['primary_verdict'], comparisons['auroc_excess']['contrasts'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    main(args.out)
