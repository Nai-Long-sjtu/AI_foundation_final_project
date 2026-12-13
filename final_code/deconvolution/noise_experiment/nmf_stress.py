"""Reproduce the clean pseudo-bulks, then increase Gaussian noise at fixed NMF rank."""

from final_code.paths import EXTERNAL_EXPERIMENT, PROJECT

from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse
import json
import sys
import warnings

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.sparse import hstack
from scipy.spatial.distance import cdist
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
SAMPLES = PROJECT / "train_sample"
CASES = EXTERNAL_EXPERIMENT / "cases.tsv"
SOURCE = PROJECT / "combined_CELLxGENE"
from final_code.preparation.bulk_generation.generate_train_samples import mean_weights, sampling_pools
from final_code.preparation.bulk_generation.generate_bulk import EXPERIMENT_CELLS_PER_BULK, read_marker_inputs, weighted_expression
from final_code.deconvolution.NMF import nmf

LEVELS = (0., .01, .025, .05, .075, .10, .15, .20, .30, .45, .65, 1., 1.5, 2., 3., 5., 8., 12.)
REPLICATES = 3
NOISE_SEED = 41307
BASE = HERE / "clean"
STATS = HERE / "levels"


def read(path):
    return pd.read_csv(path, sep="\t", index_col=0)


def rebuild(args):
    source, cases, seed = args
    names, groups, genes = read_marker_inputs(source)
    pools = dict(zip(names, sampling_pools(groups, len(names)), strict=True))
    weights, inputs = [], []
    for case, record in cases:
        folder = Path(case["folder"])
        x = read(case["bulk"])
        if x.index.to_list() != genes:
            raise ValueError(f"Bulk and source genes differ for {case['id']}")
        known_types = record["bulk_types"]
        ratios = read(folder / "trueRatio.txt").loc[known_types, x.columns].to_numpy().T
        quotas = np.rint(ratios * EXPERIMENT_CELLS_PER_BULK).astype(int)
        assert np.allclose(quotas / EXPERIMENT_CELLS_PER_BULK, ratios) and np.all(quotas > 0)
        stream = record["random_stream"]
        rng = np.random.default_rng(np.random.SeedSequence([seed, 2, stream]))
        weights.append(mean_weights([pools[name] for name in known_types], quotas, len(groups), rng))
        inputs.append((case, record, x, ratios, quotas))

    with threadpool_limits(1):
        values = weighted_expression(source / "singleCellExpr.txt", genes, hstack(weights, format="csr"))
    start = 0
    audits = []
    for (case, record, x, ratios, quotas), weights_for_case in zip(inputs, weights, strict=True):
        end = start + weights_for_case.shape[1]
        means = values[:, start:end].reshape(len(genes), *ratios.shape)
        start = end
        clean = np.einsum("gmc,mc->gm", means, ratios)
        truth = read(Path(case["folder"]) / "trueExpr.txt").loc[genes, record["bulk_types"]].to_numpy()
        regenerated_truth = np.einsum("gmc,mc->gc", means, quotas) / quotas.sum(axis=0)
        rms = np.sqrt(np.mean(clean**2))
        rng = np.random.default_rng(np.random.SeedSequence([seed, 3, record["random_stream"]]))
        # Advance past the uniform draw and use the exact manifest amplitude,
        # including any scenario-specific multiplier used in the original run.
        rng.random()
        relative = record["sigma_over_clean_rms"]
        np.testing.assert_allclose(rms * relative, record["gaussian_sigma"], atol=2e-7, rtol=1e-9)
        noise = rng.normal(scale=record["gaussian_sigma"], size=clean.shape)
        published = np.maximum(clean + noise, 0)
        np.testing.assert_allclose(published, x.to_numpy(), atol=2e-7, rtol=1e-9)
        np.testing.assert_allclose(regenerated_truth, truth, atol=2e-7, rtol=1e-9)
        np.savez_compressed(BASE / f"{case['id']}.npz", clean=clean, expr=truth, ratio=ratios.T,
                            names=np.array(record["bulk_types"]), genes=np.array(genes))
        audits.append(dict(batch=case['id'], clean_rms=rms, original_relative_sigma=relative,
                           max_noisy_bulk_difference=np.max(np.abs(published - x.to_numpy())),
                           max_expression_difference=np.max(np.abs(regenerated_truth-truth))))
    return audits


def clean_bulks(cases, manifest, pool):
    BASE.mkdir(exist_ok=True)
    audit = BASE / 'reconstruction.csv'
    if audit.is_file() and all((BASE / f'{r["id"]}.npz').is_file() for r in cases):
        return
    records = {r['path']: r for r in manifest['records']}
    donors = defaultdict(list)
    for case in cases:
        record = records[Path(case['folder']).relative_to(SAMPLES).as_posix()]
        donors[SOURCE / record['tissue'] / record['bulk_donor']].append((case, record))
    audit_rows = []
    tasks = [(source, items, manifest['seed']) for source, items in donors.items()]
    for i, results in enumerate(pool.map(rebuild, tasks), 1):
        audit_rows.extend(results)
        print(f'Clean reconstruction verified for {i}/{len(tasks)} donors', flush=True)
    pd.DataFrame(audit_rows).to_csv(audit, index=False)


def fit_case(args):
    case, sigma, reps, seed, iterations = args
    with np.load(BASE / f'{case["id"]}.npz', allow_pickle=False) as data:
        clean, truth, ratio = data['clean'], data['expr'], data['ratio']
    rms = np.sqrt(np.mean(clean**2))
    uniform_mae = np.abs(ratio - 1 / len(ratio)).mean() * 100
    nmf.SEED, nmf.NMF_MAX_ITER = seed, iterations
    rows = []
    for rep in range(reps):
        rng = np.random.default_rng(np.random.SeedSequence([NOISE_SEED, int(case['id'][1:]), rep]))
        # The same standard-normal draw is reused across all levels of this replicate.
        added = clean + rng.normal(size=clean.shape) * sigma * rms
        x = added.clip(0)
        result = dict(batch=case['id'], scene=case['scene'], rank=case['rank'], replicate=rep,
                      sigma_over_rms=sigma, sigma=sigma*rms, uniform_mae_pp=uniform_mae,
                      clipped_fraction=(added < 0).mean(),
                      realized_relative_error=np.linalg.norm(x-clean)/np.linalg.norm(clean))
        try:
            with threadpool_limits(1), warnings.catch_warnings(record=True) as notes:
                warnings.simplefilter('always', ConvergenceWarning)
                prob, spectra = nmf.fit_components(np.ascontiguousarray(x.T), case['rank'])
            order = linear_sum_assignment(cdist(truth.T, spectra.T))[1]
            probability = prob[:, order].T
            spectra = spectra[:, order]
            result['hit_iteration_cap'] = any(issubclass(w.category, ConvergenceWarning) for w in notes)
            result['proportion_mae_pp'] = 100 * np.abs(probability-ratio).mean()
            result['expression_mae'] = np.abs(spectra-truth).mean()
            centered = truth - truth.mean(0)
            estimate = spectra - spectra.mean(0)
            corr = np.sum(centered*estimate, axis=0) / np.maximum(np.linalg.norm(centered, axis=0) *
                                                                 np.linalg.norm(estimate, axis=0), 1e-12)
            result['median_profile_pearson'] = np.median(corr)
            result['relative_bulk_residual'] = np.linalg.norm(x-spectra@probability) / np.linalg.norm(x)
            result['failed'] = False
            result['unstable'] = result['proportion_mae_pp'] >= uniform_mae or np.median(corr) < .5
            result['error'] = ''
        except (RuntimeError, ValueError, np.linalg.LinAlgError) as error:
            result.update(failed=True, hit_iteration_cap=False, unstable=True, error=str(error))
        rows.append(result)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=5)
    args = parser.parse_args()
    cases = pd.read_csv(CASES, sep='\t').to_dict('records')
    manifest = json.loads((SAMPLES / 'manifest.json').read_text(encoding='utf-8'))
    iteration_limits = {r['path']: r['nmf']['iteration_limit'] for r in manifest['records'] if 'nmf' in r}
    STATS.mkdir(exist_ok=True)
    output = []
    consecutive = 0
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        clean_bulks(cases, manifest, pool)
        def evaluate_level(relative):
            cache = STATS / f'{relative:g}.csv'
            if cache.is_file():
                table = pd.read_csv(cache)
            else:
                jobs = [(c, relative, REPLICATES if relative else 1, manifest['nmf_seed'],
                         iteration_limits[Path(c['folder']).relative_to(SAMPLES).as_posix()]) for c in cases]
                data = [entry for result in pool.map(fit_case, jobs) for entry in result]
                table = pd.DataFrame(data)
                table.to_csv(cache, index=False)
            assert len(table) == len(cases) * (REPLICATES if relative else 1)
            unstable = table.groupby('batch').unstable.mean().ge(.5)
            print(f'Sigma/RMS={relative:g} | {unstable.sum()}/{len(unstable)} unstable batches', flush=True)
            return table, unstable.mean()

        last_below = 0.
        first_above = None
        for relative in LEVELS:
            table, share = evaluate_level(relative)
            output.append(table)
            if share < .5:
                last_below = relative
                first_above = None
            elif first_above is None:
                first_above = relative
            consecutive = consecutive + 1 if share >= .5 else 0
            if consecutive == 2:
                for intermediate in np.linspace(last_below, first_above, 5)[1:-1]:
                    table, _ = evaluate_level(intermediate)
                    output.append(table)
                break
    combined = pd.concat(output, ignore_index=True).sort_values(['sigma_over_rms','batch','replicate'])
    combined.to_csv(HERE / 'by_batch.csv', index=False, encoding='utf-8-sig')


if __name__ == '__main__':
    main()
