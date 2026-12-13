"""Regenerate donor/tissue TSV datasets and clustering figures from Tabula Sapiens."""

from final_code.paths import PROJECT

import argparse
import json
from pathlib import Path
import re
import sys
from time import perf_counter

import h5py
import numpy as np
import pandas as pd
from numba import njit, set_num_threads
from scipy.sparse import csr_matrix
from threadpoolctl import threadpool_limits

from final_code.preparation.bulk_generation.single_cell import (
    TARGET_SUM, embed_and_cluster, run_pca, save_figure, select_variable_genes,
)


INPUT_FILE = (PROJECT / "Tabula-Sapiens-v2" / "Tabula-Sapiens-v2-All-Cells.h5ad")
MIN_SAMPLE_CELLS = 1000
UNITS = 100_000  # Five fractional decimal places per exported count.
MARKER_COUNT = 800
FILENAMES = {
    "singleCellExpr.txt", "singleCellLabels.txt", "markers.txt",
    "sigGenes.txt", "signature.txt", "cellTypeExpr.txt",
}


def names_and_codes(obs, field):
    column = obs[field]
    names = column["categories"].asstr()[:]
    codes = column["codes"][:].astype(np.int32)
    if np.any(codes < 0):
        raise ValueError(f"Missing labels in {field}")
    return names, codes


def sample_plan(file):
    obs = file["obs"]
    tissues, tissue = names_and_codes(obs, "tissue_in_publication")
    donors, donor = names_and_codes(obs, "donor_id")
    raw_types, cell_type = names_and_codes(obs, "cell_type")
    names = np.array([re.sub(r"[^A-Za-z0-9]+", "_", x).strip("_") for x in raw_types])
    if len(set(names)) != len(names) or any(not name for name in names):
        raise ValueError("Cell-type labels collide after sanitizing")
    raw_ptr = file["raw/X/indptr"][:]
    nnz = np.diff(raw_ptr)
    groups = tissue * len(donors) + donor
    samples = []
    dropped = 0
    for group in np.unique(groups):
        cells = np.flatnonzero(groups == group)
        if len(cells) < MIN_SAMPLE_CELLS:
            dropped += 1
            continue
        frequencies = np.bincount(cell_type[cells], minlength=len(names))
        keep = frequencies[cell_type[cells]]*100 >= len(cells)
        selected = cells[keep]
        if not len(selected) or np.any(nnz[selected] == 0):
            raise ValueError("Missing count data in a retained sample")
        samples.append((tissues[group//len(donors)], donors[group%len(donors)], len(cells),
                        selected, names[cell_type[selected]], int(nnz[selected].sum())))
    return samples, raw_ptr, dropped


@njit(cache=True)
def copy_normalized(raw_values, raw_indices, starts, ends, expected, values, indices):
    """Write fixed-point counts, preserving the total exactly after rounding."""
    dest = 0
    for i in range(len(starts)):
        start, end = starts[i], ends[i]
        total = 0.0
        largest = start
        for j in range(start, end):
            count = np.float64(raw_values[j])
            if not np.isfinite(count) or count < 0:
                raise ValueError("Invalid raw count")
            total += count
            if raw_values[j] > raw_values[largest]:
                largest = j
        if total <= 0:
            raise ValueError("A retained cell has zero raw counts")
        scale = expected/total
        cell_start = dest
        written = 0
        for j in range(start, end):
            value = int(np.rint(np.float64(raw_values[j])*scale))
            values[dest] = value
            indices[dest] = raw_indices[j]
            dest += 1
            written += value
        # Assign the rounding remainder to the highest-count gene.
        values[cell_start+largest-start] += expected-written


def load_counts(raw, ptr, cells, shape):
    offsets = np.empty(len(cells)+1, dtype=np.int32)
    offsets[0] = 0
    np.cumsum(ptr[cells+1]-ptr[cells], out=offsets[1:])
    values = np.empty(int(offsets[-1]), dtype=np.int32)
    indices = np.empty_like(values)
    breaks = np.flatnonzero(np.diff(cells)>128)+1
    ends = np.concatenate(([0], breaks, [len(cells)]))
    for lo, hi in zip(ends[:-1], ends[1:]):
        for start in range(lo,hi,2048):
            end = min(start+2048,hi)
            first, last = ptr[cells[start]],ptr[cells[end-1]+1]
            copy_normalized(
                raw["data"][first:last], raw["indices"][first:last],
                ptr[cells[start:end]]-first, ptr[cells[start:end]+1]-first,
                TARGET_SUM*UNITS, values[offsets[start]:offsets[end]], indices[offsets[start]:offsets[end]],
            )
    matrix = csr_matrix((values,indices,offsets), shape=(len(cells),shape))
    matrix.sum_duplicates()
    matrix.eliminate_zeros()
    if not np.all(np.asarray(matrix.sum(axis=1)).ravel() == TARGET_SUM*UNITS):
        raise ValueError("Normalized per-cell totals do not match target")
    return matrix.tocsc()


@njit(cache=True)
def gene_stats(data, indices, offsets, label_codes, type_counts):
    group = np.zeros((len(offsets)-1,len(type_counts)),dtype=np.float64)
    squared = np.zeros(len(offsets)-1,dtype=np.float64)
    for row in range(len(offsets)-1):
        for j in range(offsets[row],offsets[row+1]):
            value = data[j]/UNITS
            group[row,label_codes[indices[j]]] += value
            squared[row] += value*value
    means = group.sum(axis=1)/len(label_codes)
    variances = (squared-len(label_codes)*means**2)/(len(label_codes)-1)
    return group/type_counts,means,variances


@njit(cache=True)
def format_row(columns, values, zeros, output):
    cursor = 0
    previous = 0
    for j in range(len(columns)):
        col = columns[j]
        gap = 2*(col-previous)
        output[cursor:cursor+gap] = zeros[:gap]
        cursor += gap
        output[cursor] = 9
        cursor += 1
        total = values[j]
        integer, fraction = total//UNITS,total%UNITS
        divisor = 10_000
        while divisor > 1 and divisor > integer:
            divisor //= 10
        while divisor > 0:
            output[cursor] = 48 + integer//divisor
            cursor += 1
            integer %= divisor
            divisor //= 10
        if fraction:
            output[cursor] = 46
            cursor += 1
            divisor = UNITS//10
            while fraction:
                output[cursor] = 48 + fraction//divisor
                cursor += 1
                fraction %= divisor
                divisor //= 10
        previous = col+1
    gap = len(zeros)-2*previous
    output[cursor:cursor+gap] = zeros[:gap]
    cursor += gap
    output[cursor] = 10
    return cursor+1


def write_expression(path,matrix, genes, cell_ids):
    n_cells = len(cell_ids)
    zeros = np.frombuffer(b"\t0"*n_cells,dtype=np.uint8)
    output = np.empty(n_cells*12+1,dtype=np.uint8)
    buffer = memoryview(output)
    with path.open("wb",buffering=2**20) as stream:
        stream.write(("\t".join(cell_ids)+"\n").encode("utf-8"))
        for j,gene in enumerate(genes):
            first,last = matrix.indptr[j:j+2]
            stream.write(gene.encode("utf-8"))
            if first == last:
                stream.write(zeros)
                stream.write(b"\n")
            else:
                length = format_row(matrix.indices[first:last],matrix.data[first:last],zeros,output)
                stream.write(buffer[:length])


def select_markers(profiles):
    """Select up to 800 unique expressed genes, balancing cell-type coverage."""
    orders = []
    for i,target in enumerate(profiles.T):
        if profiles.shape[1]>1:
            other = np.delete(profiles,i,axis=1).max(axis=1)
            score = np.log1p(target) - np.log1p(other)
        else:
            score = np.log1p(target)
        active = np.flatnonzero(target>0)
        orders.append(iter(active[np.lexsort((-target[active],-score[active]))]))
    used = set()
    markers = [[] for _ in orders]
    while len(used)<MARKER_COUNT:
        size = len(used)
        for i,order in enumerate(orders):
            if len(used)==MARKER_COUNT:
                break
            for gene in order:
                if gene not in used:
                    used.add(gene)
                    markers[i].append(gene)
                    break
        if len(used)==size:
            break
    if any(not rows for rows in markers):
        raise ValueError("Unable to assign markers to every retained cell type")
    return markers


def sample_outputs(raw, ptr, genes, all_cell_ids, sample, staging):
    tissue,donor,before,cells,labels,_ = sample
    out = staging/"CELLxGENE"/tissue/donor
    figure = staging/"cluster_result"/tissue/f"{donor}.jpg"
    if figure.is_file() and all((out/name).is_file() for name in FILENAMES):
        return
    start = perf_counter()
    cell_ids = all_cell_ids[cells]
    if len(set(cell_ids))!=len(cells):
        raise ValueError("Nonunique cell IDs")
    matrix = load_counts(raw,ptr,cells,len(genes))
    types,codes,type_counts = np.unique(labels,return_inverse=True,return_counts=True)
    profiles,means,variances = gene_stats(matrix.data,matrix.indices,matrix.indptr,codes,type_counts)
    np.testing.assert_allclose(profiles.sum(axis=0),TARGET_SUM,atol=1e-6,rtol=0)
    selected = select_markers(profiles)
    marker_rows = [row for group in selected for row in group]

    out.mkdir(parents=True,exist_ok=True)
    pd.DataFrame({"value":labels}).to_csv(out/"singleCellLabels.txt",sep="\t",index=False)
    pd.DataFrame([(name,genes[row]) for name,group in zip(types,selected) for row in group],
                 columns=("cell_type","gene")).to_csv(out/"markers.txt",sep="\t",index=False)
    pd.DataFrame({"value":genes[marker_rows]}).to_csv(out/"sigGenes.txt",sep="\t",index=False)
    reference = pd.DataFrame(profiles,index=genes,columns=types)
    reference.to_csv(out/"cellTypeExpr.txt",sep="\t",index_label=False,float_format="%.12g")
    reference.iloc[sorted(marker_rows)].to_csv(out/"signature.txt",sep="\t",float_format="%.12g")
    print(f"{tissue}/{donor}: writing {len(cells):,} normalized cells",flush=True)
    write_expression(out/"singleCellExpr.txt",matrix,genes,cell_ids)

    variable = select_variable_genes(means,variances,2000)
    expression = matrix[:,variable].toarray().astype(np.float32)
    del matrix
    expression /= UNITS
    np.log1p(expression,out=expression)
    coordinates,variance = run_pca(expression)
    del expression
    adata = embed_and_cluster(coordinates,1.0)
    save_figure(adata,variance,labels,tissue,donor,figure,"Cell type")
    print(f"Saved {tissue}/{donor}: {before:,} -> {len(cells):,}, {len(types)} types, {perf_counter()-start:.1f}s",flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("staging",type=Path)
    parser.add_argument("--input", type=Path, default=INPUT_FILE)
    parser.add_argument("--workers",type=int,default=1)
    parser.add_argument("--shard",type=int,default=0)
    parser.add_argument("--min-nnz",type=int,default=0)
    parser.add_argument("--max-nnz",type=int,default=2**63)
    parser.add_argument("--plan",action="store_true")
    parser.add_argument("--limit",type=int)
    args = parser.parse_args()
    if not 0 <= args.shard < args.workers:
        parser.error("Invalid shard")
    with h5py.File(args.input,"r") as file:
        samples,ptr,dropped = sample_plan(file)
        if args.plan:
            args.staging.mkdir(parents=True,exist_ok=True)
            manifest = {
                "dropped_before_filter":dropped, "source":str(args.input), "genes":len(file["raw/var/_index"]),
                "samples":[dict(tissue=t,donor=d,before=b,cells=len(c),types=len(set(l)),nnz=z)
                           for t,d,b,c,l,z in samples],
            }
            (args.staging/"plan.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
            print("Samples",len(samples),"tissues",len({s[0] for s in samples}),"cells",sum(len(s[3]) for s in samples),
                  "removed",dropped,"large",sum(s[-1]>=50_000_000 for s in samples),flush=True)
            return 0
        samples = sorted((s for s in samples if args.min_nnz <= s[-1] < args.max_nnz),key=lambda x:x[-1])
        work = samples[args.shard::args.workers]
        genes = file["raw/var/_index"].asstr()[:]
        if len(set(genes)) != len(genes):
            raise ValueError("Nonunique gene IDs")
        all_cell_ids = file["obs/_index"].asstr()[:]
        set_num_threads(2)
        failures = []
        with threadpool_limits(limits=2):
            for sample in work[:args.limit]:
                try:
                    sample_outputs(file["raw/X"],ptr,genes,all_cell_ids,sample,args.staging)
                except Exception as error:
                    failures.append(f"{sample[0]}/{sample[1]}: {error}")
                    print(f"FAILED {failures[-1]}",flush=True)
        print("Failures:",failures,flush=True)
        return bool(failures)


if __name__ == "__main__":
    raise SystemExit(main())
