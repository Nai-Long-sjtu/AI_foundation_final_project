"""Block coordinate updates for reference-anchored bulk deconvolution."""

from dataclasses import dataclass

import numpy as np
from numba import njit

from final_code.deconvolution.NMF.pair_celltype import pair_rmse


@dataclass(frozen=True)
class Settings:
    reference_penalty: float = 0.005
    step_penalty: float = 1.5
    max_iterations: int = 100
    loss_tolerance: float = 2e-5
    proportion_tolerance: float = 2e-4
    unknown_step_penalty: float | None = 1e-8


@dataclass
class Estimate:
    profiles: np.ndarray
    proportions: np.ndarray
    iterations: int
    converged: bool
    relative_reconstruction_error: float


def pair_references(profiles, reference):
    if reference.shape[1] == 0:
        return []
    distances = np.sqrt(np.square(profiles[:, :, None] - reference[:, None, :]).mean(axis=0))
    return pair_rmse(distances)


@njit(cache=True)
def active_quadratics(gram, targets, initial, unconstrained, simplex):
    """Finish the boundary rows of independent nonnegative quadratics."""
    solutions = unconstrained.copy()
    k = gram.shape[0]
    for row in range(len(targets)):
        if np.min(unconstrained[row]) >= -1e-11:
            solutions[row] = np.maximum(unconstrained[row], 0)
            if simplex:
                solutions[row] /= solutions[row].sum()
            continue

        b = targets[row]
        x = np.maximum(initial[row], 0)
        if simplex:
            if x.sum() == 0:
                x[:] = 1.0 / k
            else:
                x /= x.sum()
        support = x > 1e-12
        tolerance = 1e-10 * max(1.0, np.max(np.abs(b)))
        for _ in range(max(50, 8 * k * k)):
            indices = np.flatnonzero(support)
            candidate = np.zeros(k)
            multiplier = 0.0
            if len(indices) != 0:
                block = np.empty((len(indices), len(indices)))
                for i in range(len(indices)):
                    for j in range(len(indices)):
                        block[i, j] = gram[indices[i], indices[j]]
                active = np.linalg.solve(block, b[indices])
                if simplex:
                    direction = np.linalg.solve(block, np.ones(len(indices)))
                    multiplier = (active.sum() - 1.0) / direction.sum()
                    active -= multiplier * direction
                candidate[indices] = active
                if np.min(active) < -1e-11:
                    alpha = 1.0
                    leaving = -1
                    for j in indices:
                        if candidate[j] < -1e-11:
                            fraction = x[j] / (x[j] - candidate[j])
                            if fraction < alpha:
                                alpha = fraction
                                leaving = j
                    if leaving == -1:
                        raise ValueError("Could not determine the active-set boundary.")
                    x = np.maximum(x + alpha * (candidate - x), 0)
                    x[leaving] = 0
                    support[leaving] = False
                    continue
            x = np.maximum(candidate, 0)
            gradient = gram @ x - b + multiplier
            entering = -1
            worst = -tolerance
            for j in range(k):
                if not support[j] and gradient[j] < worst:
                    entering, worst = j, gradient[j]
            if entering == -1:
                solutions[row] = x / x.sum() if simplex else x
                break
            support[entering] = True
        else:
            raise ValueError("A quadratic active-set update exceeded its iteration bound.")
    return solutions


def solve_quadratics(gram, targets, initial, *, simplex=False):
    """Minimize x'Gx/2 - b'x for each target row."""
    if len(gram) == 1:
        return np.ones_like(targets) if simplex else np.maximum(targets / gram[0, 0], 0)
    gram = np.ascontiguousarray(gram)
    targets = np.ascontiguousarray(targets)
    solution = np.linalg.solve(gram, targets.T).T
    if simplex:
        direction = np.linalg.solve(gram, np.ones(len(gram)))
        multiplier = (solution.sum(axis=1) - 1.0) / direction.sum()
        solution -= multiplier[:, None] * direction
    return active_quadratics(
        gram, targets, np.ascontiguousarray(initial), np.ascontiguousarray(solution), simplex,
    )


def make_weights(markers, variance, components, references, initial_proportions, mode, variance_power):
    """Calculate fixed gene weights using only the paired reference columns."""
    weights = np.ones(markers.shape[0])
    if mode in {"marker", "product"}:
        weights /= np.maximum(1, markers[:, references].sum(axis=1))
    if mode in {"variance", "product"} and len(references):
        shares = np.square(initial_proportions[components].mean(axis=1))
        pooled = variance[:, references] @ (shares / shares.sum())
        positive = pooled[pooled > 0]
        if positive.size:
            floor = np.median(positive)
            weights *= (1 + pooled / floor) ** (-variance_power)
    return np.clip(weights / np.median(weights), 0.1, 10)


def solve(bulk, profiles, proportions, reference, pairs, gene_weights, settings=Settings(), *, observe=None):
    """Alternate two expression blocks and a simplex-constrained proportion block.

    The reconstruction term is divided by the number of bulk columns. The
    reference and proximal penalties are sums over their respective profiles.
    Gene weights apply to all terms. Each proximal center is the preceding
    outer iterate, and is held fixed through the three block updates.
    The optional observer receives the completed iterate as read-only data.
    """
    unknown_mu = settings.step_penalty if settings.unknown_step_penalty is None else settings.unknown_step_penalty
    if not np.isfinite([settings.reference_penalty, settings.step_penalty, unknown_mu]).all() or min(
        settings.reference_penalty, settings.step_penalty, unknown_mu,
    ) < 0:
        raise ValueError("Reference and step penalties must be finite and nonnegative.")
    if settings.max_iterations < 1:
        raise ValueError("Maximum iterations must be positive.")
    if bulk.shape != (profiles.shape[0], proportions.shape[1]) or profiles.shape[1] != proportions.shape[0]:
        raise ValueError("Incompatible bulk and initial NMF dimensions.")
    if reference.shape[0] != bulk.shape[0] or any(
        not np.isfinite(matrix).all() or np.any(matrix < 0)
        for matrix in (bulk, profiles, proportions, reference)
    ):
        raise ValueError("Expected finite, nonnegative bulk data, profiles and proportions.")
    if not np.allclose(proportions.sum(axis=0), 1.0) or np.linalg.norm(bulk) == 0:
        raise ValueError("Expected sum-to-one starting proportions and nonzero bulk data.")
    if (not np.isfinite(gene_weights).all() or np.any(gene_weights <= 0)
            or gene_weights.shape != (bulk.shape[0],)):
        raise ValueError("Expected one positive finite weight per gene.")

    known = np.array([row for row, _, _ in pairs], dtype=int)
    matched_refs = np.array([col for _, col, _ in pairs], dtype=int)
    if (len(np.unique(known)) != len(known) or len(np.unique(matched_refs)) != len(matched_refs)
            or np.any((known < 0) | (known >= profiles.shape[1]))
            or np.any((matched_refs < 0) | (matched_refs >= reference.shape[1]))):
        raise ValueError("Reference pairs must be one-to-one and in bounds.")
    target = reference[:, matched_refs]
    unknown = np.setdiff1d(np.arange(profiles.shape[1]), known)
    S, P = profiles.copy(), proportions.copy()
    lam, mu = settings.reference_penalty, settings.step_penalty
    m = bulk.shape[1]
    w = gene_weights[:, None]
    weighted_bulk = w * bulk

    def base_loss(S, P):
        residual = bulk - S @ P
        return np.sum(w * residual**2) / m + lam * np.sum(w * (S[:, known] - target)**2)

    previous_loss = base_loss(S, P)
    converged = False
    for iteration in range(1, settings.max_iterations + 1):
        previous_S = S.copy()
        previous_P = P
        for block, other, anchor, penalty, step in (
            (known, unknown, target, lam, mu),
            (unknown, known, None, 0.0, unknown_mu),
        ):
            if not len(block):
                continue
            ratios = P[block]
            residual = bulk - S[:, other] @ P[other]
            gram = ratios @ ratios.T / m
            # With both penalties disabled, a component unused across the bulks
            # has a non-identifiable profile. Keep its previous value as a tie-break.
            if penalty == 0 and step == 0:
                singular = gram[0, 0] == 0 if len(block) == 1 else np.linalg.matrix_rank(gram) < len(block)
                if singular:
                    step = 1e-12 * max(1.0, np.max(np.diag(gram)))
            gram.flat[::len(block) + 1] += penalty + step
            b = residual @ ratios.T / m + step * previous_S[:, block]
            if anchor is not None:
                b += penalty * anchor
            S[:, block] = solve_quadratics(gram, b, S[:, block])

        gram = S.T @ (w * S)
        ridge = 1e-12 * max(1.0, np.max(np.diag(gram)))
        gram.flat[::len(gram) + 1] += ridge
        P = solve_quadratics(gram, (S.T @ weighted_bulk).T, P.T, simplex=True).T
        current_loss = base_loss(S, P)
        drift = np.sum(w * (S - previous_S)**2, axis=0)
        proximal = mu * drift[known].sum() + unknown_mu * drift[unknown].sum()
        if current_loss + proximal > previous_loss + 1e-7 * max(1.0, previous_loss):
            raise RuntimeError("The three block updates increased the proximal objective.")
        change = abs(previous_loss - current_loss) / max(previous_loss, 1e-12)
        if observe is not None:
            observe(iteration, S, P)
        if change <= settings.loss_tolerance and np.max(np.abs(P - previous_P)) <= settings.proportion_tolerance:
            converged = True
            break
        previous_loss = current_loss

    residual = np.linalg.norm(bulk - S @ P) / np.linalg.norm(bulk)
    return Estimate(S, P, iteration, converged, float(residual))
