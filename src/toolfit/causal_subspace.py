"""ToolFit v3.0-M1: Causal 2x2 factorial intervention, Dev-fit low-rank subspaces, and Path Patching.

Reuses pinned Qwen2.5 token IDs and model-loading utilities from toolfit.mech_interp
without modifying frozen v2 modules.
"""

from __future__ import annotations

import gc
import math
from typing import Any, Sequence

import numpy as np
import torch

from toolfit.mech_interp import (
    CALL_FIRST_TOK,
    CLARIFY_FIRST_TOK,
    UNAVAIL_FIRST_TOK,
    _get_transformer_parts,
    load_eager_model_for_interp,
)
from toolfit.position_study import ACTION_PREFIX_STR
from toolfit.prompts import build_messages
from toolfit.schema import Sample
from toolfit.stats import ClusterSpec, _generate_stratified_boot_indices

ACTION_TOKEN_IDS: tuple[int, int, int] = (
    CALL_FIRST_TOK,
    CLARIFY_FIRST_TOK,
    UNAVAIL_FIRST_TOK,
)
DEFAULT_SUBSPACE_RANKS: tuple[int, ...] = (1, 2, 4, 8, 16, 32)


def cleanup_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def verify_action_token_ids(tokenizer: Any) -> None:
    """Assert canonical action first-token IDs match the loaded tokenizer."""
    checks = (
        ("call", CALL_FIRST_TOK),
        ("clarify", CLARIFY_FIRST_TOK),
        ("unavailable", UNAVAIL_FIRST_TOK),
    )
    for word, expected_id in checks:
        ids = tokenizer(word, add_special_tokens=False)["input_ids"]
        if not ids or int(ids[0]) != expected_id:
            raise AssertionError(
                f"Tokenizer mismatch for {word!r}: first token {ids[:1]} != expected {expected_id}"
            )


def tokenize_action_prefix(
    tokenizer: Any,
    sample: Sample,
    *,
    prompt_mode: str = "normal",
) -> tuple[list[int], int]:
    """Tokenize prompt + canonical '{"action": "' prefix (works for any table_size)."""
    prompt_txt = tokenizer.apply_chat_template(
        build_messages(sample, prompt_mode=prompt_mode, include_assistant=False),
        tokenize=False,
        add_generation_prompt=True,
    )
    full_txt = prompt_txt + ACTION_PREFIX_STR
    input_ids: list[int] = list(tokenizer(full_txt, add_special_tokens=False)["input_ids"])
    return input_ids, len(input_ids) - 1


def logits_3way_to_metrics(logits_3: tuple[float, float, float]) -> dict[str, Any]:
    """Convert (z_call, z_clarify, z_unavailable) to margin and 3-way argmax action."""
    zc, zcl, zu = logits_3
    margin = zcl - zc
    if zcl > zc and zcl > zu:
        pred = "clarify"
    elif zc >= zcl and zc >= zu:
        pred = "call"
    else:
        pred = "unavailable"
    return {
        "z_call": float(zc),
        "z_clarify": float(zcl),
        "z_unavailable": float(zu),
        "margin": float(margin),
        "pred_action": pred,
    }


def _extract_3way(logits_vec: torch.Tensor) -> tuple[float, float, float]:
    fl = logits_vec.float()
    return (
        float(fl[CALL_FIRST_TOK].item()),
        float(fl[CLARIFY_FIRST_TOK].item()),
        float(fl[UNAVAIL_FIRST_TOK].item()),
    )


# ---------------------------------------------------------------------------
# Pure-CPU mathematical primitives (unit-tested independently of GPU)
# ---------------------------------------------------------------------------


def fit_subspace_bases(
    diff_matrix: np.ndarray,
    *,
    ranks: Sequence[int] = DEFAULT_SUBSPACE_RANKS,
    n_random: int = 10,
    seed: int = 20261001,
) -> dict[str, Any]:
    """Fit Dev-only mean-diff 1D, centered PCA PC1, Rank-k (uncentered/centered), and random orthogonal bases.

    Parameters
    ----------
    diff_matrix : np.ndarray of shape [N, d]
        Paired difference vectors h_l(pos_2) - h_l(pos_1) computed strictly on Dev.
    """
    D = np.asarray(diff_matrix, dtype=np.float64)
    if D.ndim != 2 or D.shape[0] < 2:
        raise ValueError(f"Expected 2D diff_matrix with N >= 2, got shape {D.shape}")
    n_samples, d = D.shape

    mean_vec = D.mean(axis=0)  # [d]
    mean_norm = float(np.linalg.norm(mean_vec))
    mean_unit = (mean_vec / mean_norm) if mean_norm > 1e-12 else np.zeros(d, dtype=np.float64)

    D_centered = D - mean_vec[None, :]
    _, s_unc, vt_unc = np.linalg.svd(D, full_matrices=False)
    _, s_cen, vt_cen = np.linalg.svd(D_centered, full_matrices=False)

    max_unc = vt_unc.shape[0]
    max_cen = vt_cen.shape[0]
    rank_k_uncentered: dict[int, np.ndarray] = {}
    rank_k_centered: dict[int, np.ndarray] = {}
    for k in ranks:
        if k <= max_unc:
            rank_k_uncentered[int(k)] = vt_unc[:k].T.copy()  # [d, k]
        if k <= max_cen:
            rank_k_centered[int(k)] = vt_cen[:k].T.copy()  # [d, k]

    # Explained variance ratios on centered D
    cen_var = s_cen**2
    cen_total = float(cen_var.sum()) if cen_var.size else 0.0
    cen_evr = (cen_var / cen_total).tolist() if cen_total > 1e-12 else [0.0] * len(s_cen)

    # Random orthogonal Rank-k baselines via QR decomposition
    rng = np.random.default_rng(seed)
    max_k = max(int(k) for k in ranks if int(k) <= d)
    random_full: list[np.ndarray] = []
    for _ in range(n_random):
        G = rng.standard_normal((d, max_k))
        Q, _ = np.linalg.qr(G, mode="reduced")  # [d, max_k], orthonormal columns
        random_full.append(Q)
    random_orth_k: dict[int, list[np.ndarray]] = {
        int(k): [Q[:, : int(k)].copy() for Q in random_full]
        for k in ranks
        if int(k) <= d
    }

    return {
        "n_dev": n_samples,
        "hidden_size": d,
        "mean_diff_vec": mean_vec,  # [d]
        "mean_diff_norm": mean_norm,
        "mean_diff_1d": mean_unit,  # [d]
        "centered_pca_pc1": vt_cen[0].copy(),  # [d]
        "mean_vs_pc1_abs_cos": float(abs(np.dot(mean_unit, vt_cen[0]))),
        "centered_explained_var_top10": [round(float(x), 6) for x in cen_evr[:10]],
        "rank_k_uncentered": rank_k_uncentered,
        "rank_k_centered": rank_k_centered,
        "random_orth_k": random_orth_k,
    }


def project_subspace_patch(
    h_recip: np.ndarray,
    h_donor: np.ndarray,
    basis_dk: np.ndarray,
) -> np.ndarray:
    """Compute h_recip + U U^T (h_donor - h_recip) for orthonormal basis U of shape [d, k]."""
    hr = np.asarray(h_recip, dtype=np.float64)
    hd = np.asarray(h_donor, dtype=np.float64)
    U = np.asarray(basis_dk, dtype=np.float64)
    if U.ndim == 1:
        U = U[:, None]
    delta = hd - hr
    proj = U @ (U.T @ delta)
    return hr + proj


def compute_dev_split_half_stability(
    diff_matrix: np.ndarray,
    *,
    n_splits: int = 10,
    seed: int = 20261050,
) -> dict[str, float]:
    """Measure Dev split-half cosine stability for mean_diff_1d and centered_pca_pc1."""
    D = np.asarray(diff_matrix, dtype=np.float64)
    n = D.shape[0]
    half = n // 2
    rng = np.random.default_rng(seed)
    mean_cos: list[float] = []
    pc1_abs_cos: list[float] = []
    for _ in range(n_splits):
        perm = rng.permutation(n)
        D1, D2 = D[perm[:half]], D[perm[half : 2 * half]]
        m1, m2 = D1.mean(axis=0), D2.mean(axis=0)
        n1, n2 = float(np.linalg.norm(m1)), float(np.linalg.norm(m2))
        mean_cos.append(float(np.dot(m1, m2) / (n1 * n2)) if n1 > 1e-12 and n2 > 1e-12 else 0.0)
        _, _, vt1 = np.linalg.svd(D1 - m1[None, :], full_matrices=False)
        _, _, vt2 = np.linalg.svd(D2 - m2[None, :], full_matrices=False)
        pc1_abs_cos.append(float(abs(np.dot(vt1[0], vt2[0]))))
    return {
        "n_splits": n_splits,
        "mean_diff_1d_cos_mean": round(float(np.mean(mean_cos)), 4),
        "mean_diff_1d_cos_sd": round(float(np.std(mean_cos, ddof=1)) if len(mean_cos) > 1 else 0.0, 4),
        "centered_pca_pc1_abs_cos_mean": round(float(np.mean(pc1_abs_cos)), 4),
        "centered_pca_pc1_abs_cos_sd": round(float(np.std(pc1_abs_cos, ddof=1)) if len(pc1_abs_cos) > 1 else 0.0, 4),
    }


def compute_2x2_factorial_effects(
    m_a: Sequence[float],
    m_b: Sequence[float],
    m_c: Sequence[float],
    m_d: Sequence[float],
) -> dict[str, list[float]]:
    """Compute per-item 2x2 factorial effects for fixed recipient missing_arg(pos_1).

    Donors:
      A = callable(pos_1), B = callable(pos_2),
      C = missing_arg(pos_1), D = missing_arg(pos_2).
    """
    a = np.asarray(m_a, dtype=np.float64)
    b = np.asarray(m_b, dtype=np.float64)
    c = np.asarray(m_c, dtype=np.float64)
    d = np.asarray(m_d, dtype=np.float64)
    if not (a.shape == b.shape == c.shape == d.shape):
        raise ValueError("All four 2x2 donor arrays must have identical length")
    pos_in_call = b - a
    pos_in_ma = d - c
    act_at_p1 = c - a
    act_at_p2 = d - b
    pos_main = 0.5 * (pos_in_call + pos_in_ma)
    act_main = 0.5 * (act_at_p1 + act_at_p2)
    interaction = pos_in_ma - pos_in_call
    return {
        "pos_main": pos_main.tolist(),
        "act_main": act_main.tolist(),
        "interaction": interaction.tolist(),
        "simple_pos_in_missing_arg": pos_in_ma.tolist(),
        "simple_pos_in_callable": pos_in_call.tolist(),
        "simple_act_at_pos1": act_at_p1.tolist(),
        "simple_act_at_pos2": act_at_p2.tolist(),
    }


def build_cross_sample_derangement(samples: Sequence[Sample]) -> list[int]:
    """Deterministically pair each item i with a cross-domain, cross-swap-block donor j != i."""
    n = len(samples)
    by_dom: dict[str, list[int]] = {}
    for idx, s in enumerate(samples):
        by_dom.setdefault(s.domain, []).append(idx)
    doms = sorted(by_dom.keys())
    if len(doms) < 2:
        raise ValueError("Cross-sample derangement requires at least 2 domains")

    # Map each domain to the next domain cyclically; rotate offset within domain
    partner = [-1] * n
    for d_idx, dom in enumerate(doms):
        next_dom = doms[(d_idx + 1) % len(doms)]
        src_idxs = by_dom[dom]
        dst_idxs = by_dom[next_dom]
        for k, si in enumerate(src_idxs):
            dj = dst_idxs[(k + 1) % len(dst_idxs)]
            assert dj != si
            assert samples[dj].domain != samples[si].domain
            assert samples[dj].swap_block_id != samples[si].swap_block_id
            partner[si] = dj
    assert all(p >= 0 for p in partner)
    return partner


def stratified_paired_cluster_bootstrap_continuous(
    cluster_spec: ClusterSpec,
    unit_scores_a: dict[str, float],
    unit_scores_b: dict[str, float],
    *,
    n_boot: int = 10000,
    seed: int = 20261101,
) -> dict[str, Any]:
    """Domain-stratified paired cluster bootstrap on continuous per-unit values: mean(B) - mean(A)."""
    boot_indices = _generate_stratified_boot_indices(cluster_spec, n_boot=n_boot, seed=seed)
    num_clusters = len(cluster_spec.clusters)
    cluster_sizes = np.empty(num_clusters, dtype=np.float64)
    cluster_sum_a = np.empty(num_clusters, dtype=np.float64)
    cluster_sum_b = np.empty(num_clusters, dtype=np.float64)
    for idx, (_, _, unit_ids) in enumerate(cluster_spec.clusters):
        cluster_sizes[idx] = float(len(unit_ids))
        cluster_sum_a[idx] = sum(float(unit_scores_a[uid]) for uid in unit_ids)
        cluster_sum_b[idx] = sum(float(unit_scores_b[uid]) for uid in unit_ids)
    total_units = float(cluster_sizes.sum())
    point_a = float(cluster_sum_a.sum() / total_units)
    point_b = float(cluster_sum_b.sum() / total_units)
    point_diff = point_b - point_a
    sampled_sizes = cluster_sizes[boot_indices].sum(axis=1)
    sampled_a = cluster_sum_a[boot_indices].sum(axis=1) / sampled_sizes
    sampled_b = cluster_sum_b[boot_indices].sum(axis=1) / sampled_sizes
    diffs = sampled_b - sampled_a
    ci_low, ci_high = np.percentile(diffs, [2.5, 97.5])
    return {
        "num_clusters": num_clusters,
        "num_units": int(total_units),
        "n_boot": n_boot,
        "seed": seed,
        "mean_a": round(point_a, 4),
        "mean_b": round(point_b, 4),
        "diff_b_minus_a": round(point_diff, 4),
        "ci95_low": round(float(ci_low), 4),
        "ci95_high": round(float(ci_high), 4),
    }


def assign_cohorts(
    pos1_correct: Sequence[bool],
    pos2_correct: Sequence[bool],
) -> dict[str, list[int]]:
    """Partition item indices into exhaustive cohorts: pos_flip, stably_correct, always_fail, other_flip."""
    n = len(pos1_correct)
    assert len(pos2_correct) == n
    cohorts: dict[str, list[int]] = {
        "all": list(range(n)),
        "pos_flip": [],
        "stably_correct": [],
        "always_fail": [],
        "other_flip": [],
    }
    for i, (p1, p2) in enumerate(zip(pos1_correct, pos2_correct)):
        if (not p1) and p2:
            cohorts["pos_flip"].append(i)
        elif p1 and p2:
            cohorts["stably_correct"].append(i)
        elif (not p1) and (not p2):
            cohorts["always_fail"].append(i)
        else:
            cohorts["other_flip"].append(i)
    return cohorts


def summarize_cohort_intervention(
    indices: Sequence[int],
    baseline_correct: Sequence[bool],
    patched_correct: Sequence[bool],
    baseline_margins: Sequence[float],
    patched_margins: Sequence[float],
    *,
    target_margins: Sequence[float] | None = None,
) -> dict[str, Any]:
    """Compute recovery_rate, degradation_rate, net_gain, and margin restoration on a cohort."""
    n = len(indices)
    if n == 0:
        return {
            "n": 0,
            "baseline_acc": None,
            "patched_acc": None,
            "recovery_rate": None,
            "degradation_rate": None,
            "net_gain": None,
            "mean_margin_before": None,
            "mean_margin_after": None,
            "delta_margin": None,
            "normalized_restoration": None,
        }
    b_ok = [bool(baseline_correct[i]) for i in indices]
    p_ok = [bool(patched_correct[i]) for i in indices]
    b_m = [float(baseline_margins[i]) for i in indices]
    p_m = [float(patched_margins[i]) for i in indices]

    n_fail = sum(1 for x in b_ok if not x)
    n_pass = sum(1 for x in b_ok if x)
    recovered = sum(1 for b, p in zip(b_ok, p_ok) if (not b) and p)
    degraded = sum(1 for b, p in zip(b_ok, p_ok) if b and (not p))

    mean_before = float(np.mean(b_m))
    mean_after = float(np.mean(p_m))
    norm_rest: float | None = None
    if target_margins is not None:
        t_m = [float(target_margins[i]) for i in indices]
        denom = float(np.mean(t_m)) - mean_before
        if abs(denom) > 1e-6:
            norm_rest = round((mean_after - mean_before) / denom, 4)

    return {
        "n": n,
        "baseline_acc": round(sum(b_ok) / n, 4),
        "patched_acc": round(sum(p_ok) / n, 4),
        "recovered_count": recovered,
        "degraded_count": degraded,
        "recovery_rate": round(recovered / n_fail, 4) if n_fail > 0 else None,
        "degradation_rate": round(degraded / n_pass, 4) if n_pass > 0 else None,
        "net_gain": round((recovered - degraded) / n, 4),
        "mean_margin_before": round(mean_before, 4),
        "mean_margin_after": round(mean_after, 4),
        "delta_margin": round(mean_after - mean_before, 4),
        "normalized_restoration": norm_rest,
    }


def spearman_rank_corr(x: Sequence[float], y: Sequence[float]) -> float:
    """Compute Spearman rank correlation without scipy."""
    ax = np.asarray(x, dtype=np.float64)
    ay = np.asarray(y, dtype=np.float64)
    if ax.size < 2 or ax.size != ay.size:
        return 0.0

    def _ranks(arr: np.ndarray) -> np.ndarray:
        order = np.argsort(arr, kind="mergesort")
        ranks = np.empty_like(arr, dtype=np.float64)
        i = 0
        while i < len(arr):
            j = i
            while j + 1 < len(arr) and arr[order[j + 1]] == arr[order[i]]:
                j += 1
            avg_r = 0.5 * (i + j) + 1.0
            ranks[order[i : j + 1]] = avg_r
            i = j + 1
        return ranks

    rx = _ranks(ax)
    ry = _ranks(ay)
    rx -= rx.mean()
    ry -= ry.mean()
    denom = float(np.linalg.norm(rx) * np.linalg.norm(ry))
    return float(np.dot(rx, ry) / denom) if denom > 1e-12 else 0.0


# ---------------------------------------------------------------------------
# GPU Activation Extraction & Exact 1-Token KV-Cache Suffix Forward
# ---------------------------------------------------------------------------


def _get_inner_model(model: Any) -> Any:
    return model.base_model.model if hasattr(model, "base_model") and hasattr(model.base_model, "model") else model


def extract_dec_pos_cache(
    model: Any,
    tokenizer: Any,
    samples: Sequence[Sample],
    *,
    capture_components: bool = False,
) -> dict[str, Any]:
    """Extract dec_pos residual vectors, 29/37-layer Logit Lens, and optional head/MLP outputs."""
    layers, final_norm, lm_head = _get_transformer_parts(model)
    num_layers = len(layers)
    inner = _get_inner_model(model)
    num_heads = int(inner.config.num_attention_heads)
    hidden_size = int(inner.config.hidden_size)
    head_dim = hidden_size // num_heads

    n = len(samples)
    res_out = torch.empty((n, num_layers, hidden_size), dtype=torch.bfloat16)
    h_embed = torch.empty((n, hidden_size), dtype=torch.bfloat16)
    h_final = torch.empty((n, hidden_size), dtype=torch.bfloat16)
    logits_3way = np.empty((n, 3), dtype=np.float64)
    logit_lens_margins = np.empty((n, num_layers + 1), dtype=np.float64)

    attn_out = torch.empty((n, num_layers, hidden_size), dtype=torch.bfloat16) if capture_components else None
    mlp_out = torch.empty((n, num_layers, hidden_size), dtype=torch.bfloat16) if capture_components else None
    head_contrib = (
        torch.empty((n, num_layers, num_heads, hidden_size), dtype=torch.bfloat16)
        if capture_components
        else None
    )
    h_in = torch.empty((n, num_layers, hidden_size), dtype=torch.bfloat16) if capture_components else None

    for idx, s in enumerate(samples):
        input_ids, dec_pos = tokenize_action_prefix(tokenizer, s)
        inp = torch.tensor([input_ids], dtype=torch.long, device="cuda")

        cur_attn: list[torch.Tensor | None] = [None] * num_layers
        cur_mlp: list[torch.Tensor | None] = [None] * num_layers
        cur_oproj_in: list[torch.Tensor | None] = [None] * num_layers
        handles: list[Any] = []

        if capture_components:
            for ell in range(num_layers):
                def _make_attn_hook(layer_i: int):
                    def _hk(_mod: Any, _inp: Any, out: Any) -> None:
                        t = out[0] if isinstance(out, tuple) else out
                        cur_attn[layer_i] = t[0, dec_pos, :].detach()
                    return _hk

                def _make_mlp_hook(layer_i: int):
                    def _hk(_mod: Any, _inp: Any, out: Any) -> None:
                        t = out[0] if isinstance(out, tuple) else out
                        cur_mlp[layer_i] = t[0, dec_pos, :].detach()
                    return _hk

                def _make_oproj_pre(layer_i: int):
                    def _hk(_mod: Any, inp_args: Any) -> None:
                        cur_oproj_in[layer_i] = inp_args[0][0, dec_pos, :].detach()
                    return _hk

                handles.append(layers[ell].self_attn.register_forward_hook(_make_attn_hook(ell)))
                handles.append(layers[ell].mlp.register_forward_hook(_make_mlp_hook(ell)))
                handles.append(layers[ell].self_attn.o_proj.register_forward_pre_hook(_make_oproj_pre(ell)))

        try:
            with torch.no_grad():
                out = model(input_ids=inp, use_cache=False, output_hidden_states=True)
            # Remove hooks BEFORE calling live o_proj(eye_masked) below!
            for h in handles:
                h.remove()
            handles.clear()

            with torch.no_grad():
                hs = out.hidden_states
                h_embed[idx] = hs[0][0, dec_pos, :].detach().cpu()
                # Note: Qwen2Model returns post-final-norm at hs[-1], so pre-norm h_final = res_out[L-1]
                # Wait: hs[L] in Qwen2Model IS final_norm(layer_{L-1}_out). Let's capture exact pre-norm via layers[-1] or note hs[1..L-1] are pre-norm!
                # Actually let's compute exact pre-norm h_final cleanly by storing layers[ell] output if needed!
                for ell in range(num_layers):
                    if ell < num_layers - 1:
                        h_vec = hs[ell + 1][0, dec_pos, :].detach()
                        res_out[idx, ell] = h_vec.cpu()
                        normed = final_norm(h_vec)
                    else:
                        # Last layer output before final_norm: if capture_components, h_in[L-1] + attn + mlp;
                        # else we capture layers[-1] output directly via hook!
                        normed = hs[num_layers][0, dec_pos, :].detach()
                    proj = lm_head(normed).float()
                    logit_lens_margins[idx, ell + 1] = float((proj[CLARIFY_FIRST_TOK] - proj[CALL_FIRST_TOK]).item())

                # Embed layer (index 0) logit lens
                proj0 = lm_head(final_norm(hs[0][0, dec_pos, :].detach())).float()
                logit_lens_margins[idx, 0] = float((proj0[CLARIFY_FIRST_TOK] - proj0[CALL_FIRST_TOK]).item())

                logits_3way[idx] = _extract_3way(out.logits[0, dec_pos, :])

                if capture_components:
                    assert attn_out is not None and mlp_out is not None and head_contrib is not None and h_in is not None
                    for ell in range(num_layers):
                        h_in[idx, ell] = hs[ell][0, dec_pos, :].detach().cpu()
                        a_vec = cur_attn[ell]
                        m_vec = cur_mlp[ell]
                        z_vec = cur_oproj_in[ell]
                        assert a_vec is not None and m_vec is not None and z_vec is not None
                        attn_out[idx, ell] = a_vec.cpu()
                        mlp_out[idx, ell] = m_vec.cpu()
                        # Exact LoRA-aware per-head residual contributions via live o_proj
                        z_heads = z_vec.view(num_heads, head_dim)
                        # Batch all H masked head vectors in one [H, hidden_size] call to o_proj!
                        eye_masked = torch.zeros((num_heads, hidden_size), dtype=z_vec.dtype, device=z_vec.device)
                        for h_i in range(num_heads):
                            eye_masked[h_i, h_i * head_dim : (h_i + 1) * head_dim] = z_heads[h_i]
                        hc = layers[ell].self_attn.o_proj(eye_masked).detach()  # [H, hidden_size]
                        head_contrib[idx, ell] = hc.cpu()
                    # Exact pre-norm last-layer residual = h_in[L-1] + attn[L-1] + mlp[L-1]
                    last_pre = h_in[idx, num_layers - 1] + attn_out[idx, num_layers - 1] + mlp_out[idx, num_layers - 1]
                    res_out[idx, num_layers - 1] = last_pre
                    h_final[idx] = last_pre
                else:
                    # Capture exact pre-norm last layer output via a lightweight hook on layers[-1]
                    pass
        finally:
            for h in handles:
                h.remove()
            del inp

    # If capture_components is False, also grab exact pre-norm last-layer residual cleanly (1 fast hook)
    if not capture_components:
        for idx, s in enumerate(samples):
            input_ids, dec_pos = tokenize_action_prefix(tokenizer, s)
            inp = torch.tensor([input_ids], dtype=torch.long, device="cuda")
            captured: list[torch.Tensor | None] = [None]

            def _cap_last(_mod: Any, _inp: Any, out: Any) -> None:
                t = out[0] if isinstance(out, tuple) else out
                captured[0] = t[0, dec_pos, :].detach()

            hd = layers[-1].register_forward_hook(_cap_last)
            try:
                with torch.no_grad():
                    _ = model(input_ids=inp, use_cache=False)
                assert captured[0] is not None
                res_out[idx, num_layers - 1] = captured[0].cpu()
                h_final[idx] = captured[0].cpu()
            finally:
                hd.remove()
                del inp

    result: dict[str, Any] = {
        "num_layers": num_layers,
        "num_heads": num_heads,
        "hidden_size": hidden_size,
        "res_out": res_out,
        "h_embed": h_embed,
        "h_final": h_final,
        "logits_3way": logits_3way,
        "margins": logits_3way[:, 1] - logits_3way[:, 0],
        "logit_lens_margins": logit_lens_margins,
    }
    if capture_components:
        result["attn_out"] = attn_out
        result["mlp_out"] = mlp_out
        result["head_contrib"] = head_contrib
        result["h_in"] = h_in
    return result


def build_prefix_kv_cache(
    model: Any,
    input_ids: Sequence[int],
) -> tuple[Any, int, tuple[torch.Tensor, torch.Tensor], torch.Tensor]:
    """Compute prefix DynamicCache for tokens 0..dec_pos-1 once per recipient (batch_size=1)."""
    inner = _get_inner_model(model)
    dec_pos = len(input_ids) - 1
    prefix_inp = torch.tensor([list(input_ids[:-1])], dtype=torch.long, device="cuda")
    with torch.no_grad():
        out = inner.model(input_ids=prefix_inp, use_cache=True)
        prefix_cache = out.past_key_values
        cache_pos = torch.tensor([dec_pos], dtype=torch.long, device="cuda")
        pos_ids = torch.tensor([[dec_pos]], dtype=torch.long, device="cuda")
        dummy = torch.zeros((1, 1, inner.config.hidden_size), dtype=out.last_hidden_state.dtype, device="cuda")
        pos_emb = inner.model.rotary_emb(dummy, pos_ids)
    del prefix_inp, out, dummy
    return prefix_cache, dec_pos, pos_emb, cache_pos


def forward_from_layer(
    layers: Any,
    final_norm: Any,
    lm_head: Any,
    h_after_ell: torch.Tensor,
    ell: int,
    prefix_cache: Any,
    dec_pos: int,
    pos_emb: tuple[torch.Tensor, torch.Tensor],
    cache_pos: torch.Tensor,
) -> tuple[float, float, float]:
    """Run exact 1-token suffix forward from layer ell+1..L-1 using cached prefix KV, then crop cache."""
    num_layers = len(layers)
    h = h_after_ell.view(1, 1, -1).to(device="cuda", dtype=next(final_norm.parameters()).dtype)
    try:
        with torch.no_grad():
            for j in range(ell + 1, num_layers):
                out_j = layers[j](
                    h,
                    position_embeddings=pos_emb,
                    attention_mask=None,
                    past_key_values=prefix_cache,
                    use_cache=True,
                    cache_position=cache_pos,
                )
                h = out_j[0] if isinstance(out_j, tuple) else out_j
            logits = lm_head(final_norm(h))[0, 0, :]
            return _extract_3way(logits)
    finally:
        prefix_cache.crop(dec_pos)


def direct_to_logits_patch(
    final_norm: Any,
    lm_head: Any,
    h_final_clean: torch.Tensor,
    delta_sender: torch.Tensor,
) -> tuple[float, float, float]:
    """True Path Patching (Direct-to-Logits): hold all other components at pos_1, add delta_sender to h_final."""
    dtype = next(final_norm.parameters()).dtype
    h_new = (h_final_clean.to(device="cuda", dtype=dtype) + delta_sender.to(device="cuda", dtype=dtype)).view(1, 1, -1)
    with torch.no_grad():
        logits = lm_head(final_norm(h_new))[0, 0, :]
        return _extract_3way(logits)


def sender_to_receiver_1hop_patch(
    layers: Any,
    final_norm: Any,
    lm_head: Any,
    h_in_clean_r: torch.Tensor,
    attn_clean_r: torch.Tensor,
    mlp_clean_r: torch.Tensor,
    h_final_clean: torch.Tensor,
    delta_sender: torch.Tensor,
    r: int,
    recv_kind: str,
    prefix_cache: Any,
    dec_pos: int,
    pos_emb: tuple[torch.Tensor, torch.Tensor],
    cache_pos: torch.Tensor,
) -> tuple[float, float, float]:
    """True Path Patching (1-hop sender_l -> receiver_r -> Unembed, excluding direct sender -> Unembed edge)."""
    dtype = next(final_norm.parameters()).dtype
    h_in_r = h_in_clean_r.to(device="cuda", dtype=dtype).view(1, 1, -1)
    ds = delta_sender.to(device="cuda", dtype=dtype).view(1, 1, -1)
    hf_clean = h_final_clean.to(device="cuda", dtype=dtype).view(1, 1, -1)

    try:
        with torch.no_grad():
            if recv_kind == "attn":
                normed = layers[r].input_layernorm(h_in_r + ds)
                attn_new, _ = layers[r].self_attn(
                    hidden_states=normed,
                    position_embeddings=pos_emb,
                    attention_mask=None,
                    past_key_values=prefix_cache,
                    cache_position=cache_pos,
                )
                delta_recv = attn_new - attn_clean_r.to(device="cuda", dtype=dtype).view(1, 1, -1)
            elif recv_kind == "mlp":
                # MLP input at layer r is h_in_r + attn_clean_r (plus ds routed through residual)
                h_post_attn = h_in_r + attn_clean_r.to(device="cuda", dtype=dtype).view(1, 1, -1) + ds
                mlp_new = layers[r].mlp(layers[r].post_attention_layernorm(h_post_attn))
                delta_recv = mlp_new - mlp_clean_r.to(device="cuda", dtype=dtype).view(1, 1, -1)
            else:
                raise ValueError(f"Unknown recv_kind={recv_kind!r}")
            logits = lm_head(final_norm(hf_clean + delta_recv))[0, 0, :]
            return _extract_3way(logits)
    finally:
        prefix_cache.crop(dec_pos)


def verify_kv_cache_patching_equivalence(
    model: Any,
    tokenizer: Any,
    sample_pos1: Sample,
    sample_pos2: Sample,
    *,
    test_layer: int = 14,
    bf16_tol: float = 0.15,
) -> dict[str, Any]:
    """Assert 1-token KV-cache suffix forward matches full uncached forward for unpatched & patched runs."""
    layers, final_norm, lm_head = _get_transformer_parts(model)
    ids1, dec1 = tokenize_action_prefix(tokenizer, sample_pos1)
    ids2, dec2 = tokenize_action_prefix(tokenizer, sample_pos2)

    inp1 = torch.tensor([ids1], dtype=torch.long, device="cuda")
    inp2 = torch.tensor([ids2], dtype=torch.long, device="cuda")

    # Capture layer test_layer outputs for pos1 and pos2 via full uncached forwards
    cap1: list[torch.Tensor | None] = [None]
    cap2: list[torch.Tensor | None] = [None]

    def _cap(store: list[torch.Tensor | None], pos: int):
        def _hk(_mod: Any, _inp: Any, out: Any) -> None:
            t = out[0] if isinstance(out, tuple) else out
            store[0] = t[0, pos, :].detach().clone()
        return _hk

    with torch.no_grad():
        h1 = layers[test_layer].register_forward_hook(_cap(cap1, dec1))
        out1_full = model(input_ids=inp1, use_cache=False)
        h1.remove()
        unpatched_full = _extract_3way(out1_full.logits[0, dec1, :])

        h2 = layers[test_layer].register_forward_hook(_cap(cap2, dec2))
        _ = model(input_ids=inp2, use_cache=False)
        h2.remove()

        assert cap1[0] is not None and cap2[0] is not None

        # Full uncached patched forward
        def _patch_hook(_mod: Any, _inp: Any, out: Any) -> Any:
            if isinstance(out, tuple):
                h = out[0].clone()
                h[:, dec1, :] = cap2[0]
                return (h, *out[1:])
            h = out.clone()
            h[:, dec1, :] = cap2[0]
            return h

        hp = layers[test_layer].register_forward_hook(_patch_hook)
        out_patch_full = model(input_ids=inp1, use_cache=False)
        hp.remove()
        patched_full = _extract_3way(out_patch_full.logits[0, dec1, :])

    # 1-token KV-cache suffix forwards
    prefix_cache, dec_pos, pos_emb, cache_pos = build_prefix_kv_cache(model, ids1)
    unpatched_kv = forward_from_layer(layers, final_norm, lm_head, cap1[0], test_layer, prefix_cache, dec_pos, pos_emb, cache_pos)
    patched_kv = forward_from_layer(layers, final_norm, lm_head, cap2[0], test_layer, prefix_cache, dec_pos, pos_emb, cache_pos)
    del prefix_cache, inp1, inp2

    diff_unpatched = max(abs(a - b) for a, b in zip(unpatched_full, unpatched_kv))
    diff_patched = max(abs(a - b) for a, b in zip(patched_full, patched_kv))
    max_diff = max(diff_unpatched, diff_patched)
    if max_diff > bf16_tol:
        raise AssertionError(
            f"KV-cache suffix forward diverged from full uncached forward: max_diff={max_diff:.4f} > {bf16_tol}"
        )
    return {
        "test_layer": test_layer,
        "unpatched_max_abs_diff": round(diff_unpatched, 5),
        "patched_max_abs_diff": round(diff_patched, 5),
        "max_abs_diff": round(max_diff, 5),
        "tolerance": bf16_tol,
    }
