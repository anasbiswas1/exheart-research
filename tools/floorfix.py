"""FloorFix: label-free threshold repair with a sensitivity floor when predictors are missing at deployment.

Setting. A frozen classifier is applied to a new data wave in which some predictors are absent. The same
fill-in rule is applied to the labelled source data and to the new wave, so the deployed score depends on the
shared predictors only. If the risk given the shared predictors is unchanged, the heart disease cases of the
new wave look like the source cases reweighted by w(x) = p_T(x) / p_S(x) (Proposition 1).

Functions
- fit_weights: cross-fitted density-ratio weights from a source-versus-target classifier.
- rank_rule_threshold: rejection sampling of source cases with probability w / cap, then the binomial rank
  rule, so that P(target sensitivity >= 1 - alpha) >= 1 - delta. With draws > 1, each draw is run at delta / 2
  and the lower median of the draws is returned; by Markov's inequality the median keeps level delta.
- allowance_alpha: the stricter target that keeps the floor when the true case weights may differ from the
  estimated ones by a factor between 1 / gamma and gamma.
- weighted_point_threshold, weighted_conformal_threshold, selection_rate_threshold: comparison policies.
- evaluate: sensitivity, specificity and share flagged of a threshold on a weighted population.
"""
import math
from functools import lru_cache

import numpy as np
from scipy.stats import binom
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from lightgbm import LGBMClassifier

WEIGHT_MODEL = dict(n_estimators=400, learning_rate=0.05, num_leaves=63, min_child_samples=100,
                    subsample=0.8, subsample_freq=1, colsample_bytree=0.9)


def ess(w):
    w = np.asarray(w, float)
    return float(w.sum() ** 2 / (w ** 2).sum())


def fit_weights(Xs, Xt, seed=42, n_folds=5, cap_quantile=0.999, model=None):
    """Density ratio p_T / p_S at the source rows, from out-of-fold source-versus-target probabilities."""
    Xs, Xt = np.asarray(Xs, float), np.asarray(Xt, float)
    Z = np.vstack([Xs, Xt])
    dom = np.r_[np.zeros(len(Xs)), np.ones(len(Xt))].astype(int)
    params = dict(WEIGHT_MODEL if model is None else model)
    oof = np.zeros(len(dom))
    for k, (tr, va) in enumerate(StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed).split(Z, dom)):
        clf = LGBMClassifier(random_state=seed + k, verbose=-1, **params)
        clf.fit(Z[tr], dom[tr])
        oof[va] = clf.predict_proba(Z[va])[:, 1]
    p = np.clip(oof[:len(Xs)], 1e-6, 1 - 1e-6)
    w_raw = p / (1 - p) * (len(Xs) / len(Xt))
    cap = float(np.quantile(w_raw, cap_quantile))
    w = np.minimum(w_raw, cap)
    info = {'domain_auc': float(roc_auc_score(dom, oof)), 'cap': cap, 'n_capped': int((w_raw > cap).sum()),
            'ess': ess(w), 'n_source': int(len(Xs)), 'n_target': int(len(Xt))}
    return w, info


@lru_cache(maxsize=None)
def rank_k(m, alpha, delta):
    """Largest k in 1..m with P(Binomial(m, alpha) <= k - 1) <= delta; 0 when no k qualifies."""
    if m <= 0:
        return 0
    ks = np.arange(1, m + 1)
    ok = binom.cdf(ks - 1, m, alpha) <= delta
    return int(ks[ok].max()) if ok.any() else 0


def allowance_alpha(alpha, gamma):
    """Target miss rate for the weighted cases so that the true floor 1 - alpha holds when the true case
    weights differ from the estimated ones by a factor in [1 / gamma, gamma] (worst case: gamma below the
    threshold, 1 / gamma above it). gamma = 1 returns alpha."""
    g2 = float(gamma) ** 2
    return float(alpha / (g2 * (1 - alpha) + alpha))


def rank_rule_threshold(scores_pos, w_pos, alpha, delta, cap, draws=20, seed=0):
    """FloorFix threshold. Each source case is kept with probability w / cap; on the m kept cases the k-th
    smallest score is the threshold, with k from the binomial rule. Flag when score >= threshold."""
    s_all = np.asarray(scores_pos, float)
    acc = np.clip(np.asarray(w_pos, float) / float(cap), 0.0, 1.0)
    rng = np.random.default_rng(seed)
    level = delta / 2 if draws > 1 else delta
    taus, kept = [], []
    for _ in range(draws):
        s = np.sort(s_all[rng.random(len(s_all)) < acc])
        k = rank_k(len(s), float(alpha), float(level))
        taus.append(-np.inf if k == 0 else float(s[k - 1]))
        kept.append(len(s))
    taus = np.sort(taus)
    tau = float(taus[math.ceil(draws / 2) - 1])          # lower median
    return tau, {'kept_mean': float(np.mean(kept)), 'draws': int(draws), 'level_per_draw': float(level)}


def floorfix_threshold(scores_pos, w_pos, alpha, delta, cap, gamma=1.0, draws=20, seed=0):
    return rank_rule_threshold(scores_pos, w_pos, allowance_alpha(alpha, gamma), delta, cap, draws, seed)


def weighted_point_threshold(scores_pos, w_pos, alpha):
    """Largest threshold whose weighted share of source cases at or above it is at least 1 - alpha (no margin)."""
    order = np.argsort(scores_pos, kind='stable')
    s = np.asarray(scores_pos, float)[order]
    w = np.asarray(w_pos, float)[order]
    tail = np.cumsum(w[::-1])[::-1] / w.sum()
    return float(s[np.where(tail >= 1 - alpha - 1e-12)[0].max()])


def weighted_conformal_threshold(scores_pos, w_pos, alpha, w_test):
    """Weighted split conformal (Tibshirani et al. 2019) on the cases, lower bound: the target-sensitivity
    guarantee holds on average over calibration sets. w_test is the weight given to the test point."""
    sp = -np.asarray(scores_pos, float)
    order = np.argsort(sp, kind='stable')
    sp, wp = sp[order], np.asarray(w_pos, float)[order]
    cum = np.cumsum(wp) / (wp.sum() + float(w_test))
    idx = int(np.searchsorted(cum, 1 - alpha - 1e-12))
    return -np.inf if idx >= len(sp) else float(-sp[idx])


def selection_rate_threshold(target_scores, rate):
    """Flag the top `rate` share of the new wave (label-free alignment of the share flagged)."""
    return float(np.quantile(np.asarray(target_scores, float), 1 - rate))


def evaluate(scores, y, mass, tau):
    """Sensitivity, specificity and share flagged of threshold tau on a population with row masses `mass`."""
    scores, y, mass = np.asarray(scores, float), np.asarray(y), np.asarray(mass, float)
    flag = scores >= tau
    pos = y == 1
    return {'sensitivity': float(mass[pos & flag].sum() / mass[pos].sum()),
            'specificity': float(mass[~pos & ~flag].sum() / mass[~pos].sum()),
            'flagged': float(mass[flag].sum() / mass.sum())}
