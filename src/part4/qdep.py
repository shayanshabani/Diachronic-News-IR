"""
Bonus - A query-dependent fusion weight alpha(q) for the linear hybrid.

Instead of one global alpha, alpha is predicted per query from features that are
available at query time (no relevance information):

  pre-retrieval  : number of query terms, mean / max idf of the terms, fraction
                   of query terms the embedding model does not know;
  BM25 list      : top-1 score per query term, relative gap (s1 - s10) / s1,
                   fraction of the 100 slots filled (documents with score > 0);
  dense list     : top-1 cosine, gap s1 - s10;
  agreement      : overlap of the BM25 and dense top-10 and top-100 lists.

Two formulations, both trained on the P1 known-item queries ("tune on the
past"), applied unchanged to KI2, and 5-fold cross-fitted on KI1 itself (a
query's alpha never comes from a model trained on that query):

  "regress alpha" (first attempt, kept as a documented negative result):
      target = mean of the alphas that maximise the query's RR@10 (queries where
      every alpha ties are skipped); standardised features + RidgeCV; the
      prediction is clipped to [0, 1] and rounded to the grid.
  "select alpha" (runs qdep-<M> with delta = 0, qdep-margin-<M> with the CV delta):
      one RidgeCV per alpha predicts the query's RR@10 at that alpha. A query
      keeps the globally best training alpha (alpha*) unless another alpha has a
      predicted RR@10 higher by more than a margin delta; then it gets the alpha
      with the highest prediction. delta guards against the "winner's curse" of
      taking the arg max of 11 noisy predictions; it is chosen from
      {0, 0.01, 0.02, 0.05, 0.1, 0.2, inf} by maximising the 5-fold cross-fitted
      MRR@10 on KI1 (delta = inf is exactly the fixed-alpha hybrid).

The query's ranking is then the stored linear-hybrid ranking for its alpha.

Only known-item queries are used: the 32 topic queries are too few to fit
anything and are almost all one-word queries with near-constant features.

Author : Mohammadshayan Shabani (22601496) - CS533 - m.shabani@bilkent.edu.tr
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from config import HYBRID_ALPHAS, RANDOM_STATE

FEATURES = ["n_terms", "mean_idf", "max_idf", "oov_frac", "bm25_top1_per_term", "bm25_rel_gap",
            "bm25_filled", "dense_top1", "dense_gap", "overlap10", "overlap100"]


def _top(d, run):
    r = d.ranking(run).sort_values(["qid", "rank"])
    return {q: g for q, g in r.groupby("qid", observed=True)}


def features(d, model: str, bm25_index, wv) -> pd.DataFrame:
    bm, de = _top(d, "bm25"), _top(d, f"dense-{model}")
    rows = []
    empty = pd.DataFrame(columns=["doc", "score"])
    for qid, toks in zip(d.queries.qids, d.queries.tokens):
        dfs = [bm25_index.df[bm25_index.vocab[t]] if t in bm25_index.vocab else 0 for t in toks]
        idf = bm25_index.idf_of(np.array(dfs)) if toks else np.zeros(1)
        b, e = bm.get(qid, empty), de.get(qid, empty)
        bs, es = b["score"].to_numpy(), e["score"].to_numpy()
        rows.append({
            "qid": qid, "n_terms": len(toks), "mean_idf": idf.mean(), "max_idf": idf.max(),
            "oov_frac": np.mean([wv.index(t) < 0 for t in toks]) if toks else 1.0,
            "bm25_top1_per_term": bs[0] / max(len(toks), 1) if len(bs) else 0.0,
            "bm25_rel_gap": (bs[0] - bs[min(9, len(bs) - 1)]) / bs[0] if len(bs) else 0.0,
            "bm25_filled": len(bs) / 100,
            "dense_top1": es[0] if len(es) else 0.0,
            "dense_gap": es[0] - es[min(9, len(es) - 1)] if len(es) else 0.0,
            "overlap10": len(set(b["doc"][:10]) & set(e["doc"][:10])) / 10,
            "overlap100": len(set(b["doc"]) & set(e["doc"])) / 100,
        })
    return pd.DataFrame(rows).set_index("qid")


def alpha_matrix(d, model: str, metric: str = "MRR@10") -> pd.DataFrame:
    """Per-query metric of the linear hybrid at every alpha (queries x alphas)."""
    return pd.DataFrame({a: d.scores(f"hyb-{model}-a{a:.1f}", metric) for a in HYBRID_ALPHAS})


def _targets(A: pd.DataFrame) -> pd.Series:
    informative = A.max(axis=1) > A.min(axis=1)
    t = A.apply(lambda row: np.mean([a for a in A.columns if row[a] == row.max()]), axis=1)
    return t[informative]


def _to_grid(pred) -> np.ndarray:
    return np.round(np.clip(pred, 0, 1) * 10) / 10


def _make_model():
    return make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 21)))


DELTAS = [0.0, 0.01, 0.02, 0.05, 0.1, 0.2, np.inf]


def _predict_rr(X_train, A_train, X_test) -> np.ndarray:
    """Per-alpha RR@10 regressions: (n_test x n_alpha) predicted RR@10."""
    return np.column_stack([_make_model().fit(X_train, A_train[a]).predict(X_test)
                            for a in A_train.columns])


def _choose(P: np.ndarray, best: int, delta: float) -> np.ndarray:
    """Index of the chosen alpha: the arg max if it beats the fixed alpha* by > delta."""
    am = P.argmax(axis=1)
    gain = P[np.arange(len(P)), am] - P[:, best]
    return np.where(gain > delta, am, best)


def fit_predict_select(d1, d2, model: str, X1: pd.DataFrame, X2: pd.DataFrame) -> dict:
    """Final method: alpha(q) by predicted RR@10, with a margin delta (see above)."""
    A1 = alpha_matrix(d1, model)
    alphas = np.asarray(A1.columns)
    X1f, X2f = X1.loc[A1.index, FEATURES], X2[FEATURES]
    best = int(np.argmax(A1.mean().to_numpy()))            # alpha* = fixed alpha on KI1
    P1 = np.zeros(A1.shape)                                 # cross-fitted predictions
    for tr, te in KFold(5, shuffle=True, random_state=RANDOM_STATE).split(X1f):
        P1[te] = _predict_rr(X1f.iloc[tr], A1.iloc[tr], X1f.iloc[te])
    cv = {dl: float(np.mean(A1.to_numpy()[np.arange(len(A1)), _choose(P1, best, dl)]))
          for dl in DELTAS}
    delta = max(DELTAS, key=lambda dl: (round(cv[dl], 6), dl))   # ties -> larger margin
    P2 = _predict_rr(X1f, A1, X2f)
    def series(P, dl, idx):
        return pd.Series(alphas[_choose(P, best, dl)], index=idx).round(1)
    return {"alpha_P1": series(P1, delta, A1.index), "alpha_P2": series(P2, delta, X2.index),
            "alpha_P1_nomargin": series(P1, 0.0, A1.index), "alpha_P2_nomargin": series(P2, 0.0, X2.index),
            "delta": delta, "cv_mrr": cv, "alpha_star": float(alphas[best])}


def feature_correlations(d, model: str, X: pd.DataFrame) -> pd.Series:
    """Spearman correlation of each feature with RR@10(BM25 side, alpha = 1) -
    RR@10(dense side, alpha = 0): positive = the feature points to BM25."""
    from scipy.stats import spearmanr
    A = alpha_matrix(d, model)
    gain = A[1.0] - A[0.0]
    return pd.Series({f: spearmanr(X.loc[A.index, f], gain)[0] for f in FEATURES})


def fit_predict(d1, d2, model: str, X1: pd.DataFrame, X2: pd.DataFrame) -> dict:
    """First attempt ("regress alpha")."""
    A1 = alpha_matrix(d1, model)
    y = _targets(A1)
    reg = _make_model().fit(X1.loc[y.index, FEATURES], y)
    a2 = pd.Series(_to_grid(reg.predict(X2[FEATURES])), index=X2.index)
    # cross-fitted predictions for every KI1 query (5 folds over the training queries;
    # the uninformative queries get a prediction from a model fitted on all of them)
    a1 = pd.Series(_to_grid(reg.predict(X1[FEATURES])), index=X1.index)
    cv = cross_val_predict(_make_model(), X1.loc[y.index, FEATURES], y,
                           cv=KFold(5, shuffle=True, random_state=RANDOM_STATE))
    a1.loc[y.index] = _to_grid(cv)
    coef = pd.Series(reg[-1].coef_, index=FEATURES)
    return {"alpha_P1": a1, "alpha_P2": a2, "coef": coef, "ridge_lambda": float(reg[-1].alpha_),
            "n_train": len(y), "n_uninformative": len(A1) - len(y)}


def assemble_run(d, model: str, alphas: pd.Series) -> pd.DataFrame:
    """The query-dependent run: for each query, the stored hybrid ranking at alpha(q)."""
    sub = d.runs[d.runs["run"].astype(str).str.startswith(f"hyb-{model}-a")]
    groups = {(str(r), q): g for (r, q), g in sub.groupby(["run", "qid"], observed=True)}
    parts = [groups[(f"hyb-{model}-a{a:.1f}", qid)][["qid", "doc", "docno", "rank", "score"]]
             for qid, a in alphas.items() if (f"hyb-{model}-a{a:.1f}", qid) in groups]
    return pd.concat(parts, ignore_index=True)
