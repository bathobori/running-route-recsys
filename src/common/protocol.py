"""The evaluation protocol, shared by every research direction.

This is the part that must not vary. The directions differ in what counts as an item;
if they also differed in how a split is drawn or how a hit is counted, their scores
would not be comparable and the whole comparison would be meaningless.

Protocol
  interactions unique (user, item) pairs, earliest timestamp kept
  split        leave-one-out: each user's most recent pair is the test case
  evaluation   full ranking over every item the user has not already interacted with
  metrics      HR@K and NDCG@K

`ceiling` reports the share of test items that appear anywhere in the training data. A
test item nobody else ever touched cannot be retrieved by any algorithm, so no model can
score above it. On this dataset it is usually the most informative number.

A direction whose items come in bags (many items per workout) needs the held-out unit to
be the workout rather than the item, since otherwise the remaining items of the test
workout leak into training. That split will be added here together with the first
direction that needs it, not before.
"""

import math
import os

import numpy as np
import scipy.sparse as sp

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

K = 10
SEED = 42

# Single-threaded on purpose. implicit's BPR trains with HOGWILD parallel SGD, where the
# update order depends on thread scheduling, so `random_state` alone does not pin it: five
# runs of identical code gave HR@10 between 0.3115 and 0.3443 on the Copenhagen market.
# That spread is as large as the gap between two models, which makes any cross-direction
# comparison noise. With one thread the same seed reproduces exactly.
THREADS = 1


def build_split(frame, items_of):
    """Unique (user, item) pairs, each user's latest held out for testing.

    `items_of(frame)` returns a long table with columns user_id, item, start_ts — one row
    per interaction, so one row per workout for a whole-route item and many for a bag.
    Users with fewer than two distinct items are dropped: there is nothing to hold out.
    """
    long = items_of(frame)
    pairs = (long.groupby(["user_id", "item"], as_index=False).start_ts.min()
             .sort_values(["user_id", "start_ts"]))
    counts = pairs.groupby("user_id").size()
    eligible = set(counts[counts >= 2].index)
    pairs = pairs[pairs.user_id.isin(eligible)]

    test = pairs.groupby("user_id").tail(1)
    train = pairs.drop(test.index)

    users = {u: i for i, u in enumerate(sorted(pairs.user_id.unique()))}
    items = {r: i for i, r in enumerate(sorted(pairs.item.unique()))}
    X = sp.csr_matrix(
        (np.ones(len(train)),
         ([users[u] for u in train.user_id], [items[r] for r in train.item])),
        shape=(len(users), len(items)),
    )
    test_item = {users[u]: items[r] for u, r in zip(test.user_id, test.item)}
    return X, test_item, users, items, len(pairs)


def ceiling(X, test_item):
    """Share of test items that appear at all in training. No model can beat this."""
    in_train = np.asarray(X.sum(axis=0)).ravel() > 0
    return float(np.mean([in_train[t] for t in test_item.values()]))


def evaluate(scores, X, test_item, k=K):
    """HR@K and NDCG@K with the user's training items masked out."""
    hits, ndcg = 0, 0.0
    for u, t in test_item.items():
        s = scores[u].astype(float).copy()
        s[X[u].indices] = -np.inf          # never recommend what they already ran
        top = np.argpartition(-s, min(k, len(s) - 1))[:k]
        top = top[np.argsort(-s[top])]
        where = np.where(top == t)[0]
        if len(where):
            hits += 1
            ndcg += 1.0 / math.log2(where[0] + 2)
    n = len(test_item)
    return {f"HR@{k}": round(hits / n, 4), f"NDCG@{k}": round(ndcg / n, 4)}


def model_scores(X, rng):
    """Score matrices for every baseline model, users x items."""
    n_users, n_items = X.shape
    out = {}

    out["Random"] = rng.random((n_users, n_items))

    pop = np.asarray(X.sum(axis=0)).ravel()
    out["MostPopular"] = np.tile(pop, (n_users, 1))

    # ItemKNN, cosine similarity between item columns
    norms = np.sqrt(np.asarray(X.multiply(X).sum(axis=0)).ravel())
    norms[norms == 0] = 1.0
    Xn = X.multiply(sp.csr_matrix(1.0 / norms))
    sim = (Xn.T @ Xn).toarray()
    np.fill_diagonal(sim, 0.0)
    out["ItemKNN"] = X @ sim

    factors = max(2, min(32, n_items // 10))
    try:
        from implicit.als import AlternatingLeastSquares
        from implicit.bpr import BayesianPersonalizedRanking
        als = AlternatingLeastSquares(factors=factors, regularization=0.05,
                                      iterations=30, random_state=SEED,
                                      num_threads=THREADS)
        als.fit(X, show_progress=False)
        out["ALS"] = np.asarray(als.user_factors) @ np.asarray(als.item_factors).T

        bpr = BayesianPersonalizedRanking(factors=factors, iterations=120,
                                          random_state=SEED, num_threads=THREADS)
        bpr.fit(X, show_progress=False)
        out["BPR"] = np.asarray(bpr.user_factors) @ np.asarray(bpr.item_factors).T
    except Exception as exc:                      # library missing or failed
        print(f"    (implicit models skipped: {type(exc).__name__}: {exc})")

    # Pure SVD — the method the thesis presentation proposes
    try:
        from sklearn.decomposition import TruncatedSVD
        svd = TruncatedSVD(n_components=min(factors, min(X.shape) - 1),
                           random_state=SEED)
        out["SVD"] = svd.inverse_transform(svd.fit_transform(X))
    except Exception as exc:
        print(f"    (SVD skipped: {type(exc).__name__}: {exc})")

    return out
