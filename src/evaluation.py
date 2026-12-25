"""Evaluation on unseen ingredient sets. Run: python src/main.py evaluate"""
import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import davies_bouldin_score, silhouette_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import normalize

import config
import database
import feature_extraction as fe


def edit_distance(a, b):
    previous = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        current = [i]
        for j, y in enumerate(b, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (x != y)))
        previous = current
    return previous[-1]


def cer(truth, predicted):
    return edit_distance(truth, predicted) / max(len(truth), 1)


def wer(truth, predicted):
    return edit_distance(truth.split(), predicted.split()) / max(len(truth.split()), 1)


def precision_recall_at_k(ranked, relevant, k):
    hits = sum(1 for item in ranked[:k] if item in relevant)
    return hits / k, hits / len(relevant) if relevant else 0.0


def run(k=5, max_queries=500):
    df = database.load_medicines()
    # 80:20 split grouped by ingredient + strength: an exact composition is never on both sides.
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train_idx, test_idx = next(splitter.split(df, groups=df["ingredient_strength"]))
    train, test = df.iloc[train_idx], df.iloc[test_idx]
    ing, uses = fe.fit(train)                      # fitted on training data only

    x_train = fe.transform(train, ing, uses)
    svd = TruncatedSVD(n_components=min(100, min(x_train.shape) - 1), random_state=42).fit(x_train)
    p_train = normalize(svd.transform(x_train))
    p_test = normalize(svd.transform(fe.transform(test, ing, uses)))
    n_clusters = min(20, len(train) - 1)
    km = KMeans(n_clusters=n_clusters, n_init=10, random_state=42).fit(p_train)
    labels = km.predict(p_test)
    lines = [f"Train rows: {len(train)}", f"Test rows: {len(test)}", f"KMeans k: {n_clusters}"]
    if 1 < len(set(labels)) < len(test):
        lines.append(f"Test silhouette: {silhouette_score(p_test, labels, sample_size=min(3000, len(test)), random_state=42):.3f}")
        lines.append(f"Test Davies-Bouldin: {davies_bouldin_score(p_test, labels):.3f}")

    # Ranking uses INGREDIENTS ONLY; 'relevant' means sharing a use, which the ranker never sees.
    a_train = ing.transform(train["ingredients"])
    train_uses = [set(u.lower().split("; ")) for u in train["uses"].fillna("")]
    sample = test.sample(min(max_queries, len(test)), random_state=42)
    a_test = ing.transform(sample["ingredients"])
    precisions, recalls, answered = [], [], 0
    for row, text in enumerate(sample["uses"].fillna("")):
        wanted = set(text.lower().split("; "))
        relevant = {i for i, u in enumerate(train_uses) if u & wanted}
        if not relevant:
            continue
        scores = (a_train @ a_test[row].T).toarray().ravel()
        ranked = [i for i in np.argsort(-scores, kind="stable")[:k] if scores[i] > 0]
        answered += bool(ranked)
        p, r = precision_recall_at_k(ranked, relevant, k)
        precisions.append(p)
        recalls.append(r)
    if precisions:
        lines += [f"Queries scored: {len(precisions)}",
                  f"Queries with any result: {answered}",
                  f"Precision@{k} (proxy): {np.mean(precisions):.3f}",
                  f"Recall@{k} (proxy): {np.mean(recalls):.3f}"]
    text = "# Evaluation report\n\n" + "\n".join("- " + line for line in lines)
    text += ("\n\nRelevance is a proxy (shared listed use), not a clinical judgement. "
             "Recall@K is low by nature when many records share a use.\n")
    config.REPORTS.mkdir(exist_ok=True)
    (config.REPORTS / "evaluation_report.md").write_text(text)
    print(text)
