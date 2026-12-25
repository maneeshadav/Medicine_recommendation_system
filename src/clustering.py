"""K-Means on SVD-reduced TF-IDF vectors. Run: python src/main.py train"""
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import davies_bouldin_score, silhouette_score
from sklearn.preprocessing import normalize

import config

K_VALUES = [5, 10, 20, 30, 40, 60]


def reduce(matrix, n=100):
    svd = TruncatedSVD(n_components=min(n, min(matrix.shape) - 1), random_state=42)
    return svd, normalize(svd.fit_transform(matrix))


def search_k(points, k_values=K_VALUES):
    rows = []
    for k in [k for k in k_values if k < len(points)]:
        model = KMeans(n_clusters=k, n_init=10, random_state=42).fit(points)
        if len(set(model.labels_)) < 2:
            continue
        rows.append({"k": k, "inertia": model.inertia_,
                     "silhouette": silhouette_score(points, model.labels_,
                                                    sample_size=min(3000, len(points)), random_state=42),
                     "davies_bouldin": davies_bouldin_score(points, model.labels_)})
    return pd.DataFrame(rows)


def run():
    data = joblib.load(config.MODELS / "feature_data.pkl")
    svd, points = reduce(data["matrix"])
    table = search_k(points)
    if table.empty:
        raise SystemExit("Too few records for clustering. Use the full dataset.")
    out = config.REPORTS / "visualizations"
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(config.REPORTS / "k_selection.csv", index=False)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, col in zip(axes, ["inertia", "silhouette", "davies_bouldin"]):
        ax.plot(table["k"], table[col], marker="o")
        ax.set(title=col, xlabel="k")
    fig.tight_layout()
    fig.savefig(out / "k_selection.png")
    plt.close(fig)

    best_k = int(table.loc[table["silhouette"].idxmax(), "k"])
    model = KMeans(n_clusters=best_k, n_init=10, random_state=42).fit(points)
    joblib.dump({"svd": svd, "model": model, "labels": model.labels_}, config.MODELS / "kmeans_model.pkl")

    xy = TruncatedSVD(n_components=2, random_state=42).fit_transform(points)
    plt.figure(figsize=(8, 6))
    plt.scatter(xy[:, 0], xy[:, 1], c=model.labels_, s=5, cmap="tab20")
    plt.title(f"K-Means clusters (k={best_k}), 2-D projection")
    plt.savefig(out / "clusters.png")
    plt.close()

    import database
    df = database.load_medicines()
    df["cluster"] = model.labels_
    df[["cluster", "name", "composition", "uses"]].sort_values("cluster").to_csv(
        config.REPORTS / "cluster_members.csv", index=False)
    print(table.to_string(index=False))
    print("Chosen k (highest silhouette):", best_k)
    if best_k == table["k"].max():
        print("Note: best k is the largest tested, so it is not a proven optimum.")
