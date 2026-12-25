"""Charts of the cleaned data. Run: python src/main.py eda"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

import config


def run():
    df = pd.read_csv(config.CLEAN_CSV)
    out = config.REPORTS / "visualizations"
    out.mkdir(parents=True, exist_ok=True)
    charts = {
        "ingredient_count": df["ingredients"].str.count(r"\|").add(1).value_counts().sort_index(),
        "dosage_forms": df["dosage_form"].value_counts().head(10),
        "top_manufacturers": df["Manufacturer"].value_counts().head(10),
        "top_ingredients": df["ingredients"].str.split("|").explode().value_counts().head(15),
    }
    for name, counts in charts.items():
        plt.figure(figsize=(9, 5))
        sns.barplot(x=counts.values, y=counts.index.astype(str), orient="h")
        plt.title(name.replace("_", " ").title())
        plt.xlabel("Number of records")
        plt.tight_layout()
        plt.savefig(out / f"{name}.png")
        plt.close()
    print("Charts saved in", out)
