"""STEP 4 - Charts for the presentation (PNG, English labels)."""
import os
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import CHARTS, OUT, RESULTS

CH = CHARTS
os.makedirs(CH, exist_ok=True)
s2 = json.load(open(os.path.join(RESULTS, "step2_stats.json")))
s3 = json.load(open(os.path.join(RESULTS, "step3_stats.json")))
BLUE, ORANGE, GREY = "#2a6fdb", "#f28c28", "#8a8f98"
plt.rcParams.update({"font.size": 12, "axes.spines.top": False, "axes.spines.right": False})


def save(name):
    plt.tight_layout()
    plt.savefig(os.path.join(CH, name), dpi=160)
    plt.close()


# 1. long tail
bc = pd.read_parquet(os.path.join(OUT, "book_counts.parquet"))["n"].sort_values(ascending=False).to_numpy()
plt.figure(figsize=(8, 4.5))
x = np.arange(1, len(bc) + 1)
plt.loglog(x, bc, color=BLUE, lw=2)
k = s3["n_items"]
plt.axvspan(1, k, color=ORANGE, alpha=0.15, label=f"top {k:,} books used for the recommender")
plt.xlabel("Books ranked by number of ratings (log)")
plt.ylabel("Number of ratings (log)")
plt.title(f"The long tail: {len(bc):,} rated books, few are very popular")
plt.legend(frameon=False)
save("01_long_tail.png")

# 2. rating distribution
h = {int(k): v for k, v in s2["rating_hist"].items()}
plt.figure(figsize=(6.5, 4.2))
plt.bar(list(h.keys()), [v / 1e6 for v in h.values()], color=BLUE)
for r, v in h.items():
    plt.text(r, v / 1e6, f"{v / 1e6:.1f}M", ha="center", va="bottom")
plt.xlabel("Star rating")
plt.ylabel("Ratings (millions)")
plt.title(f"{s2['n_rated'] / 1e6:.0f}M explicit ratings (of {s2['n_interactions'] / 1e6:.0f}M interactions)")
save("02_rating_distribution.png")

# 3. ratings per user
uc = pd.read_parquet(os.path.join(OUT, "user_counts.parquet"))["count"].to_numpy()
plt.figure(figsize=(6.5, 4.2))
plt.hist(np.log10(uc), bins=50, color=BLUE)
plt.xticks([0, 1, 2, 3, 4], ["1", "10", "100", "1k", "10k"])
plt.xlabel("Ratings per user (log scale)")
plt.ylabel("Users")
plt.title(f"{len(uc):,} users - median {int(np.median(uc))} ratings each")
save("03_ratings_per_user.png")

# 4. LSH S-curve
s = np.linspace(0, 1, 200)
plt.figure(figsize=(6.5, 4.2))
for b, r, c, lab in [(50, 2, ORANGE, "our choice: b=50, r=2"), (20, 5, GREY, "lecture example: b=20, r=5")]:
    plt.plot(s, 1 - (1 - s ** r) ** b, color=c, lw=2.5, label=lab)
    plt.axvline((1 / b) ** (1 / r), color=c, ls=":", lw=1)
plt.xlabel("Jaccard similarity of two books' reader sets")
plt.ylabel("P(become candidate pair)")
plt.title("LSH with 100 MinHashes: probability of being compared")
plt.legend(frameon=False)
save("04_lsh_s_curve.png")

# 5. Spark timings
steps = {"Count 229M rows": s2["count_seconds"], "Global stats": s2["global_stats_seconds"],
         "Rating histogram": s2["df_hist_seconds"], "Filter + split": s2["filter_seconds"],
         "MinHash (100 hashes)": s2["minhash_seconds"], "LSH banding": s2["lsh_seconds"]}
plt.figure(figsize=(7.5, 4.2))
plt.barh(list(steps.keys())[::-1], list(steps.values())[::-1], color=BLUE)
for i, v in enumerate(list(steps.values())[::-1]):
    plt.text(v, i, f" {v:.0f}s", va="center")
plt.xlabel("Seconds (Spark local mode, 16 threads, laptop)")
plt.title("Spark processing time per step")
save("05_spark_timings.png")

# 6. evaluation
hr = s3["hit_rate_at_10"]
plt.figure(figsize=(6.5, 4.2))
cols = [ORANGE, BLUE, GREY][:len(hr)]
plt.bar(list(hr.keys()), [v * 100 for v in hr.values()], color=cols)
for i, v in enumerate(hr.values()):
    plt.text(i, v * 100, f"{v * 100:.1f}%", ha="center", va="bottom")
plt.ylabel("Hit rate @10 (%)")
plt.title(f"Leave-one-out test on {s3['eval_users']:,} held-out users")
plt.xticks(fontsize=10)
save("06_hit_rate.png")
print("charts:", sorted(os.listdir(CH)))
