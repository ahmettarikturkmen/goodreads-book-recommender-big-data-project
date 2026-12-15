"""STEP 3 - Item-Item Collaborative Filtering (centered cosine), LSH quality, evaluation, app data.

Course topics used here
  * Item-Item CF: mean-center each item row, cosine similarity, top-k neighbours (Lec 11)
  * LSH candidate pairs from Step 2 -> exact similarity only where needed       (Lec 8)
  * Evaluation (Lec 11 "problems to tackle: 3. Evaluation")
"""
import os
import json
import time

import numpy as np
import pandas as pd
import pyarrow.dataset as ds
import pyarrow.compute as pc
import scipy.sparse as sp
from common import APP_DATA, DATA, OUT, RESULTS, Timer

K_NEIGH = 50
TEST_MOD, TEST_REM = 200, 7
APP = APP_DATA
stats = {}

# Load filtered ratings
kept = pd.read_parquet(os.path.join(OUT, "kept_books.parquet"))          # item, n
users = pd.read_parquet(os.path.join(OUT, "kept_users.parquet"))["user_id"].to_numpy()
mapping = pd.read_parquet(os.path.join(OUT, "csv_to_item.parquet"))
mapping = mapping[mapping["item"].isin(kept["item"])]

with Timer("read + filter 229M rows with pyarrow") as t:
    dset = ds.dataset(os.path.join(DATA, "interactions.parquet"))
    tbl = dset.to_table(columns=["user_id", "book_id", "rating"],
                        filter=(pc.field("rating") > 0) & pc.field("book_id").isin(mapping["book_id"].to_numpy()))
    df = tbl.to_pandas()
    del tbl
    df = df[np.isin(df["user_id"].to_numpy(), users)]
    df["item"] = df["book_id"].map(dict(zip(mapping["book_id"], mapping["item"]))).astype("int32")
    df = df.groupby(["user_id", "item"], as_index=False)["rating"].max()
stats["read_seconds"] = round(t.sec, 1)
stats["ratings_used"] = len(df)

items = np.sort(kept["item"].to_numpy())
item_idx = {b: i for i, b in enumerate(items)}
uniq_users = np.sort(df["user_id"].unique())
df["i"] = df["item"].map(item_idx).astype("int32")
df["u"] = np.searchsorted(uniq_users, df["user_id"]).astype("int32")
is_test = (df["user_id"] % TEST_MOD == TEST_REM).to_numpy()
train, test = df[~is_test], df[is_test]
nB, nU = len(items), len(uniq_users)
stats.update({"n_items": nB, "n_users": nU, "train_ratings": len(train), "test_ratings": len(test)})
print(stats, flush=True)

# Centered cosine (Lec 11)
with Timer("mean-center + normalise item vectors") as t:
    item_mean = train.groupby("i")["rating"].mean().reindex(range(nB)).fillna(0).to_numpy()
    val = train["rating"].to_numpy(np.float32) - item_mean[train["i"].to_numpy()].astype(np.float32)
    X = sp.csr_matrix((val, (train["i"].to_numpy(), train["u"].to_numpy())), shape=(nB, nU), dtype=np.float32)
    norms = np.sqrt(np.asarray(X.multiply(X).sum(1)).ravel())
    norms[norms == 0] = 1
    Xn = sp.diags(1 / norms).dot(X).tocsc()     # rows = items, unit length

with Timer("exact item-item similarity (blocked dense matmul)") as t:
    S = np.zeros((nB, nB), dtype=np.float32)
    step = 10_000
    for s in range(0, nU, step):
        D = Xn[:, s:s + step].toarray()
        S += D @ D.T
    np.fill_diagonal(S, 0)
stats["exact_sim_seconds"] = round(t.sec, 1)

# LSH candidates (from Spark)
pairs = pd.read_parquet(os.path.join(OUT, "candidate_pairs.parquet"))
pi, pj = pairs["b1"].map(item_idx).to_numpy(), pairs["b2"].map(item_idx).to_numpy()
mask = np.zeros((nB, nB), dtype=bool)
mask[pi, pj] = True
mask[pj, pi] = True
S_lsh = np.where(mask, S, 0).astype(np.float32)
stats["candidate_pairs"] = int(len(pairs))
stats["all_pairs"] = nB * (nB - 1) // 2
stats["share_of_pairs_checked"] = round(len(pairs) / stats["all_pairs"], 4)


def topk(M, k):
    idx = np.argpartition(-M, k, axis=1)[:, :k]
    val = np.take_along_axis(M, idx, 1)
    order = np.argsort(-val, axis=1)
    return np.take_along_axis(idx, order, 1), np.take_along_axis(val, order, 1)


nb_exact, sim_exact = topk(S, K_NEIGH)
nb_lsh, sim_lsh = topk(S_lsh, K_NEIGH)
# LSH quality: how many of the true top-10 neighbours did LSH find?
true10 = nb_exact[:, :10]
found = [len(set(true10[b]) & set(nb_lsh[b][sim_lsh[b] > 0])) / 10 for b in range(nB)]
stats["lsh_recall_top10"] = round(float(np.mean(found)), 3)
print({k: stats[k] for k in ["candidate_pairs", "share_of_pairs_checked", "lsh_recall_top10"]}, flush=True)


# Recommend function
def recommend(fav, nb, sim, k=10):
    scores = np.zeros(nB, dtype=np.float32)
    for f in fav:
        good = sim[f] > 0
        np.add.at(scores, nb[f][good], sim[f][good])
    scores[list(fav)] = -1
    top = np.argpartition(-scores, k)[:k]
    return top[np.argsort(-scores[top])]


# Evaluation: leave-one-out hit rate
pop_rank = np.argsort(-np.bincount(train["i"], minlength=nB))
rng = np.random.default_rng(0)
liked = test[test["rating"] >= 4].groupby("u")["i"].apply(np.array)
liked = liked[liked.apply(len) >= 5]
hits = {"Item-Item CF + LSH": 0, "Item-Item CF (exact)": 0, "Most popular": 0}
with Timer("evaluation") as t:
    for arr in liked:
        hidden = rng.choice(arr)
        fav = [x for x in arr if x != hidden][:50]
        hits["Item-Item CF + LSH"] += hidden in recommend(fav, nb_lsh, sim_lsh)
        hits["Item-Item CF (exact)"] += hidden in recommend(fav, nb_exact, sim_exact)
        popular = [b for b in pop_rank[:60] if b not in set(fav)][:10]
        hits["Most popular"] += hidden in popular
n_eval = len(liked)
stats["eval_users"] = int(n_eval)
stats["hit_rate_at_10"] = {k: round(v / n_eval, 4) for k, v in hits.items()}
print(stats["hit_rate_at_10"], flush=True)

# Data for the app
gb = pd.read_csv(os.path.join(DATA, "gb_books.csv"))
tags = pd.read_csv(os.path.join(DATA, "gb_tags.csv"))
btags = pd.read_csv(os.path.join(DATA, "gb_book_tags.csv")).merge(tags, on="tag_id")
GENRES = {
    "Fantasy": ["fantasy"], "Science Fiction": ["science-fiction", "sci-fi"], "Romance": ["romance"],
    "Mystery": ["mystery"], "Thriller": ["thriller"], "Horror": ["horror"], "Crime": ["crime"],
    "Historical Fiction": ["historical-fiction"], "Classics": ["classics", "classic"],
    "Young Adult": ["young-adult", "ya"], "Children": ["childrens", "children", "children-s-books"],
    "Non-fiction": ["non-fiction", "nonfiction"], "Biography": ["biography", "memoir"],
    "History": ["history"], "Philosophy": ["philosophy"], "Self-help": ["self-help"],
    "Poetry": ["poetry"], "Comics": ["comics", "graphic-novels"], "Dystopian": ["dystopian", "dystopia"],
    "Contemporary": ["contemporary"], "Humor": ["humor"], "Science": ["science"],
}
tag2genre = {t: g for g, ts in GENRES.items() for t in ts}
btags["genre"] = btags["tag_name"].map(tag2genre)
g = btags.dropna(subset=["genre"])
g = g[g["count"] >= 100]
gid_genres = g.groupby("goodreads_book_id")["genre"].apply(lambda s: sorted(set(s)))
gb["genres"] = gb["goodreads_book_id"].map(gid_genres).apply(lambda x: x if isinstance(x, list) else [])
books = (pd.DataFrame({"item": items}).merge(gb, left_on="item", right_on="book_id", how="left"))
books["n_ratings_in_data"] = books["item"].map(dict(zip(kept["item"], kept["n"])))
books = books[["item", "title", "authors", "original_publication_year", "average_rating",
               "n_ratings_in_data", "image_url", "genres"]]
books.to_parquet(os.path.join(APP, "books.parquet"))
np.savez_compressed(os.path.join(APP, "neighbors.npz"), nb=nb_lsh.astype(np.int32), sim=sim_lsh,
                    pop=pop_rank.astype(np.int32))

with open(os.path.join(RESULTS, "step3_stats.json"), "w") as f:
    json.dump(stats, f, indent=2)
print(json.dumps(stats, indent=2))
