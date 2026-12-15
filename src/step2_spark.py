"""STEP 2 - Spark: statistics on all 229M interactions, filtering, MinHash + LSH.

Course topics used here
  * Spark DataFrame/RDD transformations, lazy evaluation, persist   (Lec 5.1-5.3)
  * MapReduce-style counting (map -> reduceByKey), word-count pattern (Lec 2-3)
  * Long tail of item popularity                                     (Lec 11)
  * MinHash signatures + Locality-Sensitive Hashing (bands x rows)   (Lec 8)
"""
import os
import json
import time
from operator import add

import numpy as np
import pandas as pd
from pyspark.sql import functions as F
from common import DATA, OUT, RESULTS, Timer, spark_session

N_BOOKS = 25_000        # upper bound; in practice = books that have metadata (goodbooks-10k)
MIN_USER_RATINGS = 10   # a user must have rated at least 10 of those books
TEST_MOD, TEST_REM = 200, 7   # 0.5% of users are held out for evaluation (user_id % 200 == 7)
NUM_HASHES, BANDS, ROWS = 100, 50, 2   # 100 minhashes = 50 bands x 2 rows
P = 2_147_483_647       # prime 2^31-1 for the hash functions h(x) = (a*x + b) mod P

stats = {}
spark = spark_session()
t_all = time.time()

# Load + lazy evaluation demo
df = spark.read.parquet(os.path.join(DATA, "interactions.parquet"))

t0 = time.time()
rated = df.filter(F.col("rating") > 0).select("user_id", "book_id", "rating")   # transformation only
stats["lazy_define_seconds"] = round(time.time() - t0, 3)                      # ~0 s: nothing ran yet

with Timer("count all interactions (action)") as t:
    stats["n_interactions"] = df.count()
stats["count_seconds"] = round(t.sec, 1)

with Timer("global statistics") as t:
    row = df.agg(
        F.countDistinct("user_id").alias("users"),
        F.countDistinct("book_id").alias("books"),
        F.sum("is_read").alias("read"),
        F.sum(F.when(F.col("rating") > 0, 1).otherwise(0)).alias("rated"),
        F.sum("is_reviewed").alias("reviewed"),
    ).first()
stats.update({"n_users": row.users, "n_books": row.books, "n_read": int(row.read),
              "n_rated": int(row.rated), "n_reviewed": int(row.reviewed),
              "global_stats_seconds": round(t.sec, 1)})
print(stats, flush=True)

# MapReduce pattern with RDDs
# Same as word count: map each record to (key, 1), then reduceByKey(+).
with Timer("RDD map/reduceByKey rating histogram (2% sample)") as t:
    hist = (rated.sample(fraction=0.02, seed=42).rdd
            .map(lambda r: (r.rating, 1))
            .reduceByKey(add)
            .collect())
stats["rdd_rating_hist_2pct"] = {int(k): int(v) for k, v in sorted(hist)}
stats["rdd_seconds"] = round(t.sec, 1)

with Timer("DataFrame rating histogram (all ratings)") as t:
    stats["rating_hist"] = {int(r.rating): int(r["count"])
                            for r in rated.groupBy("rating").count().orderBy("rating").collect()}
stats["df_hist_seconds"] = round(t.sec, 1)

# Popularity: the long tail
rated.persist()
with Timer("ratings per book / per user") as t:
    book_cnt = rated.groupBy("book_id").agg(F.count("*").alias("n"), F.avg("rating").alias("avg"))
    book_cnt_pd = book_cnt.toPandas()
    user_cnt_pd = rated.groupBy("user_id").count().toPandas()
book_cnt_pd.to_parquet(os.path.join(OUT, "book_counts.parquet"))
user_cnt_pd.to_parquet(os.path.join(OUT, "user_counts.parquet"))
stats["n_books_with_rating"] = len(book_cnt_pd)
stats["n_users_with_rating"] = len(user_cnt_pd)

# Filtering
# Keep the books for which we have metadata (goodbooks-10k = the 10k most popular Goodreads books).
# interactions.book_id is the "csv id"; book_id_map.csv maps it to the real Goodreads book id.
idmap = pd.read_csv(os.path.join(DATA, "book_id_map.csv"))            # book_id_csv, book_id
gb = pd.read_csv(os.path.join(DATA, "gb_books.csv"))
# one goodbooks entry ("item") may match 2 Goodreads ids (edition id + best edition id) -> merge them
m1 = gb[["book_id", "goodreads_book_id"]].rename(columns={"book_id": "item", "goodreads_book_id": "gid"})
m2 = gb[["book_id", "best_book_id"]].rename(columns={"book_id": "item", "best_book_id": "gid"})
gid2item = pd.concat([m1, m2]).drop_duplicates("gid")
mapping = (idmap.rename(columns={"book_id_csv": "book_id", "book_id": "gid"})
           .merge(gid2item, on="gid")[["book_id", "item"]].astype("int32"))
mapping.to_parquet(os.path.join(OUT, "csv_to_item.parquet"))
top = (book_cnt_pd.merge(mapping, on="book_id").groupby("item")
       .agg(n=("n", "sum")).reset_index().sort_values("n", ascending=False).head(N_BOOKS))
stats["books_with_metadata"] = len(top)
stats["min_ratings_of_kept_book"] = int(top["n"].min())
stats["share_of_ratings_on_kept_books"] = round(top["n"].sum() / stats["n_rated"], 4)
map_df = spark.createDataFrame(mapping[mapping["item"].isin(top["item"])])

with Timer("filter users / split test users") as t:
    # csv book id -> item id; a user may have rated 2 editions of the same book -> keep max rating
    r_kept = (rated.join(F.broadcast(map_df), "book_id")
              .groupBy("user_id", "item").agg(F.max("rating").alias("rating"))
              .withColumnRenamed("item", "book_id"))
    ucount = r_kept.groupBy("user_id").count().filter(F.col("count") >= MIN_USER_RATINGS)
    r_f = r_kept.join(ucount.select("user_id"), "user_id").persist()
    train = r_f.filter(F.col("user_id") % TEST_MOD != TEST_REM)
    stats["filtered_ratings"] = r_f.count()
    stats["filtered_users"] = ucount.count()
    stats["train_ratings"] = train.count()
stats["filter_seconds"] = round(t.sec, 1)
rated.unpersist()
top.to_parquet(os.path.join(OUT, "kept_books.parquet"))
ucount.select("user_id").toPandas().to_parquet(os.path.join(OUT, "kept_users.parquet"))
print({k: stats[k] for k in ["filtered_ratings", "filtered_users", "train_ratings"]}, flush=True)

# MinHash signatures
# Each book = the SET of users who rated it. h_k(user) = (a_k * user + b_k) mod P.
# Signature of a book = for every k, the minimum h_k over its users  (Lec 8: "first row with a 1").
rng = np.random.default_rng(1)
A = rng.integers(1, P, NUM_HASHES)
B = rng.integers(0, P, NUM_HASHES)
hash_cols = [((F.lit(int(A[k])) * F.col("user_id").cast("long") + F.lit(int(B[k]))) % P).alias(f"h{k}")
             for k in range(NUM_HASHES)]
with Timer("MinHash signatures (100 hash functions)") as t:
    sig = (train.select("book_id", *hash_cols)
           .groupBy("book_id")
           .agg(*[F.min(f"h{k}").alias(f"h{k}") for k in range(NUM_HASHES)])
           .persist())
    sig_pd = sig.toPandas().sort_values("book_id").reset_index(drop=True)
stats["minhash_seconds"] = round(t.sec, 1)
np.save(os.path.join(OUT, "signatures.npy"), sig_pd[[f"h{k}" for k in range(NUM_HASHES)]].to_numpy(np.int64))
sig_pd[["book_id"]].to_parquet(os.path.join(OUT, "signature_books.parquet"))

# LSH: banding
# Split the 100-row signature into 50 bands of 2 rows. Two books become a CANDIDATE PAIR
# if they fall into the same bucket in at least one band. Threshold ~ (1/b)^(1/r) = 0.14.
with Timer("LSH banding -> candidate pairs") as t:
    bands = F.array(*[
        F.struct(F.lit(b).alias("band"),
                 F.xxhash64(*[F.col(f"h{b * ROWS + r}") for r in range(ROWS)]).alias("bucket"))
        for b in range(BANDS)])
    buckets = sig.select("book_id", F.explode(bands).alias("x")).select("book_id", "x.band", "x.bucket")
    # drop huge buckets (would only create noise pairs)
    sizes = buckets.groupBy("band", "bucket").count().filter((F.col("count") >= 2) & (F.col("count") <= 300))
    b2 = buckets.join(sizes.select("band", "bucket"), ["band", "bucket"])
    pairs = (b2.alias("x").join(b2.alias("y"), ["band", "bucket"])
             .filter(F.col("x.book_id") < F.col("y.book_id"))
             .select(F.col("x.book_id").alias("b1"), F.col("y.book_id").alias("b2"))
             .distinct())
    pairs_pd = pairs.toPandas()
stats["lsh_seconds"] = round(t.sec, 1)
stats["candidate_pairs"] = len(pairs_pd)
stats["all_possible_pairs"] = len(sig_pd) * (len(sig_pd) - 1) // 2
pairs_pd.to_parquet(os.path.join(OUT, "candidate_pairs.parquet"))

stats["config"] = {"N_BOOKS": N_BOOKS, "MIN_USER_RATINGS": MIN_USER_RATINGS, "NUM_HASHES": NUM_HASHES,
                   "BANDS": BANDS, "ROWS": ROWS, "TEST_USERS": f"user_id % {TEST_MOD} == {TEST_REM}"}
stats["total_spark_seconds"] = round(time.time() - t_all, 1)
with open(os.path.join(RESULTS, "step2_stats.json"), "w") as f:
    json.dump(stats, f, indent=2)
print(json.dumps(stats, indent=2))
spark.stop()
