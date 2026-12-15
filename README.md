# Goodreads Book Recommender

**Big Data Analytics course project**
Ahmet Tarık Türkmen (G221210087) · Mehmet Zahid Görgeç (G221210060) · December 2026

You type the books you love and get the 10 books you are most likely to love next. The recommendations are learned from **228,648,342 Goodreads user–book interactions** (a 4.3 GB CSV file). We process the data with **Apache Spark**, find candidate pairs with **MinHash + Locality-Sensitive Hashing**, and score them with **item-item collaborative filtering**.

![Web app: recommendations for Dune](charts/demo_dune.png)

| | |
|---|---|
| Report (PDF) | [`docs/report.pdf`](docs/report.pdf) |
| Slides (PDF) | [`docs/slides.pdf`](docs/slides.pdf) |
| Run the web app in 2 minutes | [Quick start](#quick-start-web-app-only-about-2-minutes) |
| Reproduce everything from the raw data | [Full pipeline](#full-pipeline-from-the-raw-data-about-30-minutes) |

---

## Results

| | |
|---|---|
| Interactions processed | 228,648,342 (876,145 users, 2,360,650 books) |
| Explicit ratings | 104,551,549 |
| Ratings used for the model | 48,958,105 by 624,212 users on 9,996 books (47% of all ratings) |
| Spark processing time | 330 s (local mode, 16 threads) |
| LSH candidate pairs | 356,788 of 49,955,010 possible pairs (**0.71%**) |
| LSH recall of each book’s true top-10 neighbours | 52.6% |

**Hit rate @10** (leave-one-out, 3,114 held-out users never seen in training):

| Method | Hit rate @10 |
|---|---|
| Item-item CF + LSH (our system) | **22.4%** |
| Item-item CF, exact (all pairs) | 23.1% |
| Most popular books (baseline) | 8.8% |

Our system is **2.5× better** than recommending bestsellers. LSH costs only 0.7 points while comparing 0.71% of the pairs.

---

## Quick start: web app only (about 2 minutes)

The repository already contains the trained model in [`app_data/`](app_data) (3 MB: the 50 nearest neighbours of every book plus the book metadata). **No data download and no Java are needed for the demo.**

Requirements: Python 3.10 or 3.11.

```bash
git clone https://github.com/ahmettarikturkmen/goodreads-book-recommender-big-data-project.git
cd goodreads-book-recommender-big-data-project
python -m venv venv
# Windows:      venv\Scripts\activate
# macOS/Linux:  source venv/bin/activate
pip install streamlit==1.65.0 pandas==2.3.3 pyarrow==25.0.1 numpy==1.26.4
streamlit run src/app.py
```

Open http://localhost:8501, then:

1. Search for a book (title or author), for example *Dune*, and press **Add**. You can add several favourites of any genre.
2. Optionally choose a genre on the right and how many books you want (5–20).
3. Press **Recommend**. Every result shows its score and *“because you liked …”*.

---

## Full pipeline: from the raw data (about 30 minutes)

### Requirements

| | |
|---|---|
| Python | 3.10 or 3.11, packages in [`requirements.txt`](requirements.txt) |
| Java | 8, 11 or 17 (needed by Spark 3.5). Newer versions such as Java 21+ do not work with Spark 3.5. |
| Disk | about 6 GB free (4.4 GB raw data + 1 GB Parquet + temporary files) |
| RAM | 16 GB recommended (Spark driver uses 6 GB by default) |
| Time | download ≈ 15 min (depends on the connection), processing ≈ 11 min |

```bash
pip install -r requirements.txt
```

If your default Java is not 8, 11 or 17, point the scripts to a suitable one:

```bash
# Windows (PowerShell)
$env:BD_JAVA_HOME = "C:\Program Files\Java\jre1.8.0_xxx"
# macOS/Linux
export BD_JAVA_HOME=/path/to/java17
```

### Steps

Run from the `src` folder:

```bash
cd src
python download_data.py      # 4.4 GB into ../data  (resumable, checks file sizes)
python step1_convert.py      # CSV -> Parquet                       ~1 min
python step2_spark.py        # Spark: statistics, filtering, MinHash, LSH   ~6 min
python step3_similarity.py   # similarity, top-50 neighbours, evaluation    ~4 min
python step4_charts.py       # charts into ../charts                ~10 s
cd ..
streamlit run src/app.py
```

| Step | What it does | Output |
|---|---|---|
| `download_data.py` | Downloads the raw files (see [Data](#data)) | `data/` |
| `step1_convert.py` | Streams the 4.3 GB CSV into a columnar Parquet file with pyarrow (4.32 GB → 0.96 GB) | `data/interactions.parquet`, `results/step1_convert.json` |
| `step2_spark.py` | **Spark**: global statistics, RDD `map → reduceByKey` vs DataFrame histogram, ratings per book and user, broadcast join to the 9,996 books with metadata, users with ≥ 10 ratings, train/test split, **MinHash** (100 hash functions), **LSH banding** (50 bands × 2 rows) | `out/*.parquet`, `results/step2_stats.json` |
| `step3_similarity.py` | Mean-centered item vectors, **centered cosine** similarity, top-50 neighbours restricted to LSH candidates, LSH recall, **hit rate @10** evaluation, app data | `app_data/`, `results/step3_stats.json` |
| `step4_charts.py` | The six charts used in the report and slides | `charts/` |
| `app.py` | Streamlit web app that reads `app_data/` | – |

Optional settings (environment variables): `BD_DATA` (raw data folder), `BD_OUT` (intermediate files), `BD_DRIVER_MEM` (Spark driver memory, e.g. `4g` on an 8 GB machine), `BD_JAVA_HOME`.

---

## Method

```
 4.3 GB CSV ──pyarrow──▶ Parquet ──Spark──▶ statistics, filtering ──Spark──▶ MinHash signatures ──▶ LSH candidate pairs
                                                                                                       │
                       Web app ◀── top-50 neighbours per book ◀── centered cosine on candidate pairs ◀─┘
        (online: milliseconds)                     (offline: once, minutes)
```

1. **Item vectors.** Each book is a vector of the ratings its readers gave. We subtract the book’s mean rating (mean-centering), so generous and harsh readers count equally; missing ratings become 0.
2. **Candidate pairs with MinHash + LSH.** Each book is the set of its readers. 100 hash functions `h(x) = (a·x + b) mod (2³¹−1)` turn each set into a 100-number MinHash signature. The signature is split into 50 bands of 2 rows; two books that share a bucket in any band become a candidate pair. The threshold is about (1/50)^(1/2) ≈ 0.14 (the lecture example b = 20, r = 5 has 0.55, too strict for sparse reader sets). Buckets with more than 300 books are dropped as noise.
3. **Similarity.** Centered cosine `sim(i, j) = rᵢ · rⱼ / (‖rᵢ‖ ‖rⱼ‖)` on the candidate pairs. Each book keeps its 50 most similar neighbours. For the evaluation we also compute the exact similarity of all pairs once, to measure what LSH loses.
4. **Recommendation.** For the favourites F, `score(j) = Σ_{f∈F} sim(f, j)`; the top-k books are returned, optionally filtered by genre. The lecture’s weighted average predicts a rating. Our users only enter books they like, so all their ratings are equal and the weighted average could not rank the books. The sum of similarities can.
5. **Evaluation.** 0.5% of users (`user_id % 200 == 7`) are held out of training. For each held-out user with at least 5 liked books (4–5 stars), one liked book is hidden. The other liked books are the favourites, and we check whether the hidden book is in the top 10.

### Course topics used

| Lecture | Where |
|---|---|
| 1 – Introduction to Big Data | volume of the data; role of recommenders (Netflix 75%, Amazon 35%) |
| 2–3 – Hadoop and MapReduce | `map → reduceByKey` rating histogram (word-count pattern); why Spark instead of MapReduce for this work |
| 5.1–5.3 – Spark | DataFrames and RDDs, lazy evaluation, actions vs transformations, `persist`, broadcast join |
| 8 – Finding Similar Items | Jaccard similarity, MinHash, LSH banding and the S-curve |
| 11 – Recommender Systems | item-item collaborative filtering, centered cosine, evaluation |

---

## Data

| File | Size | Source |
|---|---|---|
| `goodreads_interactions.csv` | 4.32 GB, 228.6M rows: `user_id, book_id, is_read, rating, is_reviewed` | UCSD Goodreads Book Graph |
| `book_id_map.csv` | 36 MB | UCSD Goodreads Book Graph (maps CSV book ids to Goodreads ids) |
| `gb_books.csv`, `gb_tags.csv`, `gb_book_tags.csv` | 21 MB | goodbooks-10k (titles, authors, covers, genre tags of the 10,000 most popular books) |

The original UCSD Google Drive links no longer work and the UCSD mirror is very slow. `download_data.py` therefore uses identical copies on Hugging Face: [`zhangt766/Goodreads`](https://huggingface.co/datasets/zhangt766/Goodreads) and [`nirajandhakal/goodreads-book-recommend`](https://huggingface.co/datasets/nirajandhakal/goodreads-book-recommend). We checked the interactions file against the original: same size (4,318,621,741 bytes) and matching bytes at sampled positions.

The data is not included in this repository because of its size. It is meant for academic use. Please cite:

- Mengting Wan, Julian McAuley. *Item Recommendation on Monotonic Behavior Chains.* RecSys 2018.
- Mengting Wan, Rishabh Misra, Ndapa Nakashole, Julian McAuley. *Fine-Grained Spoiler Detection from Large-Scale Review Corpora.* ACL 2019.
- Zygmunt Zając. *goodbooks-10k: a new dataset for book recommendations.* FastML, 2017.

---

## Repository structure

```
goodreads-book-recommender/
├── README.md
├── requirements.txt
├── src/
│   ├── common.py            paths and Spark session
│   ├── download_data.py     raw data download
│   ├── step1_convert.py     CSV -> Parquet
│   ├── step2_spark.py       Spark statistics, filtering, MinHash, LSH
│   ├── step3_similarity.py  item-item CF, evaluation, app data
│   ├── step4_charts.py      charts
│   └── app.py               Streamlit web app
├── app_data/                trained model for the app (books + 50 neighbours each)
├── results/                 all measured numbers (JSON)
├── charts/                  charts and the app screenshot
└── docs/                    report and slides (PDF)
```

`data/`, `out/` and `tmp/` are created when the pipeline runs and are not tracked by git.

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `Java gateway process exited` or `UnsupportedClassVersionError` | Spark 3.5 needs Java 8, 11 or 17. Set `BD_JAVA_HOME`, as described above. |
| Spark runs out of memory | `BD_DRIVER_MEM=4g`, and close other programs. |
| Windows: `winutils.exe` / `HADOOP_HOME` warnings | Can be ignored. The pipeline never writes files with Spark; results are saved with pandas/pyarrow. |
| A download stopped | Run `python download_data.py` again; it resumes and checks sizes. |
| Some books show “NO COVER” | goodbooks-10k has no cover image for about one third of the books. |

## Limitations and future work

- Only the 9,996 books with metadata are recommended (they receive 47% of all ratings). With a cluster (HDFS + Spark) the same code could cover all 2.36M books.
- PageRank (Link Analysis lecture) on the “similar books” graph to find influential books.
- Latent-factor models (matrix factorization) and the review text.
