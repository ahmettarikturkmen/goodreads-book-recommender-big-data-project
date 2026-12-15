"""Book recommender UI (Streamlit). Reads the neighbours precomputed offline by Spark + Step 3.

Run from the repository root:  streamlit run src/app.py
"""
import os
import numpy as np
import pandas as pd
import streamlit as st

APP = os.environ.get("BD_APP", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "app_data"))
st.set_page_config(page_title="Goodreads Book Recommender", layout="wide")


@st.cache_data
def load(version):
    books = pd.read_parquet(os.path.join(APP, "books.parquet")).reset_index(drop=True)
    z = np.load(os.path.join(APP, "neighbors.npz"))
    books["label"] = books["title"] + " — " + books["authors"].str.split(",").str[0]
    return books, z["nb"], z["sim"], z["pop"]


def cover(b):
    """Book cover, or a plain placeholder card when no cover exists."""
    url = b["image_url"]
    if isinstance(url, str) and "nophoto" not in url:
        st.markdown(f'<img src="{url}" alt="" style="width:110px;height:165px;object-fit:cover;'
                    f'border-radius:6px">', unsafe_allow_html=True)
    else:
        title = str(b["title"]).split("(")[0].strip()
        title = title.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        st.markdown(f'<div style="width:110px;height:165px;border-radius:6px;background:#2A3550;'
                    f'border:2px dashed #5A6A8A;color:#E8E2D4;padding:10px;box-sizing:border-box;'
                    f'display:flex;flex-direction:column;align-items:center;justify-content:center;'
                    f'gap:8px;text-align:center;overflow:hidden">'
                    f'<div style="font-size:12px;font-weight:600;letter-spacing:1px;color:#A9B4C8">NO COVER</div>'
                    f'<div style="font-size:12px;line-height:1.2">{title}</div></div>',
                    unsafe_allow_html=True)


# reload automatically when the data files change (e.g. after re-running the pipeline)
books, NB, SIM, POP = load(os.path.getmtime(os.path.join(APP, "books.parquet")))
n_books = len(books)
all_genres = sorted({g for gs in books["genres"] for g in gs})

st.title("Goodreads Book Recommender")
st.caption("Item-Item Collaborative Filtering · centered cosine similarity · MinHash + LSH · "
           "learned from 229 million Goodreads interactions with Apache Spark")

if "fav" not in st.session_state:
    st.session_state.fav = []

left, right = st.columns([3, 1])
with left:
    q = st.text_input("Search a favourite book (title or author)", placeholder="e.g. Harry Potter, 1984, Tolkien ...")
    if q.strip():
        m = books[books["label"].str.contains(q.strip(), case=False, regex=False)]
        m = m.sort_values("n_ratings_in_data", ascending=False).head(30)
        if len(m):
            c1, c2 = st.columns([5, 1])
            pick = c1.selectbox("Matches (most popular first)", m.index.tolist(),
                                format_func=lambda i: books.loc[i, "label"], label_visibility="collapsed")
            if c2.button("Add", use_container_width=True) and pick not in st.session_state.fav:
                st.session_state.fav.append(pick)
        else:
            st.info("No book found - try another word.")
    st.markdown("**Your favourites:**" if st.session_state.fav else "_No favourites yet - search and press **Add**._")
    for i in list(st.session_state.fav):
        a, b = st.columns([12, 1])
        a.write(books.loc[i, "label"])
        if b.button("✕", key=f"rm{i}"):
            st.session_state.fav.remove(i)
            st.rerun()
with right:
    genre = st.selectbox("Only recommend genre", ["Any genre"] + all_genres)
    k = st.slider("How many books?", 5, 20, 10)

if st.button("Recommend", type="primary", disabled=not st.session_state.fav):
    fav = list(st.session_state.fav)
    scores = np.zeros(n_books, dtype=np.float32)
    best_src = np.full(n_books, -1)
    best_val = np.zeros(n_books, dtype=np.float32)
    for f in fav:
        good = SIM[f] > 0
        nbs, sims = NB[f][good], SIM[f][good]
        np.add.at(scores, nbs, sims)
        upd = sims > best_val[nbs]
        best_val[nbs[upd]] = sims[upd]
        best_src[nbs[upd]] = f
    scores[fav] = -1
    if genre != "Any genre":
        ok = books["genres"].apply(lambda gs: genre in gs).to_numpy()
        scores[~ok] = -1
    order = [i for i in np.argsort(-scores) if scores[i] > 0][:k]
    if not order:
        st.warning("No similar books found for this selection - showing popular books instead.")
        order = [i for i in POP if i not in fav][:k]

    st.subheader(f"Recommended for you ({len(order)})")
    for n, i in enumerate(order):
        if n % 5 == 0:                      # a new row of 5 cards, so rows stay aligned
            cols = st.columns(5)
        b = books.iloc[i]
        with cols[n % 5]:
            cover(b)
            st.markdown(f"**{n + 1}. {b['title']}**")
            st.caption(f"{b['authors'].split(',')[0]} · ⭐ {b['average_rating']:.2f}")
            if scores[i] > 0:
                st.caption(f"score {scores[i]:.2f} · because you liked "
                           f"*{books.iloc[best_src[i]]['title'][:40]}*")
            if len(b["genres"]):
                st.caption(" · ".join(b["genres"][:3]))

with st.expander("How does it work?"):
    st.markdown(
        "1. **Data:** 229M user-book interactions (UCSD Goodreads Book Graph), processed with Apache Spark.\n"
        "2. **Item vectors:** each book = vector of user ratings, mean-centered (Lecture: Recommender Systems).\n"
        "3. **Candidate pairs:** MinHash signatures + LSH banding find likely-similar books "
        "without comparing every pair (Lecture: Similarity).\n"
        "4. **Similarity:** centered cosine on the candidate pairs; each book keeps its top-50 neighbours.\n"
        "5. **Recommend:** sum of similarities to all of your favourite books -> top-k.")
