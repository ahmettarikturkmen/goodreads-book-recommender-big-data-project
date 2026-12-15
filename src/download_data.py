"""Downloads the raw data (about 4.4 GB) into <repo>/data.

  goodreads_interactions.csv  4.32 GB  UCSD Goodreads Book Graph, user-book interactions (228.6M rows)
  book_id_map.csv             36 MB    maps the CSV book ids to Goodreads book ids
  gb_books.csv / gb_tags.csv / gb_book_tags.csv   goodbooks-10k metadata (titles, authors, covers, genres)

The original UCSD Google Drive links no longer work, so we use identical copies on Hugging Face.
Files that already exist with the right size are skipped; a broken download can be resumed by running again.
"""
import os
import sys
import urllib.request

from common import DATA

HF = "https://huggingface.co/datasets"
FILES = [
    ("goodreads_interactions.csv", f"{HF}/zhangt766/Goodreads/resolve/main/raw/goodreads_interactions.csv", 4318621741),
    ("book_id_map.csv", f"{HF}/zhangt766/Goodreads/resolve/main/raw/book_id_map.csv", 37846957),
    ("gb_books.csv", f"{HF}/nirajandhakal/goodreads-book-recommend/resolve/main/books.csv", 3286659),
    ("gb_tags.csv", f"{HF}/nirajandhakal/goodreads-book-recommend/resolve/main/tags.csv", 722480),
    ("gb_book_tags.csv", f"{HF}/nirajandhakal/goodreads-book-recommend/resolve/main/book_tags.csv", 16665883),
]


def download(name, url, size):
    path = os.path.join(DATA, name)
    have = os.path.getsize(path) if os.path.exists(path) else 0
    if have == size:
        print(f"[skip] {name} already complete")
        return
    if have > size:
        os.remove(path)
        have = 0
    req = urllib.request.Request(url, headers={"Range": f"bytes={have}-"} if have else {})
    with urllib.request.urlopen(req) as r, open(path, "ab" if have else "wb") as f:
        done = have
        while True:
            chunk = r.read(8 << 20)
            if not chunk:
                break
            f.write(chunk)
            done += len(chunk)
            sys.stdout.write(f"\r{name}: {done / 1e9:.2f} / {size / 1e9:.2f} GB")
            sys.stdout.flush()
    print()
    ok = os.path.getsize(path) == size
    print(f"[{'ok' if ok else 'SIZE MISMATCH, run again'}] {name}")


if __name__ == "__main__":
    for f in FILES:
        download(*f)
