"""STEP 1 - Convert the 4.3 GB interactions CSV (229M rows) to columnar Parquet.

Streaming conversion with pyarrow: the file is read in 64 MB blocks, so memory use
stays small. Parquet is compressed + columnar, so Spark reads it many times faster.
"""
import os
import json
import pyarrow as pa
import pyarrow.csv as pv
import pyarrow.parquet as pq
from common import DATA, RESULTS, Timer

src = os.path.join(DATA, "goodreads_interactions.csv")
dst = os.path.join(DATA, "interactions.parquet")

types = {"user_id": pa.int32(), "book_id": pa.int32(), "is_read": pa.int8(),
         "rating": pa.int8(), "is_reviewed": pa.int8()}

with Timer("CSV -> Parquet") as t:
    reader = pv.open_csv(src, read_options=pv.ReadOptions(block_size=64 << 20),
                         convert_options=pv.ConvertOptions(column_types=types))
    writer = None
    rows = 0
    for batch in reader:
        tbl = pa.Table.from_batches([batch])
        if writer is None:
            writer = pq.ParquetWriter(dst, tbl.schema, compression="snappy")
        writer.write_table(tbl)
        rows += tbl.num_rows
        if rows % 20_000_000 < tbl.num_rows:
            print(f"  {rows:,} rows", flush=True)
    writer.close()

info = {
    "csv_rows": rows,
    "csv_size_gb": round(os.path.getsize(src) / 1e9, 2),
    "parquet_size_gb": round(os.path.getsize(dst) / 1e9, 2),
    "convert_seconds": round(t.sec, 1),
}
print(info)
with open(os.path.join(RESULTS, "step1_convert.json"), "w") as f:
    json.dump(info, f, indent=2)
