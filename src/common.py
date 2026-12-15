"""Shared settings: paths and the Spark session (local mode).

All paths are relative to the repository root and can be changed with environment variables:
  BD_DATA      folder with the raw CSV files          (default: <repo>/data)
  BD_OUT       folder for intermediate files           (default: <repo>/out)
  BD_JAVA_HOME Java 8, 11 or 17 for Spark 3.5          (default: the current JAVA_HOME)
"""
import os
import sys
import time

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.environ.get("BD_DATA", os.path.join(BASE, "data"))
OUT = os.environ.get("BD_OUT", os.path.join(BASE, "out"))
TMP = os.path.join(BASE, "tmp")
RESULTS = os.path.join(BASE, "results")      # step*_stats.json (small, kept in git)
CHARTS = os.path.join(BASE, "charts")        # png charts (kept in git)
APP_DATA = os.path.join(BASE, "app_data")    # what the web app needs (kept in git)
for _d in (DATA, OUT, TMP, RESULTS, CHARTS, APP_DATA):
    os.makedirs(_d, exist_ok=True)

if os.environ.get("BD_JAVA_HOME"):
    os.environ["JAVA_HOME"] = os.environ["BD_JAVA_HOME"]
os.environ["PYSPARK_PYTHON"] = sys.executable
os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable
os.environ["SPARK_LOCAL_DIRS"] = TMP


def spark_session(app="goodreads-recsys", driver_mem=None):
    """Local Spark using all CPU cores. Driver memory: BD_DRIVER_MEM (default 6g)."""
    from pyspark.sql import SparkSession
    driver_mem = driver_mem or os.environ.get("BD_DRIVER_MEM", "6g")
    spark = (
        SparkSession.builder.appName(app)
        .master("local[*]")
        .config("spark.driver.memory", driver_mem)
        .config("spark.sql.shuffle.partitions", "64")
        .config("spark.local.dir", TMP)
        .config("spark.driver.extraJavaOptions", f"-Djava.io.tmpdir={TMP}")
        .config("spark.ui.showConsoleProgress", "false")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("ERROR")
    return spark


class Timer:
    """Prints how long each step takes."""

    def __init__(self, label):
        self.label = label

    def __enter__(self):
        self.t0 = time.time()
        print(f"[START] {self.label}", flush=True)
        return self

    def __exit__(self, *a):
        self.sec = time.time() - self.t0
        print(f"[DONE ] {self.label}: {self.sec:.1f} s", flush=True)
