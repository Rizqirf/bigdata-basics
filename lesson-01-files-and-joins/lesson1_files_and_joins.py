import csv
import os
import sys
from pathlib import Path

# Keep driver and worker Python matched inside macOS venvs
os.environ["PYSPARK_PYTHON"] = sys.executable
os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable

from pyspark.sql import SparkSession
from pyspark.sql import functions as F

# 1. Generate small local CSV datasets (one large-ish table, one tiny lookup)
base = Path(".")
trips_csv = base / "trips.csv"
zones_csv = base / "zones.csv"

with zones_csv.open("w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["zone_id", "borough"])
    w.writerows([(1, "Manhattan"), (2, "Brooklyn"), (3, "Queens"), (4, "Bronx")])

with trips_csv.open("w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["trip_id", "zone_id", "fare"])
    for i in range(1, 50_001):
        w.writerow([i, (i % 4) + 1, round(10.0 + (i % 25) * 1.5, 2)])

# 2. Start local Spark
spark = SparkSession.builder.appName("Lesson1FilesAndJoins").master("local[*]").getOrCreate()
spark.sparkContext.setLogLevel("WARN")  # Quiets noisy startup logs

# 3. Read CSV (inferSchema reads the file twice to guess column types)
df_trips = spark.read.option("header", True).option("inferSchema", True).csv(str(trips_csv))
df_zones = spark.read.option("header", True).option("inferSchema", True).csv(str(zones_csv))

print("\n--- Inferred CSV Schema ---")
df_trips.printSchema()

# 4. Write as Parquet (columnar, compressed, stores schema inside the file)
df_trips.write.mode("overwrite").parquet("trips_parquet")
df_trips_pq = spark.read.parquet("trips_parquet")
print(f"Rows loaded from Parquet: {df_trips_pq.count()}")

# 5. Join Method A: Force Sort-Merge Join (shuffle-heavy; AQE off just for demo)
spark.conf.set("spark.sql.adaptive.enabled", False)
spark.conf.set("spark.sql.autoBroadcastJoinThreshold", -1)

smj = df_trips_pq.join(df_zones, "zone_id")
print("\n--- Plan A: Sort-Merge Join (shuffles BOTH tables) ---")
smj.explain()

# 6. Join Method B: Broadcast the tiny lookup table (avoids shuffling trips)
bhj = df_trips_pq.join(F.broadcast(df_zones), "zone_id")
print("\n--- Plan B: Broadcast Hash Join (copies small table only) ---")
bhj.explain()

# 7. Run one aggregation so you can inspect it in Spark UI
bhj.groupBy("borough").agg(
    F.count("*").alias("trips"),
    F.round(F.avg("fare"), 2).alias("avg_fare"),
).orderBy("borough").show()

input("Spark UI is live at http://localhost:4040 — press Enter to stop...")
spark.stop()