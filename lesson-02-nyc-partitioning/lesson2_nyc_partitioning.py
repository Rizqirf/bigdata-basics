import os
import sys

os.environ["PYSPARK_PYTHON"] = sys.executable
os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable

from pyspark.sql import SparkSession
from pyspark.sql import functions as F

spark = (
    SparkSession.builder.appName("Lesson2NYCPartitioning")
    .master("local[*]")
    .getOrCreate()
)
spark.sparkContext.setLogLevel("WARN")

# 1. Read real Parquet + lookup CSV
trips_raw = spark.read.parquet("data/yellow_tripdata_2025-01.parquet")
zones = (
    spark.read.option("header", True)
    .option("inferSchema", True)
    .csv("data/taxi_zone_lookup.csv")
)

raw_count = trips_raw.count()
input_parts = trips_raw.select(F.spark_partition_id()).distinct().count()
print(f"\nRaw rows: {raw_count:,} | Initial read partitions: {input_parts}")

# 2. Clean real-world bad records (negative fares, 0 distance, stray months)
trips = (
    trips_raw.filter(
        (F.col("fare_amount") > 0)
        & (F.col("trip_distance") > 0)
        & (F.col("tpep_dropoff_datetime") > F.col("tpep_pickup_datetime"))
        & (F.col("tpep_pickup_datetime") >= F.lit("2025-01-01"))
        & (F.col("tpep_pickup_datetime") < F.lit("2025-02-01"))
    )
    .withColumn("pickup_hour", F.hour("tpep_pickup_datetime"))
    .withColumn(
        "duration_mins",
        (
            F.unix_timestamp("tpep_dropoff_datetime")
            - F.unix_timestamp("tpep_pickup_datetime")
        )
        / 60.0,
    )
)

# 3. Broadcast-join pickup zone names (tiny 265-row lookup)
enriched = trips.join(
    F.broadcast(
        zones.select(F.col("LocationID").alias("PULocationID"), "Borough", "Zone")
    ),
    on="PULocationID",
    how="left",
)

# 4. Aggregation using SUM and COUNT (why you never average partial averages)
hourly_borough = (
    enriched.groupBy("Borough", "pickup_hour")
    .agg(
        F.count("*").alias("trip_count"),
        F.sum("fare_amount").alias("total_fare"),
        F.sum("duration_mins").alias("total_mins"),
    )
    .withColumn("avg_fare", F.round(F.col("total_fare") / F.col("trip_count"), 2))
    .withColumn("avg_mins", F.round(F.col("total_mins") / F.col("trip_count"), 2))
    .orderBy(F.desc("trip_count"))
)
print("\n--- Busiest Borough x Hour Slots ---")
hourly_borough.show(10, truncate=False)

# 5. Write Mode A: repartition(4) -> exactly 4 evenly distributed Parquet files
enriched.repartition(4).write.mode("overwrite").parquet("out_repartitioned")

# 6. Write Mode B: partitionBy("Borough") -> one folder per Borough
enriched.write.mode("overwrite").partitionBy("Borough").parquet("out_by_borough")

# 7. Test Partition Pruning: reading only Queens skips all other Borough folders
print("\n--- Partition Pruning Check (filter Borough == 'Queens') ---")
queens_only = spark.read.parquet("out_by_borough").filter(F.col("Borough") == "Queens")
queens_only.explain()
print(f"Queens trips: {queens_only.count():,}")

spark.stop()
