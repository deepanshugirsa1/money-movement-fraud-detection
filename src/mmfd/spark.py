from __future__ import annotations

import os

from pyspark.sql import SparkSession


def session(app: str = "mmfd") -> SparkSession:
    os.environ.setdefault("TZ", "UTC")
    spark = (
        SparkSession.builder.appName(app)
        .master(os.environ.get("MMFD_MASTER", "local[*]"))
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.sql.shuffle.partitions", os.environ.get("MMFD_PARTITIONS", "16"))
        .config("spark.driver.memory", os.environ.get("MMFD_DRIVER_MEMORY", "4g"))
        .config("spark.sql.adaptive.enabled", "true")
        .config("spark.ui.enabled", "false")
        .config("spark.ui.showConsoleProgress", "false")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("ERROR")
    return spark
