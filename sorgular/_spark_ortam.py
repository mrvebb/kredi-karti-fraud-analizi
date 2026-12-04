"""Ortak Spark başlatma: Windows'ta Java/Hadoop/Python yollarını kendisi bulur."""
import glob
import os
import shutil
import sys


def _ortam_hazirla():
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    # Spark'ın işçi süreçleri de aynı Python'u kullansın
    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
    os.environ.setdefault("PYSPARK_DRIVER_PYTHON", sys.executable)
    if os.name == "nt":
        if not os.environ.get("JAVA_HOME") and not shutil.which("java"):
            adaylar = []
            for kok in (r"C:\Program Files\Eclipse Adoptium", r"C:\Program Files\Java",
                        r"C:\Program Files\Microsoft", r"C:\Program Files\Zulu"):
                adaylar += glob.glob(os.path.join(kok, "jdk*"))
            if adaylar:
                os.environ["JAVA_HOME"] = sorted(adaylar)[-1]
        if not os.environ.get("HADOOP_HOME") and os.path.isdir(r"C:\hadoop"):
            os.environ["HADOOP_HOME"] = r"C:\hadoop"
            os.environ["PATH"] = r"C:\hadoop\bin;" + os.environ.get("PATH", "")


def spark_baslat(ad="grup4-sorgu"):
    _ortam_hazirla()
    from pyspark.sql import SparkSession
    spark = (SparkSession.builder.appName(ad).master("local[*]")
             .config("spark.driver.memory", "4g")
             .config("spark.sql.session.timeZone", "UTC")
             .config("spark.ui.showConsoleProgress", "false")
             .getOrCreate())
    spark.sparkContext.setLogLevel("ERROR")
    return spark


def veri_oku(spark, yol):
    if not os.path.exists(yol):
        sys.exit(f"HATA: '{yol}' bulunamadı. Komutu repo kök klasöründen çalıştırın (data/scaled orada olmalı).")
    if yol.rstrip("/\\").lower().endswith(".csv"):
        return (spark.read.option("header", True)
                .option("timestampFormat", "yyyy-MM-dd HH:mm:ss")
                .option("inferSchema", True).csv(yol))
    return spark.read.parquet(yol)
