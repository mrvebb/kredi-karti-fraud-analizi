# Spark konsolu (python -i sorgular/spark_baslat.py): Spark'ı başlatır, veriyi 'islemler' tablosu olarak tanımlar, sonra komut bekler.
import os, sys
os.environ["PYSPARK_PYTHON"] = sys.executable
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

from pyspark.sql import SparkSession
from pyspark.sql import functions as F

spark = (SparkSession.builder.appName("grup4-konsol").master("local[*]")
         .config("spark.sql.session.timeZone", "UTC").getOrCreate())
spark.sparkContext.setLogLevel("ERROR")

# Repo kökünden ya da sorgular/ klasöründen çalıştırılabilir
VERI = next((p for p in ("data/scaled/fraud_1000000.parquet", "../data/scaled/fraud_1000000.parquet")
             if os.path.exists(p)), None)
if VERI is None:
    sys.exit("data/scaled/fraud_1000000.parquet bulunamadı. Önce Öğrenci 1'in betiğini çalıştırın.")
df = spark.read.parquet(VERI)
df.createOrReplaceTempView("islemler")

print()
print("=" * 60)
print(" Spark", spark.version, "hazır.  Veri: 1.000.000 işlem")
print(" Tablo adı: islemler     DataFrame: df")
print(' Örnek:  spark.sql("SELECT COUNT(*) FROM islemler").show()')
print(" Çıkmak için: exit()")
print("=" * 60)
