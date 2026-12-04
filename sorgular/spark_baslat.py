# Spark konsolu (python -i sorgular/spark_baslat.py): Spark'ı başlatır, veriyi 'islemler' tablosu olarak tanımlar, sonra komut bekler.
import os, sys

from pyspark.sql import functions as F

# _spark_ortam: Windows'ta JAVA_HOME / HADOOP_HOME'u (winutils) kendisi bulur; onsuz parquet okunamaz
from _spark_ortam import spark_baslat

spark = spark_baslat("grup4-konsol")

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
