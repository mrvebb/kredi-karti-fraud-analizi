"""Serbest Spark SQL sorgusu.

Kullanım:
    python sorgular/sorgu.py data/scaled/fraud_1000000.parquet "SELECT category, SUM(is_fraud) AS fraud FROM islemler GROUP BY category ORDER BY fraud DESC"

Veri 'islemler' adlı tablo olarak kullanılır. Sütunlar için:
    python sorgular/sorgu.py data/scaled/fraud_1000000.parquet sutunlar
"""
import sys
import time

from _spark_ortam import spark_baslat, veri_oku


def main():
    if len(sys.argv) != 3:
        sys.exit('Kullanım: python sorgular/sorgu.py <veri.parquet> "SELECT ... FROM islemler ..."')
    yol, sql = sys.argv[1], sys.argv[2]
    t0 = time.time()
    spark = spark_baslat("serbest-sorgu")
    df = veri_oku(spark, yol)
    df.createOrReplaceTempView("islemler")
    if sql.strip().lower() in ("sutunlar", "sütunlar", "schema"):
        df.printSchema()
        print(f"Satır sayısı: {df.count():,}")
        return
    print(f"Sorgu: {sql}\n")
    t1 = time.time()
    try:
        spark.sql(sql).show(50, truncate=False)
    except Exception as e:  # Spark'ın uzun hata metni yerine kısa açıklama
        msg = str(e).split("\n")[0]
        sys.exit(f"SQL hatası: {msg}")
    print(f"Sorgu süresi: {time.time() - t1:.1f} sn (toplam {time.time() - t0:.1f} sn)")
    spark.stop()


if __name__ == "__main__":
    main()
