"""Tarih aralığı analizi (Spark SQL).

Kullanım:
    python sorgular/tarih_analizi.py data/scaled/fraud_1000000.parquet 2019-01-15 2019-02-25

Verilen iki tarih arasındaki (ikisi de dahil) işlemleri süzer; toplam / fraud sayısı,
fraud oranı, tutarlar, günlük-haftalık kırılım, kategori ve saat bazında fraud gösterir.
"""
import sys
import time
from datetime import date, timedelta

from _spark_ortam import spark_baslat, veri_oku


def tarih(s):
    try:
        return date.fromisoformat(s)
    except ValueError:
        sys.exit(f"HATA: '{s}' geçerli bir tarih değil. Biçim: YYYY-AA-GG (ör. 2019-01-15)")


def baslik(metin):
    print("\n" + metin)
    print("-" * len(metin))


def main():
    if len(sys.argv) != 4:
        sys.exit("Kullanım: python sorgular/tarih_analizi.py <veri.parquet> <başlangıç YYYY-AA-GG> <bitiş YYYY-AA-GG>")
    yol, bas, bit = sys.argv[1], tarih(sys.argv[2]), tarih(sys.argv[3])
    if bit < bas:
        sys.exit("HATA: bitiş tarihi başlangıçtan önce olamaz.")
    bit_sonrasi = bit + timedelta(days=1)          # bitiş günü dahil

    t0 = time.time()
    spark = spark_baslat("tarih-analizi")
    df = veri_oku(spark, yol)
    df.createOrReplaceTempView("islemler")
    t_hazir = time.time()

    aralik = (f"trans_date_trans_time >= TIMESTAMP '{bas} 00:00:00' "
              f"AND trans_date_trans_time < TIMESTAMP '{bit_sonrasi} 00:00:00'")
    spark.sql(f"SELECT * FROM islemler WHERE {aralik}").cache().createOrReplaceTempView("aralik")

    print("=" * 64)
    print(f"Veri     : {yol}")
    print(f"Aralık   : {bas}  →  {bit}  ({(bit - bas).days + 1} gün)")
    print("=" * 64)

    # 1) Özet
    t1 = time.time()
    o = spark.sql("""
        SELECT COUNT(*)                                    AS islem,
               SUM(is_fraud)                               AS fraud,
               ROUND(SUM(amt), 2)                          AS toplam_tutar,
               ROUND(SUM(CASE WHEN is_fraud=1 THEN amt END), 2) AS fraud_tutar,
               ROUND(AVG(CASE WHEN is_fraud=0 THEN amt END), 2) AS ort_normal,
               ROUND(AVG(CASE WHEN is_fraud=1 THEN amt END), 2) AS ort_fraud
        FROM aralik""").collect()[0]
    t_ozet = time.time() - t1
    if not o["islem"]:
        spark.sql("SELECT MIN(trans_date_trans_time) AS ilk, MAX(trans_date_trans_time) AS son "
                  "FROM islemler").show(truncate=False)
        sys.exit("Bu aralıkta işlem yok. Verideki tarih aralığı yukarıda.")
    oran = 100 * o["fraud"] / o["islem"]
    baslik("1) Özet")
    print(f"İşlem sayısı         : {o['islem']:,}")
    print(f"Fraud sayısı         : {o['fraud']:,}")
    print(f"Fraud oranı          : %{oran:.3f}   (her {o['islem'] / max(o['fraud'], 1):,.0f} işlemde 1 fraud)")
    print(f"Toplam tutar         : ${o['toplam_tutar']:,.2f}")
    print(f"Fraud tutarı         : ${(o['fraud_tutar'] or 0):,.2f}")
    print(f"Ortalama tutar       : normal ${o['ort_normal']:,.2f}  |  fraud ${(o['ort_fraud'] or 0):,.2f}")

    # 2) Zaman kırılımı: kısa aralıkta günlük, uzun aralıkta haftalık
    gun_sayisi = (bit - bas).days + 1
    if gun_sayisi <= 31:
        baslik("2) Günlük kırılım")
        grup = "CAST(trans_date_trans_time AS DATE)"
    else:
        baslik("2) Haftalık kırılım (hafta başlangıcı)")
        grup = "DATE_TRUNC('week', trans_date_trans_time)"
    spark.sql(f"""
        SELECT CAST({grup} AS DATE) AS donem, COUNT(*) AS islem, SUM(is_fraud) AS fraud,
               ROUND(100 * AVG(is_fraud), 3) AS fraud_yuzde
        FROM aralik GROUP BY 1 ORDER BY 1""").show(60, truncate=False)

    # 3) Kategori
    baslik("3) En çok fraud görülen kategoriler")
    spark.sql("""
        SELECT category AS kategori, COUNT(*) AS islem, SUM(is_fraud) AS fraud,
               ROUND(100 * AVG(is_fraud), 2) AS fraud_yuzde
        FROM aralik GROUP BY category ORDER BY fraud DESC LIMIT 5""").show(truncate=False)

    # 4) Saat
    baslik("4) En çok fraud görülen saatler")
    spark.sql("""
        SELECT HOUR(trans_date_trans_time) AS saat, COUNT(*) AS islem, SUM(is_fraud) AS fraud,
               ROUND(100 * AVG(is_fraud), 2) AS fraud_yuzde
        FROM aralik GROUP BY 1 ORDER BY fraud DESC LIMIT 5""").show(truncate=False)

    print(f"Süre: Spark açılışı + okuma {t_hazir - t0:.1f} sn | filtre + özet sorgusu {t_ozet:.1f} sn | "
          f"toplam {time.time() - t0:.1f} sn")
    spark.stop()


if __name__ == "__main__":
    main()
