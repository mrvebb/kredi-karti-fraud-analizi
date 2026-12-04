# Spark ile canlı sorgular

Sunumda sorulan sorguları Spark üzerinde canlı çalıştırmak için. Veri: Öğrenci 1'in çıktısı
`data/scaled/fraud_<n>.parquet` (önce `src/ogrenci1_veri_hazirlama.py` çalışmış olmalı).
Bütün komutlar **repo kök klasöründen** çalıştırılır.

| Dosya | Ne yapar |
|---|---|
| `tarih_analizi.py` | İki tarih arasındaki işlemler: toplam / fraud sayısı, fraud oranı, tutarlar, haftalık-günlük kırılım, kategori ve saate göre fraud, süre |
| `sorgu.py` | Serbest Spark SQL sorgusu; veri `islemler` adlı tablo |
| `spark_baslat.py` | Etkileşimli Spark konsolu: Spark'ı açar, veriyi `islemler` tablosu ve `df` olarak hazırlar, komut bekler |
| `canli_sorgu.ipynb` | Aynı hazırlık Jupyter defterinde; en altta canlı sorgu için boş hücreler |
| `SORGU_KALIPLARI.txt` | Hazır sorgu kalıpları (Spark SQL ve DataFrame API) |
| `_spark_ortam.py` | Ortak Spark başlatma (Windows'ta JAVA_HOME / HADOOP_HOME'u kendisi bulur) |

## Kullanım

```bash
# Tarih aralığı analizi
python sorgular/tarih_analizi.py data/scaled/fraud_1000000.parquet 2019-01-15 2019-02-25

# Serbest SQL
python sorgular/sorgu.py data/scaled/fraud_1000000.parquet "SELECT category, SUM(is_fraud) AS fraud FROM islemler GROUP BY category ORDER BY fraud DESC"
python sorgular/sorgu.py data/scaled/fraud_1000000.parquet sutunlar      # şema ve satır sayısı

# Etkileşimli konsol: sorguyu yazıp Enter
python -i sorgular/spark_baslat.py
>>> spark.sql("SELECT COUNT(*) AS islem, SUM(is_fraud) AS fraud FROM islemler WHERE TO_DATE(trans_date_trans_time) BETWEEN '2019-01-15' AND '2019-02-25'").show()
```

Jupyter: `python -m jupyter notebook sorgular/canli_sorgu.ipynb`; hücreleri Shift + Enter ile çalıştırın.
VS Code'da açılıyorsa sağ üstten projenin sanal ortamını (`.venv`) kernel olarak seçin.

Örnek çıktı (1M, 2019-01-15 → 2019-02-25): 38.914 işlem, 417 fraud (%1,07); fraud ortalama tutarı
$548,76, normal $67,31; en çok fraud saat 22–23'te.
