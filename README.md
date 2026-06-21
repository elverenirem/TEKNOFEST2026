# TEKNOFEST 2026 Lojistik Teknolojileri Yarışması

## Proje Hakkında

Bu proje, TEKNOFEST 2026 Lojistik Teknolojileri Yarışması kapsamında geliştirilmiştir.

Çalışmanın amacı, geçmiş taşıma verilerini kullanarak 11–17 Mayıs 2026 tarihleri arasındaki transfer merkezi bazlı yük taleplerini tahmin etmek ve elde edilen tahminler doğrultusunda toplam operasyon maliyetini minimize edecek araç planlamasını oluşturmaktır.

Proje iki temel bileşenden oluşmaktadır.

- Talep Tahmini
- Araç Planlama ve Optimizasyon

---

# Yarışma Problemi

Yarışma kapsamında aşağıdaki veri setleri kullanılmıştır.

| Veri Seti | Açıklama |
|------------|----------|
| Desi_talep.xlsx | Transfer merkezleri arasındaki geçmiş desi talepleri |
| Koordinatlar v2.xlsx | Transfer merkezlerinin koordinat bilgileri |
| Kiralık_Araçlar.xlsx | Günlük kiralık araç planı |
| Araç_Kapasite_Maliyet.xlsx | Araç kapasiteleri ve maliyet bilgileri |

Yarışma kapsamında beklenen çıktılar aşağıdaki gibidir.

- 11–17 Mayıs tarihleri için talep tahmini
- Araç planlama çıktısı
- Toplam operasyon maliyeti
- Kaynak kodları (GitHub)

---

# Çözüm Yaklaşımı

Çözüm iki ana aşamadan oluşmaktadır.

1. Talep Tahmini
2. Araç Planlama ve Optimizasyon

İş akışı aşağıdaki gibidir.

```
Geçmiş Talep Verisi
        │
        ▼
Özellik Mühendisliği
        │
        ▼
LightGBM Modeli
        │
        ▼
11–17 Mayıs Talep Tahmini
        │
        ▼
Kiralık Araç Yerleşimi
        │
        ▼
Spot Araç Optimizasyonu
        │
        ▼
Minimum Maliyetli Araç Planı
```

Talep tahmini tamamlandıktan sonra elde edilen tahminler doğrudan optimizasyon modülüne aktarılmakta ve araç planlaması bu tahminler üzerinden gerçekleştirilmektedir.

---

## Talep Tahmini

Talep tahmini aşamasında LightGBM regresyon modeli kullanılmıştır.

Model oluşturulurken aşağıdaki özelliklerden yararlanılmıştır.

- Ay
- Gün
- Hafta
- Haftanın günü
- Hafta sonu bilgisi
- Lag1 (Bir önceki gün talebi)
- Lag7 (Bir hafta önceki talep)
- 7 günlük hareketli ortalama
- 7 günlük hareketli standart sapma

Transfer merkezleri Label Encoding yöntemi ile sayısal hale dönüştürülmüştür.

Model, **1 Ocak–30 Nisan 2026** tarihleri arasındaki veriler ile eğitilmiş, **1–10 Mayıs 2026** tarihleri arasındaki veriler üzerinde doğrulanmıştır.

11–17 Mayıs tarihleri arasındaki tahminler recursive forecasting yaklaşımı ile üretilmiştir. Böylece her gün elde edilen tahminler bir sonraki günün gecikmeli değişkenlerinin hesaplanmasında kullanılmıştır.

---

# Araç Planlama ve Optimizasyon

Talep tahmini tamamlandıktan sonra araç planlaması gerçekleştirilmiştir.

Optimizasyon iki aşamalı olarak tasarlanmıştır.

## Kiralık Araç Yerleşimi

İlk olarak yarışma kuralları gereği kiralık araçlar kullanılmaktadır.

Her hat için mevcut kiralık araç kapasitesi hesaplanmakta ve talep öncelikle bu kapasite ile karşılanmaktadır.

## Spot Araç Optimizasyonu

Kiralık araç kapasitesinin yetersiz kaldığı durumlarda kalan talep spot araçlar ile karşılanmaktadır.

Optimizasyon modeli aşağıdaki kriterleri dikkate almaktadır.

- Araç kapasitesi
- Sabit maliyet
- Kilometre başına maliyet
- Transfer merkezleri arasındaki mesafe
- Toplam operasyon maliyetinin minimize edilmesi

Optimizasyon modeli PuLP kütüphanesi kullanılarak oluşturulmuş ve CBC Solver ile çözülmüştür.

---

# Kullanılan Optimizasyon Yaklaşımı

Bu çalışma, Heterogeneous Capacitated Vehicle Routing Problem (HCVRP) literatüründeki kapasite planlama yaklaşımından esinlenmiş olup yarışma problemine uygun şekilde Karma Tam Sayılı Programlama (Mixed Integer Programming - MIP) modeli ile çözülmüştür.

Araç filosu farklı kapasite ve maliyet özelliklerine sahip araçlardan oluşmaktadır.

Klasik HCVRP problemlerinden farklı olarak bu yarışmada müşteri ziyaret sıralaması veya rota optimizasyonu bulunmamaktadır. Bunun yerine her transfer merkezi çifti için tahmin edilen talebi karşılayacak en düşük maliyetli araç kombinasyonu belirlenmektedir.

Optimizasyon modelinde kullanılan temel kapasite kısıtı aşağıdaki şekildedir.

```
Kiralık Araç Kapasitesi + Spot Araç Kapasitesi ≥ Tahmin Edilen Talep
```

---

# Mesafe Hesabı

Transfer merkezleri arasındaki mesafeler koordinat bilgileri kullanılarak Haversine formülü ile hesaplanmıştır.

Bu yaklaşım yarışma dokümanında belirtilen kuş uçuşu mesafe kuralına uygundur.

---

# Yarışma Kısıtları

Çözüm geliştirilirken yarışma kapsamında belirtilen kurallar dikkate alınmıştır.

- Kiralık araçlar öncelikli olarak kullanılmaktadır.
- Spot araçlar yalnızca ihtiyaç halinde kullanılmaktadır.
- Mesafeler kuş uçuşu olarak hesaplanmaktadır.
- Araç dönüşleri dikkate alınmamaktadır.
- Her hat için tahmin edilen talep tamamen karşılanmaktadır.

---

# Kullanılan Teknolojiler

- Python
- Pandas
- NumPy
- LightGBM
- Scikit-learn
- PuLP
- CBC Solver
- OpenPyXL

---

# Proje Yapısı

```
TEKNOFEST2026
│
├── data
├── notebooks
├── outputs
├── src
│   ├── forecasting.py
│   ├── optimization.py
│   ├── feature_engineering.py
│   ├── utils.py
│   └── config.py
│
├── main.py
├── requirements.txt
└── README.md
```

---

# Kurulum

```bash
pip install -r requirements.txt

python main.py
```

---

# Çıktılar

Program çalıştırıldığında aşağıdaki dosyalar otomatik olarak oluşturulmaktadır.

- Tahminlenen_Talep.xlsx
- Arac_Planlama.xlsx

Bu proje kapsamında oluşturulan talep tahminleri `Tahminlenen_Talep.xlsx`, araç planlama sonuçları ise `Arac_Planlama.xlsx` dosyaları olarak üretilmektedir. Tüm kaynak kodları bu GitHub deposunda yer almaktadır.

---

## Sonuçlar

| Ölçüt | Değer |
|-------|-------:|
| Eğitim Dönemi | 1 Ocak–30 Nisan 2026 |
| Validasyon Dönemi | 1–10 Mayıs 2026 |
| Tahmin Dönemi | 11–17 Mayıs 2026 |
| Tahmin Modeli | LightGBM |
| RMSE | 5606.09 |
| MAE | 3741.15 |
| WMAPE | %30.84 |
| Optimizasyon | PuLP + CBC Solver |
| Mesafe Hesabı | Haversine |
| Toplam Operasyon Maliyeti | 11.257.559,08 TL |

> **Not:** Veri setinde çok düşük hacimli (5–100 desi) transferler bulunduğundan klasik MAPE metriği aşırı duyarlılık göstermektedir. Bu nedenle operasyonel performans değerlendirmesinde WMAPE daha temsil edici bir metrik olarak raporlanmıştır.


---

# Gelecek Çalışmalar

İlerleyen çalışmalarda aşağıdaki geliştirmeler planlanmaktadır.

- Hiperparametre optimizasyonu
- Ensemble tahmin modelleri
- Zaman serisi çapraz doğrulama
- Çok dönemli araç planlaması