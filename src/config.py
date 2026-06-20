from pathlib import Path

# Proje dizini
BASE_DIR = Path(__file__).resolve().parent.parent

# Veri klasörü
DATA_DIR = BASE_DIR / "data"

# Çıktılar
OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Dosyalar
DESI_FILE = DATA_DIR / "Desi_talep.xlsx"
KOORDINAT_FILE = DATA_DIR / "Koordinatlar v2.xlsx"
KIRALIK_FILE = DATA_DIR / "Kiralık_Araçlar.xlsx"
ARAC_FILE = DATA_DIR / "Araç_Kapasite_Maliyet.xlsx"