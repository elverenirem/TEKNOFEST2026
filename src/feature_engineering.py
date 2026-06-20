import pandas as pd


def create_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Talep verisi için feature engineering.
    """

    df = df.copy()

    # Tarih sıralaması
    df = df.sort_values("Tarih")

    # Takvim özellikleri
    df["Ay"] = df["Tarih"].dt.month
    df["Gun"] = df["Tarih"].dt.day
    df["Hafta"] = df["Tarih"].dt.isocalendar().week.astype(int)
    df["HaftaGunu"] = df["Tarih"].dt.dayofweek
    df["HaftaSonu"] = (df["HaftaGunu"] >= 5).astype(int)

    # Hat oluştur
    df["Hat"] = (
        df["Çıkış Transfer Merkezi"]
        + "_"
        + df["Varış Transfer Merkezi"]
    )

    # Hat bazında sırala
    df = df.sort_values(["Hat", "Tarih"])

    # Lag özellikleri
    df["Lag1"] = df.groupby("Hat")["Toplam Desi"].shift(1)
    df["Lag7"] = df.groupby("Hat")["Toplam Desi"].shift(7)

    # Rolling
    df["Rolling7"] = (
        df.groupby("Hat")["Toplam Desi"]
        .transform(lambda x: x.shift(1).rolling(7).mean())
    )

    df["RollingStd7"] = (
        df.groupby("Hat")["Toplam Desi"]
        .transform(lambda x: x.shift(1).rolling(7).std())
    )

    return df
from sklearn.preprocessing import LabelEncoder


def prepare_model_data(df: pd.DataFrame):
    """
    Model için veriyi hazırlar.
    """

    df = create_features(df)

    # İlk lag değerlerini çıkar
    df = df.dropna().copy()

    # Kategorik sütunları encode et
    le_cikis = LabelEncoder()
    le_varis = LabelEncoder()

    df["CikisTM"] = le_cikis.fit_transform(df["Çıkış Transfer Merkezi"])
    df["VarisTM"] = le_varis.fit_transform(df["Varış Transfer Merkezi"])

    return df, le_cikis, le_varis