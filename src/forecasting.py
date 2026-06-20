import pandas as pd
import numpy as np
import lightgbm as lgb
from datetime import datetime, timedelta

from src.feature_engineering import prepare_model_data
from src.config import OUTPUT_DIR


FEATURES = [
    "CikisTM",
    "VarisTM",
    "Ay",
    "Gun",
    "Hafta",
    "HaftaGunu",
    "HaftaSonu",
    "Lag1",
    "Lag7",
    "Rolling7",
    "RollingStd7",
]

TARGET = "Toplam Desi"


def train_model(df, le_cikis=None, le_varis=None):
    """
    LightGBM modelini eğitir ve değerlendirir.
    """
    df, le_cikis, le_varis = prepare_model_data(df)
    
    # Validation split: 2026-01-01 ile 2026-04-30 eğitim, 2026-05-01 ile 2026-05-10 validasyon
    train_cutoff = pd.Timestamp("2026-05-01")
    val_cutoff = pd.Timestamp("2026-05-11")
    
    train_df = df[df["Tarih"] < train_cutoff].copy()
    val_df = df[(df["Tarih"] >= train_cutoff) & (df["Tarih"] < val_cutoff)].copy()
    
    X_train = train_df[FEATURES]
    y_train = train_df[TARGET]
    
    X_val = val_df[FEATURES]
    y_val = val_df[TARGET]

    model = lgb.LGBMRegressor(
        objective="regression",
        n_estimators=500,
        learning_rate=0.05,
        num_leaves=31,
        random_state=42,
        verbose=-1,
    )

    model.fit(X_train, y_train)

    print("✅ LightGBM modeli eğitildi.")
    
    # Evaluasyon
    if len(val_df) > 0:
        evaluate_model(model, X_val, y_val)
    
    # Feature importance
    print_feature_importance(model)

    return model, df, le_cikis, le_varis


def create_future_dataframe(train_df, le_cikis, le_varis):
    """
    2026-05-11 ile 2026-05-17 arasında tüm hatlar için future dataframe oluşturur.
    """
    train_df = train_df.copy()
    unique_routes = train_df[["Çıkış Transfer Merkezi", "Varış Transfer Merkezi"]].drop_duplicates()
    
    start_date = pd.Timestamp("2026-05-11")
    end_date = pd.Timestamp("2026-05-17")
    forecast_dates = pd.date_range(start=start_date, end=end_date, freq="D")
    
    future_data = []
    for _, route in unique_routes.iterrows():
        cikis = route["Çıkış Transfer Merkezi"]
        varis = route["Varış Transfer Merkezi"]
        
        for date in forecast_dates:
            future_data.append({
                "Tarih": date,
                "Çıkış Transfer Merkezi": cikis,
                "Varış Transfer Merkezi": varis,
            })
    
    future_df = pd.DataFrame(future_data)
    
    future_df["Ay"] = future_df["Tarih"].dt.month
    future_df["Gun"] = future_df["Tarih"].dt.day
    future_df["Hafta"] = future_df["Tarih"].dt.isocalendar().week.astype(int)
    future_df["HaftaGunu"] = future_df["Tarih"].dt.dayofweek
    future_df["HaftaSonu"] = (future_df["HaftaGunu"] >= 5).astype(int)
    
    future_df["Hat"] = future_df["Çıkış Transfer Merkezi"] + "_" + future_df["Varış Transfer Merkezi"]
    
    future_df["CikisTM"] = le_cikis.transform(future_df["Çıkış Transfer Merkezi"])
    future_df["VarisTM"] = le_varis.transform(future_df["Varış Transfer Merkezi"])
    
    future_df["Lag1"] = np.nan
    future_df["Lag7"] = np.nan
    future_df["Rolling7"] = np.nan
    future_df["RollingStd7"] = np.nan
    future_df["Toplam Desi"] = np.nan
    
    return future_df.sort_values(["Hat", "Tarih"]).reset_index(drop=True)


def recursive_forecast(model, train_df, le_cikis, le_varis):
    """
    2026-05-11'den 2026-05-17'ye kadar true recursive tahmin yapar.
    Her gün için tahmin yapılır ve sonraki günün Lag özelliklerine kulllanılır.
    """
    # Eğitim verisi ve future verisi hazırla
    df, _, _ = prepare_model_data(train_df)
    future_df = create_future_dataframe(train_df, le_cikis, le_varis)
    
    # Eğitim ve future verisini birleştir
    combined_df = pd.concat(
        [df[["Tarih", "Hat", "Toplam Desi", "CikisTM", "VarisTM", 
             "Ay", "Gun", "Hafta", "HaftaGunu", "HaftaSonu",
             "Lag1", "Lag7", "Rolling7", "RollingStd7",
             "Çıkış Transfer Merkezi", "Varış Transfer Merkezi"]], 
         future_df],
        ignore_index=True
    )
    
    combined_df = combined_df.sort_values(["Hat", "Tarih"]).reset_index(drop=True)
    
    # Tahmin tarihleri
    forecast_dates = pd.date_range("2026-05-11", "2026-05-17", freq="D")
    
    predictions_list = []
    
    # Her gün için tahmin yap
    for forecast_date in forecast_dates:
        # Bu gün tahmin edilecek satırları bul
        date_mask = combined_df["Tarih"] == forecast_date
        date_indices = combined_df[date_mask].index.tolist()
        
        # Her hat için özellikleri güncelle
        for idx in date_indices:
            hat = combined_df.loc[idx, "Hat"]
            
            # Hat için tüm satırları ve indexleri bul
            hat_mask = combined_df["Hat"] == hat
            hat_indices = combined_df[hat_mask].index.tolist()
            
            # Şu anki satırın hat içindeki konumu
            current_position = hat_indices.index(idx)
            
            # Lag1: Önceki günün değeri
            if current_position >= 1:
                prev_idx = hat_indices[current_position - 1]
                lag1_val = combined_df.loc[prev_idx, "Toplam Desi"]
                if pd.notna(lag1_val):
                    combined_df.loc[idx, "Lag1"] = lag1_val
                else:
                    combined_df.loc[idx, "Lag1"] = 0
            else:
                combined_df.loc[idx, "Lag1"] = 0
            
            # Lag7: 7 gün öncesi değeri
            if current_position >= 7:
                prev7_idx = hat_indices[current_position - 7]
                lag7_val = combined_df.loc[prev7_idx, "Toplam Desi"]
                if pd.notna(lag7_val):
                    combined_df.loc[idx, "Lag7"] = lag7_val
                else:
                    combined_df.loc[idx, "Lag7"] = 0
            else:
                combined_df.loc[idx, "Lag7"] = 0
            
            # Rolling7 ve RollingStd7: Önceki 7 günün ortalaması
            if current_position >= 7:
                rolling_indices = hat_indices[current_position - 7:current_position]
                rolling_vals = combined_df.loc[rolling_indices, "Toplam Desi"].dropna()
                
                if len(rolling_vals) > 0:
                    combined_df.loc[idx, "Rolling7"] = rolling_vals.mean()
                    combined_df.loc[idx, "RollingStd7"] = rolling_vals.std()
                else:
                    combined_df.loc[idx, "Rolling7"] = 0
                    combined_df.loc[idx, "RollingStd7"] = 0
            else:
                combined_df.loc[idx, "Rolling7"] = 0
                combined_df.loc[idx, "RollingStd7"] = 0
        
        # Tahmin yap
        X_pred = combined_df.loc[date_indices, FEATURES].fillna(0)
        predictions = model.predict(X_pred)
        
        # Tahminleri kaydet (negatif değerleri 0'a ayarla)
        combined_df.loc[date_indices, "Toplam Desi"] = np.maximum(predictions, 0)
        
        # Tahminleri sonuç listesine ekle
        for idx, pred_val in zip(date_indices, predictions):
            predictions_list.append({
                "Tarih": combined_df.loc[idx, "Tarih"],
                "Çıkış Transfer Merkezi": combined_df.loc[idx, "Çıkış Transfer Merkezi"],
                "Varış Transfer Merkezi": combined_df.loc[idx, "Varış Transfer Merkezi"],
                "Tahmin": max(0, pred_val),
            })
    
    predictions_df = pd.DataFrame(predictions_list)
    
    return predictions_df


def save_predictions(predictions_df):
    """
    Tahminleri Excel dosyasına kaydeder.
    """
    output_file = OUTPUT_DIR / "Tahminlenen_Talep.xlsx"
    
    output_df = predictions_df.copy()
    output_df = output_df.sort_values(["Tarih", "Çıkış Transfer Merkezi", "Varış Transfer Merkezi"])
    
    output_df.to_excel(output_file, index=False, sheet_name="Tahminler")
    
    print(f"✅ Tahminler {output_file} dosyasına kaydedildi.")


def evaluate_model(model, X_val, y_val):

    y_pred = model.predict(X_val)

    rmse = np.sqrt(np.mean((y_val - y_pred) ** 2))

    # Çok küçük talepler MAPE'yi bozuyor
    mask = y_val >= 100

    if mask.sum() > 0:
        mape = (
            np.mean(
                np.abs(
                    (y_val[mask] - y_pred[mask])
                    / y_val[mask]
                )
            )
            * 100
        )
    else:
        mape = np.nan

    print("\n========== MODEL PERFORMANSI ==========")
    print(f"RMSE : {rmse:.2f}")
    print(f"MAPE : {mape:.2f}%")
    print("=======================================")


def print_feature_importance(model):
    """
    Model feature importance değerlerini yazdırır.
    """
    importance = model.feature_importances_
    feature_names = FEATURES
    
    # Feature importance'ı sıralanmış şekilde yazdır
    feature_importance_df = pd.DataFrame({
        "Özellik": feature_names,
        "Önem": importance
    }).sort_values("Önem", ascending=False)
    
    print(f"\n🎯 Feature Importance:")
    for idx, row in feature_importance_df.iterrows():
        print(f"   {row['Özellik']}: {row['Önem']:.4f}")