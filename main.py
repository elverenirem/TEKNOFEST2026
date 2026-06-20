import pandas as pd

from src.config import (
    DESI_FILE,
    KIRALIK_FILE,
    ARAC_FILE,
    KOORDINAT_FILE,
)

from src.forecasting import (
    train_model,
    recursive_forecast,
    save_predictions,
)

from src.optimization import optimize


def main():

    print("📂 Veriler okunuyor...")

    demand_df = pd.read_excel(DESI_FILE)
    rental_df = pd.read_excel(KIRALIK_FILE)
    vehicle_df = pd.read_excel(ARAC_FILE)
    coordinates_df = pd.read_excel(KOORDINAT_FILE)

    print("🤖 Model eğitiliyor...")

    model, train_df, le_cikis, le_varis = train_model(demand_df)

    print("✅ Model hazır.")

    print("📈 Talep tahmini yapılıyor...")

    predictions_df = recursive_forecast(
        model,
        train_df,
        le_cikis,
        le_varis,
    )

    save_predictions(predictions_df)

    print("🚚 Optimizasyon başlıyor...")

    result = optimize(
        predictions_df,
        rental_df,
        vehicle_df,
        coordinates_df,
    )

    print("\n==============================")
    print("✅ PROJE TAMAMLANDI")
    print("==============================")

    print(f"Toplam Maliyet : {result['TotalCost']:,.2f} TL")


if __name__ == "__main__":
    main()