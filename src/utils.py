import pandas as pd


def create_future_dataframe(df):

    # Veri setindeki bütün hatlar
    routes = (
        df[
            [
                "Çıkış Transfer Merkezi",
                "Varış Transfer Merkezi",
            ]
        ]
        .drop_duplicates()
        .reset_index(drop=True)
    )

    future_dates = pd.date_range(
        "2026-05-11",
        "2026-05-17",
        freq="D",
    )

    rows = []

    for date in future_dates:

        for _, route in routes.iterrows():

            rows.append(
                {
                    "Tarih": date,
                    "Çıkış Transfer Merkezi": route[
                        "Çıkış Transfer Merkezi"
                    ],
                    "Varış Transfer Merkezi": route[
                        "Varış Transfer Merkezi"
                    ],
                }
            )

    future = pd.DataFrame(rows)

    return future