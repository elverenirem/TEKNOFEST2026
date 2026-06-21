import math
from typing import Dict, Tuple, List, Any

import pandas as pd
import pulp

from src.config import OUTPUT_DIR


def haversine(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """
    Haversine formülü kullanarak iki nokta arasındaki mesafeyi hesaplar.
    
    Parameters
    ----------
    lat1 : float
        Başlangıç noktası enlemi
    lon1 : float
        Başlangıç noktası boylamı
    lat2 : float
        Hedef noktası enlemi
    lon2 : float
        Hedef noktası boylamı
    
    Returns
    -------
    float
        Mesafe (km)
    """
    R = 6371

    lat1 = math.radians(lat1)
    lon1 = math.radians(lon1)
    lat2 = math.radians(lat2)
    lon2 = math.radians(lon2)

    dlat = lat2 - lat1
    dlon = lon2 - lon1

    a = (
        math.sin(dlat / 2) ** 2
        + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2) ** 2
    )

    c = 2 * math.asin(math.sqrt(a))

    return R * c


def calculate_distance(
    origin: str, destination: str, coordinates: pd.DataFrame
) -> float:
    """
    İki transfer merkezi arasındaki mesafeyi hesaplar.
    
    Parameters
    ----------
    origin : str
        Başlangıç transfer merkezi adı
    destination : str
        Hedef transfer merkezi adı
    coordinates : pd.DataFrame
        Transfer merkezi koordinatları
    
    Returns
    -------
    float
        Mesafe (km)
    """
    p1 = coordinates[coordinates["Transfer Merkezi"] == origin].iloc[0]
    p2 = coordinates[coordinates["Transfer Merkezi"] == destination].iloc[0]

    return haversine(p1["Enlem"], p1["Boylam"], p2["Enlem"], p2["Boylam"])


def create_vehicle_dict(vehicle_df: pd.DataFrame) -> Dict[str, Dict[str, float]]:
    """
    Araç veri çerçevesini sözlüğe dönüştürür.
    
    Parameters
    ----------
    vehicle_df : pd.DataFrame
        Araç verileri
    
    Returns
    -------
    Dict[str, Dict[str, float]]
        Araç adı başına araç özellikleri
    """
    vehicles = {}

    for _, row in vehicle_df.iterrows():
        vehicles[row["Araç Adı"]] = {
            "capacity": row["Kapasite (desi)"],
            "rental_fixed": row["Kiralık Araç Günlük Kira (TL)"],
            "rental_km": row["Kiralık Araç Kilometre Başına Maliyet (TL)"],
            "spot_fixed": row["Spot Araç Sabit Günlük Maliyet (TL)"],
            "spot_km": row["Spot Kilometre Başına Maliyet (TL)"],
        }

    return vehicles


def apply_rental_vehicles(
    prediction_df: pd.DataFrame,
    rental_df: pd.DataFrame,
    vehicle_df: pd.DataFrame,
    coordinates_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Kiralık araçları talebe göre yerleştirir ve kalan talep hesaplar.
    
    Parameters
    ----------
    prediction_df : pd.DataFrame
        Tahmin edilen talep
    rental_df : pd.DataFrame
        Kiralık araç planı
    vehicle_df : pd.DataFrame
        Araç özellikleri
    coordinates_df : pd.DataFrame
        Transfer merkezi koordinatları
    
    Returns
    -------
    pd.DataFrame
        Kiralık araç sonuçları ve kalan talep
    """
    vehicles = create_vehicle_dict(vehicle_df)

    result = []

    for _, demand in prediction_df.iterrows():
        origin = demand["Çıkış Transfer Merkezi"]
        dest = demand["Varış Transfer Merkezi"]
        
        rentals = rental_df[
            (rental_df["Çıkış Transfer Merkezi"] == origin)
            & (rental_df["Varış Transfer Merkezi"] == dest)
        ]

        rental_capacity = 0
        rental_cost = 0
        rental_detail = []
        
        # Mesafe hesapla
        distance = calculate_distance(origin, dest, coordinates_df)

        for _, r in rentals.iterrows():
            info = vehicles[r["Araç Türü"]]
            cap = info["capacity"] * r["Araç sayısı"]
            rental_capacity += cap
            
            # Kiralık maliyet = Sabit günlük kira + Mesafe × km başına maliyet
            daily_rental_cost = (
                info["rental_fixed"] + info["rental_km"] * distance
            ) * r["Araç sayısı"]
            rental_cost += daily_rental_cost
            rental_detail.append({"vehicle": r["Araç Türü"], "count": r["Araç sayısı"]})

        remaining = max(0, demand["Tahmin"] - rental_capacity)

        result.append(
            {
                "Tarih": demand["Tarih"],
                "Çıkış Transfer Merkezi": origin,
                "Varış Transfer Merkezi": dest,
                "Demand": demand["Tahmin"],
                "Distance": distance,
                "RentalCapacity": rental_capacity,
                "Remaining": remaining,
                "RentalCost": rental_cost,
                "RentalVehicles": rental_detail,
            }
        )

    return pd.DataFrame(result)


def optimize_spot_vehicles(
    rental_result: pd.DataFrame,
    vehicle_df: pd.DataFrame,
    coordinates_df: pd.DataFrame,
) -> Tuple[pd.DataFrame, float]:
    """
    Spot araçlar için optimum atamayı PuLP ile çözer.
    
    Parameters
    ----------
    rental_result : pd.DataFrame
        Kiralık araç sonuçları
    vehicle_df : pd.DataFrame
        Araç özellikleri
    coordinates_df : pd.DataFrame
        Transfer merkezi koordinatları
    
    Returns
    -------
    Tuple[pd.DataFrame, float]
        Spot araç atama planı ve toplam maliyet
    """
    vehicles = create_vehicle_dict(vehicle_df)
    vehicle_names = list(vehicles.keys())

    # Kalan talebi olan rotaları filtrele
    remaining_demand = rental_result[rental_result["Remaining"] > 0].copy()
    
    if len(remaining_demand) == 0:
        empty_df = pd.DataFrame(columns=[
            "Tarih", "Çıkış Transfer Merkezi", "Varış Transfer Merkezi",
            "SpotCapacity", "SpotCost", "SpotVehicles"
        ])
        return empty_df, 0.0

    # Benzersiz rotaları bul (sadece kalan talep olan)
    routes = remaining_demand[
        ["Tarih", "Çıkış Transfer Merkezi", "Varış Transfer Merkezi", "Distance", "Remaining"]
    ].values.tolist()

    # Optimizasyon problemi
    prob = pulp.LpProblem("Spot_Vehicle_Optimization", pulp.LpMinimize)

    # Karar değişkenleri: Her rota ve araç için atanan araç sayısı
    assignments = {}
    for idx, route in enumerate(routes):
        for vehicle in vehicle_names:
            var_name = f"assign_{idx}_{vehicle}"
            assignments[var_name] = pulp.LpVariable(var_name, lowBound=0, cat="Integer")

    # Amaç fonksiyonu: Maliyet minimize
    cost_expr = 0
    for idx, route in enumerate(routes):
        distance = route[3]
        
        for vehicle in vehicle_names:
            var_name = f"assign_{idx}_{vehicle}"
            vehicle_info = vehicles[vehicle]

            # Günlük sabit maliyet + km maliyet (spot)
            daily_cost = vehicle_info["spot_fixed"] + vehicle_info["spot_km"] * distance
            cost_expr += assignments[var_name] * daily_cost

    prob += cost_expr

    # Kısıtlar: Kalan talep karşılanmalı ve 10% minimum fill kuralı
    for idx, route in enumerate(routes):
        remaining = route[4]
        min_vehicle_capacity = min(vehicles[v]["capacity"] for v in vehicle_names)

        capacity_expr = 0
        for vehicle in vehicle_names:
            var_name = f"assign_{idx}_{vehicle}"
            vehicle_capacity = vehicles[vehicle]["capacity"]
            capacity_expr += assignments[var_name] * vehicle_capacity

        # Kalan talep karşılanmalı
        prob += capacity_expr >= remaining

        # 10% minimum fill kuralı: Eğer araç kullanılırsa, load factor >= %10
        # count * capacity <= 10 * remaining (ensures minimum load)
        for vehicle in vehicle_names:
            var_name = f"assign_{idx}_{vehicle}"
            vehicle_capacity = vehicles[vehicle]["capacity"]
            
            # Eğer remaining >= 0.1 * capacity ise, bu araç kullanılabilir
            # count <= 10 * remaining / capacity (ensures >= 10% utilization if used)
            if remaining >= 0.1 * vehicle_capacity:
                prob += assignments[var_name] <= (10.0 * remaining) / vehicle_capacity

    # Çöz
    prob.solve(pulp.PULP_CBC_CMD(msg=0))
    status = pulp.LpStatus[prob.status]

    print(f"Solver Status : {status}")

    if status != "Optimal":
        print("Uyarı: Optimal çözüm bulunamadı.")    

    # Sonuçları topla
    result = []
    total_spot_cost = 0.0

    for idx, route in enumerate(routes):
        tarih = route[0]
        origin = route[1]
        dest = route[2]
        distance = route[3]
        
        spot_vehicles = []
        spot_capacity = 0
        spot_cost = 0.0

        for vehicle in vehicle_names:
            var_name = f"assign_{idx}_{vehicle}"
            count = int(assignments[var_name].varValue or 0)

            if count > 0:
                vehicle_info = vehicles[vehicle]
                daily_cost = vehicle_info["spot_fixed"] + vehicle_info["spot_km"] * distance

                spot_vehicles.append({"vehicle": vehicle, "count": count})
                spot_capacity += count * vehicle_info["capacity"]
                spot_cost += count * daily_cost

        total_spot_cost += spot_cost

        result.append(
            {
                "Tarih": tarih,
                "Çıkış Transfer Merkezi": origin,
                "Varış Transfer Merkezi": dest,
                "SpotCapacity": spot_capacity,
                "SpotCost": spot_cost,
                "SpotVehicles": spot_vehicles,
            }
        )

    return pd.DataFrame(result), total_spot_cost


def calculate_total_cost(
    rental_result_df: pd.DataFrame, total_spot_cost: float
) -> float:
    """
    Toplam maliyeti hesaplar ve yazdırır.
    
    Parameters
    ----------
    rental_result_df : pd.DataFrame
        Kiralık araç sonuçları
    total_spot_cost : float
        Spot araç toplam maliyet
    
    Returns
    -------
    float
        Toplam maliyet (TL)
    """
    rental_cost = rental_result_df["RentalCost"].sum()
    total_cost = rental_cost + total_spot_cost

    print("\n========== MALİYET ==========")
    print(f"Kiralık Araç : {rental_cost:,.2f} TL")
    print(f"Spot Araç    : {total_spot_cost:,.2f} TL")
    print("-----------------------------")
    print(f"TOPLAM       : {total_cost:,.2f} TL")
    print("=" * 28)

    return total_cost


def save_plan(
    rental_result_df: pd.DataFrame, spot_result_df: pd.DataFrame
) -> None:
    """
    Araç planını Excel dosyasına kaydeder.
    
    Parameters
    ----------
    rental_result_df : pd.DataFrame
        Kiralık araç planı
    spot_result_df : pd.DataFrame
        Spot araç planı
    """
    if len(spot_result_df) == 0:
        # Spot araçları olmayan durum
        output = rental_result_df[[
            "Tarih", "Çıkış Transfer Merkezi", "Varış Transfer Merkezi",
            "Demand", "Distance", "RentalCapacity", "Remaining", 
            "RentalCost", "RentalVehicles"
        ]].copy()
        output["SpotCapacity"] = 0
        output["SpotCost"] = 0.0
        output["SpotVehicles"] = None
    else:
        output = rental_result_df[[
            "Tarih", "Çıkış Transfer Merkezi", "Varış Transfer Merkezi",
            "Demand", "Distance", "RentalCapacity", "Remaining", 
            "RentalCost", "RentalVehicles"
        ]].merge(
            spot_result_df[[
                "Tarih", "Çıkış Transfer Merkezi", "Varış Transfer Merkezi",
                "SpotCapacity", "SpotCost", "SpotVehicles"
            ]],
            on=["Tarih", "Çıkış Transfer Merkezi", "Varış Transfer Merkezi"],
            how="left",
        )
        output["SpotCapacity"] = output["SpotCapacity"].fillna(0)
        output["SpotCost"] = output["SpotCost"].fillna(0.0)
        output["SpotVehicles"] = output["SpotVehicles"].fillna(None)

    output = output.sort_values(
        ["Tarih", "Çıkış Transfer Merkezi", "Varış Transfer Merkezi"]
    )

    output.to_excel(OUTPUT_DIR / "Arac_Planlama.xlsx", index=False)

    print("✅ Arac_Planlama.xlsx oluşturuldu.")


def optimize(
    prediction_df: pd.DataFrame,
    rental_df: pd.DataFrame,
    vehicle_df: pd.DataFrame,
    coordinates_df: pd.DataFrame,
) -> Dict[str, Any]:
    """
    Tahminlenen talep için optimum araç atama planını oluşturur.
    
    Parameters
    ----------
    prediction_df : pd.DataFrame
        Tahmin edilen talep (forecasting.py çıktısı)
    rental_df : pd.DataFrame
        Kiralık araç planı
    vehicle_df : pd.DataFrame
        Araç özellikleri
    coordinates_df : pd.DataFrame
        Transfer merkezi koordinatları
    
    Returns
    -------
    Dict[str, Any]
        Optimizasyon sonuçları
    """
    print("🚚 Kiralık araçlar yerleştiriliyor...")
    rental_result = apply_rental_vehicles(
        prediction_df, rental_df, vehicle_df, coordinates_df
    )

    print("🚛 Spot optimizasyonu çalışıyor...")
    spot_result, total_spot_cost = optimize_spot_vehicles(
        rental_result, vehicle_df, coordinates_df
    )

    print("💰 Maliyet hesaplanıyor...")
    total_cost = calculate_total_cost(rental_result, total_spot_cost)

    print("📁 Plan kaydediliyor...")
    save_plan(rental_result, spot_result)

    return {
        "RentalPlan": rental_result,
        "SpotPlan": spot_result,
        "TotalCost": total_cost,
    }