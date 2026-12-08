import json
from pathlib import Path

DATA_PATH = Path("data_clean/sample_3_routes.json")

def main():
    with open(DATA_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)

    for route_id, r_info in data["route_data"].items():
        stops = r_info["stops"]
        pkgs = data["package_data"][route_id]
        times = data["travel_times"][route_id]
        actual_seq_dict = data["actual_sequences"][route_id]["actual"]

        # 1. Identificar el depósito ("Station") y las paradas de entrega ("Dropoff")
        depot = [s for s, info in stops.items() if info["type"] == "Station"][0]
        dropoffs = [s for s, info in stops.items() if info["type"] == "Dropoff"]

        # 2. Calcular volumen total de paquetes (en cm3) y número de paquetes
        total_packages = 0
        total_volume = 0.0
        for stop_id, stop_pkgs in pkgs.items():
            for pkg_id, p_info in stop_pkgs.items():
                total_packages += 1
                dims = p_info["dimensions"]
                total_volume += dims["depth_cm"] * dims["height_cm"] * dims["width_cm"]

        # 3. Ordenar las paradas según la secuencia real que hizo el repartidor
        ordered_stops = sorted(actual_seq_dict.keys(), key=lambda s: actual_seq_dict[s])

        # 4. Calcular tiempo total de conducción de la ruta original (ida + vuelta al depósito)
        total_travel_sec = 0.0
        for i in range(len(ordered_stops) - 1):
            u, v = ordered_stops[i], ordered_stops[i + 1]
            total_travel_sec += times[u][v]
        # Sumamos la vuelta al depósito desde la última parada
        total_travel_sec += times[ordered_stops[-1]][depot]

        capacity = r_info["executor_capacity_cm3"]
        fill_pct = (total_volume / capacity) * 100 if capacity else 0

        print("=" * 60)
        print(f"Ruta: {route_id} | Estación: {r_info['station_code']}")
        print(f"  - Depósito (nodo 0): {depot}")
        print(f"  - Paradas de entrega: {len(dropoffs)} | Paquetes totales: {total_packages}")
        print(f"  - Capacidad furgoneta original: {capacity:,.0f} cm³")
        print(f"  - Volumen total paquetes:       {total_volume:,.0f} cm³ ({fill_pct:.1f}% de la furgoneta)")
        print(f"  - Tiempo conducción original:   {total_travel_sec / 60:.1f} min ({total_travel_sec / 3600:.2f} h)")

if __name__ == "__main__":
    main()