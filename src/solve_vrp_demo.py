"""
solve_vrp_demo.py
CVRP con autonomia (Q, T_max) sobre una ruta Amazon Last Mile usando OR-Tools,
con diagnostico de factibilidad, auto-ajuste de K y mapa Folium (real vs optimizado).

Supuestos de estructura (formato original del dataset ALMRRC):
  route_data[rid]["stops"][stop_id] = {lat, lng, type, ...}
  package_data[rid][stop_id][pkg_id]["dimensions"] = {depth_cm, height_cm, width_cm}
  travel_times[rid][a][b] = segundos
  actual_sequences[rid]["actual"][stop_id] = orden (0 = estacion)
"""
import json
import math
import sys
from pathlib import Path

import folium
from ortools.constraint_solver import pywrapcp, routing_enums_pb2

# ----------------------------- CONFIG ---------------------------------------
ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data_clean" / "sample_3_routes.json"
OUT = ROOT / "output"
ROUTE_ID = "RouteID_00337a3a-19c6-4821-9350-ad3cf0532047"

NUM_VEHICLES = 3          # K inicial
Q = 800_000               # cm3
T_MAX = 150 * 60          # s (solo conduccion, sin tiempo de servicio)
TIME_LIMIT_S = 15         # limite por intento de busqueda
AUTO_ADJUST = True        # si es infactible, sube K hasta K_MAX
K_MAX = 10
ALLOW_DROP = False        # True: permite descartar paradas con penalizacion (solo diagnostico)
DROP_PENALTY = 10_000_000

COLORS = ["red", "blue", "green", "purple", "orange", "darkred", "cadetblue",
          "darkgreen", "pink", "gray"]


# ----------------------------- DATOS ----------------------------------------
def stop_volume(pkgs):
    v = 0
    for p in (pkgs or {}).values():
        dm = (p or {}).get("dimensions") or {}
        try:
            v += dm["depth_cm"] * dm["height_cm"] * dm["width_cm"]
        except (KeyError, TypeError):
            pass  # dimension nula/NaN limpiada -> 0
    return int(round(v))


def load_route(route_id):
    with open(DATA, encoding="utf-8") as f:
        d = json.load(f)

    stops = d["route_data"][route_id]["stops"]
    depot = next(s for s, v in stops.items() if v.get("type") == "Station")
    drops = sorted(s for s, v in stops.items() if v.get("type") == "Dropoff")
    ids = [depot] + drops
    n = len(ids)

    tt = d["travel_times"][route_id]
    M, missing = [[0] * n for _ in range(n)], 0
    for i, a in enumerate(ids):
        for j, b in enumerate(ids):
            if i == j:
                continue
            x = (tt.get(a) or {}).get(b)
            if x is None:
                x = (tt.get(b) or {}).get(a)
            if x is None:
                missing += 1
                continue
            M[i][j] = int(round(x))
    if missing:
        raise ValueError(f"{missing} pares (i,j) sin tiempo en travel_times")

    pk = d["package_data"][route_id]
    vol = [0] + [stop_volume(pk.get(s)) for s in drops]
    coords = [(stops[s]["lat"], stops[s]["lng"]) for s in ids]

    seq = d["actual_sequences"][route_id]["actual"]
    id2idx = {s: i for i, s in enumerate(ids)}
    baseline = [id2idx[s] for s, _ in sorted(seq.items(), key=lambda kv: kv[1])
                if s in id2idx]
    if baseline[0] != 0:
        baseline = [0] + [x for x in baseline if x != 0]

    return ids, M, vol, coords, baseline


def route_time(M, r):
    return sum(M[a][b] for a, b in zip(r[:-1], r[1:]))


# --------------------------- DIAGNOSTICO ------------------------------------
def tsp_time(M, secs=10):
    """Tour de 1 vehiculo sin limites: referencia del tiempo total minimo aprox."""
    n = len(M)
    mgr = pywrapcp.RoutingIndexManager(n, 1, 0)
    r = pywrapcp.RoutingModel(mgr)
    cb = r.RegisterTransitCallback(lambda i, j: M[mgr.IndexToNode(i)][mgr.IndexToNode(j)])
    r.SetArcCostEvaluatorOfAllVehicles(cb)
    p = pywrapcp.DefaultRoutingSearchParameters()
    p.first_solution_strategy = routing_enums_pb2.FirstSolutionStrategy.PATH_CHEAPEST_ARC
    p.local_search_metaheuristic = routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH
    p.time_limit.seconds = secs
    sol = r.SolveWithParameters(p)
    return sol.ObjectiveValue() if sol else None


def diagnose(M, vol, Q, Tmax):
    n = len(M)
    rt = {i: M[0][i] + M[i][0] for i in range(1, n)}
    far = max(rt, key=rt.get)
    big = max(range(1, n), key=lambda i: vol[i])
    t_tsp = tsp_time(M)
    k_vol = math.ceil(sum(vol) / Q)
    k_time = math.ceil(t_tsp / Tmax) if t_tsp else 1
    k_sug = max(math.ceil(sum(vol) / (0.9 * Q)), math.ceil((t_tsp or 0) / (0.9 * Tmax)))

    print("=== DIAGNOSTICO ===")
    print(f"Paradas: {n - 1} | Volumen total: {sum(vol):,} cm3")
    print(f"Parada mas lejana (ida+vuelta): idx {far} -> {rt[far] / 60:.1f} min (T_max = {Tmax / 60:.0f})")
    print(f"Parada mas voluminosa: idx {big} -> {vol[big]:,} cm3 (Q = {Q:,})")
    print(f"Tour 1 vehiculo (heuristico, solo conduccion): {t_tsp / 60:.1f} min")
    print(f"K minimo por volumen: {k_vol} | por tiempo (estimado): {k_time} | K sugerido (90% holgura): {k_sug}")
    print(f"Llenado medio con K={NUM_VEHICLES}: {sum(vol) / (NUM_VEHICLES * Q):.0%} (>85% suele dar bin-packing duro)")

    ok = True
    if rt[far] > Tmax:
        print(f"[IMPOSIBLE] T_max < ida/vuelta a la parada {far}. Minimo: {math.ceil(rt[far] / 60)} min")
        ok = False
    if vol[big] > Q:
        print(f"[IMPOSIBLE] Q < volumen de la parada {big}. Minimo: {vol[big]:,} cm3")
        ok = False
    return ok, k_sug


# ------------------------------ SOLVER --------------------------------------
def solve(M, vol, K, Q, Tmax, time_limit, allow_drop=False):
    n = len(M)
    mgr = pywrapcp.RoutingIndexManager(n, K, 0)
    r = pywrapcp.RoutingModel(mgr)

    tcb = r.RegisterTransitCallback(lambda i, j: M[mgr.IndexToNode(i)][mgr.IndexToNode(j)])
    r.SetArcCostEvaluatorOfAllVehicles(tcb)

    dcb = r.RegisterUnaryTransitCallback(lambda i: vol[mgr.IndexToNode(i)])
    r.AddDimensionWithVehicleCapacity(dcb, 0, [Q] * K, True, "Cap")
    r.AddDimension(tcb, 0, Tmax, True, "Time")  # autonomia (solo conduccion)

    if allow_drop:
        for node in range(1, n):
            r.AddDisjunction([mgr.NodeToIndex(node)], DROP_PENALTY)

    FS = routing_enums_pb2.FirstSolutionStrategy
    sol = None
    for strat in (FS.PARALLEL_CHEAPEST_INSERTION, FS.PATH_CHEAPEST_ARC, FS.SAVINGS):
        p = pywrapcp.DefaultRoutingSearchParameters()
        p.first_solution_strategy = strat
        p.local_search_metaheuristic = routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH
        p.time_limit.seconds = time_limit
        sol = r.SolveWithParameters(p)
        if sol:
            break
    if not sol:
        return None, []

    routes, dropped = [], []
    for k in range(K):
        idx, rt = r.Start(k), [0]
        while not r.IsEnd(idx):
            idx = sol.Value(r.NextVar(idx))
            rt.append(mgr.IndexToNode(idx))
        if len(rt) > 2:
            routes.append(rt)
    if allow_drop:
        for node in range(1, n):
            i = mgr.NodeToIndex(node)
            if sol.Value(r.NextVar(i)) == i:
                dropped.append(node)
    return routes, dropped


# ------------------------------ MAPA ----------------------------------------
def build_map(ids, coords, routes, baseline, M, path):
    m = folium.Map(
        location=coords[0],
        zoom_start=13,
        tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Street_Map/MapServer/tile/{z}/{y}/{x}",
        attr="Esri",
    )

    g_real = folium.FeatureGroup(name=f"Real (baseline) - {route_time(M, baseline + [0]) / 60:.1f} min", show=False)
    folium.PolyLine([coords[i] for i in baseline + [0]], color="black", weight=3,
                    opacity=0.7, dash_array="6").add_to(g_real)
    g_real.add_to(m)

    for k, rt in enumerate(routes):
        c = COLORS[k % len(COLORS)]
        g = folium.FeatureGroup(name=f"Vehiculo {k + 1} - {len(rt) - 2} paradas - {route_time(M, rt) / 60:.1f} min")
        folium.PolyLine([coords[i] for i in rt], color=c, weight=4, opacity=0.85).add_to(g)
        for pos, i in enumerate(rt[1:-1], 1):
            folium.CircleMarker(coords[i], radius=4, color=c, fill=True, fill_opacity=0.9,
                                popup=f"V{k + 1} #{pos} | idx {i} | {ids[i]}").add_to(g)
        g.add_to(m)

    folium.Marker(coords[0], icon=folium.Icon(color="black", icon="home"),
                  popup="Deposito").add_to(m)
    folium.LayerControl(collapsed=False).add_to(m)
    path.parent.mkdir(parents=True, exist_ok=True)
    m.save(str(path))
    print(f"Mapa guardado: {path}")


# ------------------------------ MAIN ----------------------------------------
def main():
    ids, M, vol, coords, baseline = load_route(ROUTE_ID)

    ok, k_sug = diagnose(M, vol, Q, T_MAX)
    if not ok:
        sys.exit(1)

    K, routes, dropped = NUM_VEHICLES, None, []
    while True:
        print(f"\n>> Resolviendo con K={K} (Q={Q:,}, T_max={T_MAX / 60:.0f} min) ...")
        routes, dropped = solve(M, vol, K, Q, T_MAX, TIME_LIMIT_S, ALLOW_DROP)
        if routes or not AUTO_ADJUST or K >= K_MAX:
            break
        K += 1
    if not routes:
        print(f"Sin solucion con K<={K}. Aumenta T_max/Q o prueba ALLOW_DROP=True para ver que paradas fallan.")
        sys.exit(1)

    # ---- resultados ----
    total = sum(route_time(M, r) for r in routes)
    base_ret = route_time(M, baseline + [0])
    base_no_ret = route_time(M, baseline)
    print("\n=== RESULTADOS ===")
    for k, r in enumerate(routes, 1):
        v = sum(vol[i] for i in r)
        print(f"V{k}: {len(r) - 2:3d} paradas | {route_time(M, r) / 60:6.1f} min | {v:>9,} cm3 ({v / Q:.0%})")
    print(f"Vehiculos usados: {len(routes)} (K ofrecido = {K})")
    print(f"Tiempo total conduccion optimizado: {total / 60:.1f} min")
    print(f"Baseline real (con retorno al deposito): {base_ret / 60:.1f} min | sin retorno: {base_no_ret / 60:.1f} min")
    print(f"Makespan (vehiculo mas lento): {max(route_time(M, r) for r in routes) / 60:.1f} min")
    if dropped:
        print(f"[!] Paradas NO servidas: {dropped}")

    build_map(ids, coords, routes, baseline, M, OUT / f"map_{ROUTE_ID[-8:]}_K{K}.html")

    # guardado para comparar luego con el modelo exacto / sensibilidad
    with open(OUT / f"result_{ROUTE_ID[-8:]}_K{K}.json", "w", encoding="utf-8") as f:
        json.dump({"K": K, "Q": Q, "T_max": T_MAX, "total_s": total,
                   "baseline_s": base_ret, "routes": routes, "dropped": dropped}, f)


if __name__ == "__main__":
    main()