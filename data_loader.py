# data_loader.py
# Càrrega i preprocessat de les dades d'Amazon Last Mile Routing Research Challenge.
# Aquí també hi ha les 3 funcions bàsiques de temps que fan servir tots els altres fitxers.

import json
import os

CARPETA_DADES = "./data_raw"
FITXER_CACHE = "cache_ruta.json"


def llegeix_json(fitxer):
    with open(fitxer, "r") as f:
        return json.load(f)


# ----------------------------------------------------------------------
# Funcions de temps (una ruta és una llista de clients, SENSE el dipòsit 0)
# ----------------------------------------------------------------------
def arribades_ruta(ruta, t, s):
    """Retorna els instants d'arribada T_i de cada client, en ordre de visita.
    Segueix la propagació de l'Ec. (7): T_j = T_i + s_i + t_ij (amb T_0 = 0 i s_0 = 0)."""
    T_llista = []
    anterior = 0
    temps = 0
    for i in ruta:
        temps = temps + s[anterior] + t[anterior][i]
        T_llista.append(temps)
        anterior = i
    return T_llista


def durada_ruta(ruta, t, s):
    """Temps fins al retorn al dipòsit (és el que limita l'Ec. (8) amb T_max)."""
    if len(ruta) == 0:
        return 0
    T_llista = arribades_ruta(ruta, t, s)
    ultim = ruta[-1]
    return T_llista[-1] + s[ultim] + t[ultim][0]


def conduccio_ruta(ruta, t):
    """Suma dels t_ij dels arcs recorreguts (dipòsit -> clients -> dipòsit)."""
    if len(ruta) == 0:
        return 0
    cami = [0] + ruta + [0]
    return sum(t[cami[p]][cami[p + 1]] for p in range(len(cami) - 1))


# ----------------------------------------------------------------------
# Càrrega de la ruta real (amb caché)
# ----------------------------------------------------------------------
def carrega_ruta(min_parades=100, route_id=None, carpeta=CARPETA_DADES, fitxer_cache=FITXER_CACHE):
    """Retorna un diccionari 'dades' amb la ruta seleccionada.
    La primera vegada llegeix els JSON grans i guarda el resultat a cache_ruta.json;
    les vegades següents només llegeix aquest fitxer petit."""

    # 1) Intentem usar la caché
    if os.path.exists(fitxer_cache):
        dades = llegeix_json(fitxer_cache)
        n_clients = len(dades["ids"]) - 1
        if n_clients > min_parades and (route_id is None or dades["route_id"] == route_id):
            print(f"Ruta carregada de la caché ({fitxer_cache}): {dades['route_id']}, {n_clients} clients")
            return dades

    # 2) Lectura dels JSON grans
    print("Llegint els JSON d'Amazon (només passa la primera vegada)...")
    rutes = llegeix_json(f"{carpeta}/model_apply_inputs/eval_route_data.json")
    seqs = llegeix_json(f"{carpeta}/model_score_inputs/eval_actual_sequences.json")

    # Triem la primera ruta amb més de 'min_parades' clients (o la indicada)
    if route_id is None:
        for rid, info in rutes.items():
            if rid in seqs and len(info["stops"]) - 1 > min_parades:
                route_id = rid
                break
    if route_id is None:
        raise ValueError("No s'ha trobat cap ruta amb prou parades")

    paquets = llegeix_json(f"{carpeta}/model_apply_inputs/eval_package_data.json")[route_id]
    temps_viatge = llegeix_json(f"{carpeta}/model_apply_inputs/eval_travel_times.json")[route_id]
    parades = rutes[route_id]["stops"]

    # Dipòsit = parada de tipus "Station" (index 0); la resta són els clients C
    id_diposit = [sid for sid, p in parades.items() if p["type"] == "Station"][0]
    ids = [id_diposit] + [sid for sid, p in parades.items() if sid != id_diposit]
    index = {sid: i for i, sid in enumerate(ids)}

    lat = [parades[sid]["lat"] for sid in ids]
    lng = [parades[sid]["lng"] for sid in ids]

    # q[i] = volum total (cm3) i s[i] = temps de servei total (s) de la parada i
    q = []
    s = []
    for sid in ids:
        volum = 0
        servei = 0
        for paquet in paquets.get(sid, {}).values():
            d = paquet["dimensions"]
            volum += max(d["depth_cm"], 0) * max(d["height_cm"], 0) * max(d["width_cm"], 0)
            servei += paquet["planned_service_time_seconds"]
        q.append(volum)
        s.append(servei)
    q[0] = 0  # q_0 = 0
    s[0] = 0  # s_0 = 0

    # Matriu de temps t[i][j] (en segons). Forcem t_ij > 0 com demana el model.
    t = [[0.0 if a == b else max(temps_viatge[a][b], 1.0) for b in ids] for a in ids]

    # Seqüència real de la furgoneta d'Amazon (baseline), sense el dipòsit
    ordre = seqs[route_id]["actual"]
    seq_baseline = [index[sid] for sid in sorted(ordre, key=ordre.get) if sid != id_diposit]

    dades = {
        "route_id": route_id,
        "ids": ids,
        "lat": lat,
        "lng": lng,
        "t": t,
        "s": s,
        "q": q,
        "capacitat_van": rutes[route_id]["executor_capacity_cm3"],
        "seq_baseline": seq_baseline,
    }

    with open(fitxer_cache, "w") as f:
        json.dump(dades, f)
    print(f"Ruta {route_id} guardada a {fitxer_cache} ({len(ids) - 1} clients)")
    return dades


# ----------------------------------------------------------------------
# Baseline: la ruta real d'una única furgoneta
# ----------------------------------------------------------------------
def metriques_baseline(dades):
    t, s, q = dades["t"], dades["s"], dades["q"]
    ruta = dades["seq_baseline"]
    T_llista = arribades_ruta(ruta, t, s)
    return {
        "T_mitja": sum(T_llista) / len(T_llista),
        "makespan": max(T_llista),
        "conduccio_total": conduccio_ruta(ruta, t),
        "durada": durada_ruta(ruta, t, s),
        "ocupacio": sum(q) / dades["capacitat_van"],
    }


# ----------------------------------------------------------------------
# Subinstàncies petites per validar el MILP
# ----------------------------------------------------------------------
def extreu_subinstancia(dades, n=12, inici=0):
    """Agafa n parades CONSECUTIVES de la ruta real (a partir de la posició 'inici')
    i construeix una instància petita amb el dipòsit com a node 0."""
    seleccio = dades["seq_baseline"][inici:inici + n]
    idx = [0] + seleccio
    return {
        "route_id": dades["route_id"],
        "ids": [dades["ids"][i] for i in idx],
        "lat": [dades["lat"][i] for i in idx],
        "lng": [dades["lng"][i] for i in idx],
        "t": [[dades["t"][i][j] for j in idx] for i in idx],
        "s": [dades["s"][i] for i in idx],
        "q": [dades["q"][i] for i in idx],
        "capacitat_van": dades["capacitat_van"],
        "seq_baseline": list(range(1, len(idx))),  # l'ordre real és 1, 2, ..., n
    }
