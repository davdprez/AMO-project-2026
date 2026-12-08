# heuristic.py
# Heurística "Cluster-First, Route-Second" per a rutes completes (>100 parades).
#   Fase 1: agrupar els clients en K zones (K-Means) respectant la capacitat Q.
#   Fase 2: ordenar cada zona amb Nearest Neighbor + 2-opt, minimitzant sum(T_i).

import time
import numpy as np
from sklearn.cluster import KMeans

from data_loader import arribades_ruta, durada_ruta


# ----------------------------------------------------------------------
# Fase 1: agrupació en zones
# ----------------------------------------------------------------------
def agrupa_en_zones(lat, lng, q, K, Q):
    n = len(q) - 1
    C = range(1, n + 1)

    # K-Means geogràfic (latitud, longitud)
    punts = np.array([[lat[i], lng[i]] for i in C])
    km = KMeans(n_clusters=K, n_init=10, random_state=0).fit(punts)
    zones = [[] for _ in range(K)]
    for pos, i in enumerate(C):
        zones[km.labels_[pos]].append(i)
    centres = km.cluster_centers_

    def distancia_a_centre(i, k):
        return (lat[i] - centres[k][0]) ** 2 + (lng[i] - centres[k][1]) ** 2

    # Reassignació simple: mentre una zona superi Q, movem un client a la zona veïna més propera
    while True:
        carregues = [sum(q[i] for i in z) for z in zones]
        sobrecarregades = [k for k in range(K) if carregues[k] > Q]
        if len(sobrecarregades) == 0:
            return zones

        k0 = max(sobrecarregades, key=lambda k: carregues[k])
        millor = None   # (distància, client, zona destí)
        for i in zones[k0]:
            if q[i] <= 0:
                continue
            for k2 in range(K):
                if k2 != k0 and carregues[k2] + q[i] <= Q:
                    d = distancia_a_centre(i, k2)
                    if millor is None or d < millor[0]:
                        millor = (d, i, k2)

        if millor is None:
            return agrupa_per_volum(q, K, Q)   # pla B si no es pot moure res

        _, i, k2 = millor
        zones[k0].remove(i)
        zones[k2].append(i)


def agrupa_per_volum(q, K, Q):
    """Pla B: repartiment voraç per volum (el client més gran a la zona més buida)."""
    zones = [[] for _ in range(K)]
    carregues = [0] * K
    for i in sorted(range(1, len(q)), key=lambda i: -q[i]):
        k = min(range(K), key=lambda k: carregues[k])
        if carregues[k] + q[i] > Q:
            raise ValueError("No es pot repartir la demanda: Q massa petita")
        zones[k].append(i)
        carregues[k] += q[i]
    return zones


# ----------------------------------------------------------------------
# Fase 2: ordenació de cada zona
# ----------------------------------------------------------------------
def nearest_neighbor(zona, t):
    """Constructiu voraç: des del dipòsit, anem sempre al client pendent més proper."""
    pendents = list(zona)
    ruta = []
    actual = 0
    while len(pendents) > 0:
        seguent = min(pendents, key=lambda j: t[actual][j])
        ruta.append(seguent)
        pendents.remove(seguent)
        actual = seguent
    return ruta


def latencia_i_durada(ruta, t, s):
    """Retorna (sum T_i de la ruta, durada fins al retorn al dipòsit)."""
    T_llista = arribades_ruta(ruta, t, s)
    ultim = ruta[-1]
    return sum(T_llista), T_llista[-1] + s[ultim] + t[ultim][0]


def millora_2opt(ruta, t, s, T_max):
    """2-opt: invertim un tram de la ruta si baixa sum(T_i) i es compleix T_max (Ec. 8)."""
    if len(ruta) < 3:
        return ruta
    millor = ruta[:]
    cost, _ = latencia_i_durada(millor, t, s)
    hi_ha_millora = True
    while hi_ha_millora:
        hi_ha_millora = False
        for a in range(len(millor) - 1):
            for b in range(a + 1, len(millor)):
                nova = millor[:a] + millor[a:b + 1][::-1] + millor[b + 1:]
                cost_nou, durada_nova = latencia_i_durada(nova, t, s)
                if durada_nova <= T_max and cost_nou < cost - 1e-9:
                    millor = nova
                    cost = cost_nou
                    hi_ha_millora = True
    return millor


# ----------------------------------------------------------------------
# Verificació de la solució
# ----------------------------------------------------------------------
def verifica_solucio(rutes, t, s, q, Q, T_max):
    n = len(t) - 1
    correcte = True

    visitats = [i for r in rutes for i in r]
    if sorted(visitats) != list(range(1, n + 1)):
        print("  ERROR Ec. (2): hi ha clients sense visitar o visitats més d'una vegada")
        correcte = False

    for k, ruta in enumerate(rutes):
        if sum(q[i] for i in ruta) > Q + 1e-6:
            print(f"  ERROR Ec. (6): el vehicle {k + 1} supera la capacitat Q")
            correcte = False
        if durada_ruta(ruta, t, s) > T_max + 1e-6:
            print(f"  ERROR Ec. (8): el vehicle {k + 1} supera l'autonomia T_max")
            correcte = False
    return correcte


# ----------------------------------------------------------------------
# Funció principal de la heurística
# ----------------------------------------------------------------------
def resol_heuristica(lat, lng, t, s, q, K, Q, T_max):
    inici = time.time()

    zones = agrupa_en_zones(lat, lng, q, K, Q)          # Fase 1
    rutes = []
    for zona in zones:                                   # Fase 2
        if len(zona) == 0:
            rutes.append([])
            continue
        ruta = nearest_neighbor(zona, t)
        ruta = millora_2opt(ruta, t, s, T_max)
        rutes.append(ruta)

    temps_calcul = time.time() - inici
    if not verifica_solucio(rutes, t, s, q, Q, T_max):
        print("  AVÍS: la solució de la heurística NO és factible")
    return rutes, temps_calcul
