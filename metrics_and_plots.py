# metrics_and_plots.py
# Mètriques de l'Apartat 3.3 de l'informe i gràfics (tot en català).
# Les mètriques es calculen en segons; als gràfics i taules es mostren en minuts.

import numpy as np
import matplotlib.pyplot as plt

from data_loader import arribades_ruta, conduccio_ruta


def calcula_metriques(rutes, t, s, q, Q, temps_calcul=None, gap=None):
    """Calcula en un sol lloc totes les mètriques de l'informe.
    'rutes' és una llista amb una ruta (llista de clients) per vehicle."""

    # Instants d'arribada T_i de tots els clients
    T_tots = []
    for ruta in rutes:
        T_tots += arribades_ruta(ruta, t, s)

    # Càrrega de cada vehicle i ocupació respecte a la capacitat Q
    carregues = [sum(q[i] for i in ruta) for ruta in rutes]
    ocupacions = [c / Q for c in carregues]

    # Equilibri de càrrega: coeficient de variació (0 = càrregues idèntiques)
    if np.mean(carregues) > 0:
        equilibri = float(np.std(carregues) / np.mean(carregues))
    else:
        equilibri = 0.0

    return {
        "suma_T": sum(T_tots),                                       # Z = sum T_i  (Ec. 1)
        "T_mitja": sum(T_tots) / len(T_tots),                        # 1. temps mitjà d'arribada
        "makespan": max(T_tots),                                     # 2. makespan = max T_i
        "conduccio_total": sum(conduccio_ruta(r, t) for r in rutes), # 3. sum t_ij x_ijk
        "ocupacio_mitjana": float(np.mean(ocupacions)),              # 4. taxa d'ocupació
        "equilibri_carrega": equilibri,                              # 4. equilibri de càrrega
        "temps_calcul": temps_calcul,                                # 5. temps de còmput
        "gap": gap,                                                  # 5. gap d'optimalitat (%)
    }


# ----------------------------------------------------------------------
# Gràfic 1: baseline vs K vehicles
# ----------------------------------------------------------------------
def grafic_comparativa(resultats, fitxer):
    """resultats: diccionari {etiqueta: mètriques}, p. ex. {"Baseline (1 furgoneta)": ..., "K = 2": ...}"""
    etiquetes = list(resultats.keys())
    T_mitja = [resultats[e]["T_mitja"] / 60 for e in etiquetes]
    makespan = [resultats[e]["makespan"] / 60 for e in etiquetes]

    pos = np.arange(len(etiquetes))
    amplada = 0.35
    plt.figure(figsize=(8, 5))
    plt.bar(pos - amplada / 2, T_mitja, amplada, label="Temps mitjà d'arribada")
    plt.bar(pos + amplada / 2, makespan, amplada, label="Makespan")
    plt.xticks(pos, etiquetes)
    plt.xlabel("Configuració de la flota")
    plt.ylabel("Temps (minuts)")
    plt.title("Comparativa: furgoneta única (baseline) vs flota de K vehicles")
    plt.legend()
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(fitxer, dpi=150)
    plt.close()


# ----------------------------------------------------------------------
# Gràfic 2: mapa 2D de les rutes
# ----------------------------------------------------------------------
def grafic_mapa(lat, lng, rutes, titol, fitxer):
    colors = plt.cm.tab10.colors
    plt.figure(figsize=(7, 7))
    for k, ruta in enumerate(rutes):
        if len(ruta) == 0:
            continue
        cami = [0] + ruta + [0]
        plt.plot([lng[i] for i in cami], [lat[i] for i in cami], "-o", color=colors[k % 10],
                 markersize=3, linewidth=1, label=f"Vehicle {k + 1} ({len(ruta)} parades)")
    plt.plot(lng[0], lat[0], "k*", markersize=16, label="Dipòsit")
    plt.xlabel("Longitud")
    plt.ylabel("Latitud")
    plt.title(titol)
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(fitxer, dpi=150)
    plt.close()


# ----------------------------------------------------------------------
# Gràfic 3: corba de compromís (ε-constraint)
# ----------------------------------------------------------------------
def grafic_pareto(punts, fitxer):
    """punts: llista de (conduccio_total, T_mitja) en segons, un per cada valor d'epsilon."""
    conduccio = [p[0] / 60 for p in punts]
    espera = [p[1] / 60 for p in punts]
    plt.figure(figsize=(8, 5))
    plt.plot(conduccio, espera, "-o", label="Solucions amb ε-constraint")
    plt.xlabel("Temps total de conducció de la flota (minuts)")
    plt.ylabel("Temps mitjà d'espera del client (minuts)")
    plt.title("Compromís entre espera del client i conducció total (ε-constraint)")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(fitxer, dpi=150)
    plt.close()
