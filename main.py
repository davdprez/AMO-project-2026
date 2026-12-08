# main.py
# Script principal d'experiments. Executa: python main.py

import os

from data_loader import carrega_ruta, metriques_baseline, extreu_subinstancia
from milp_model import resol_milp
from heuristic import resol_heuristica
from metrics_and_plots import calcula_metriques, grafic_comparativa, grafic_mapa, grafic_pareto

# ======================================================================
# CONFIGURACIÓ
# ======================================================================
MIN_PARADES = 100                     # la ruta completa ha de tenir més de 100 clients
N_PETITA = 7                          # parades de la subinstància petita (el MILP literal demostra l'òptim en pocs segons fins a ~7-8 parades;
                                      # amb 10-12 arriba al límit de temps i el gap no es tanca)
K_PETITA = [2, 3]                     # vehicles a l'Experiment A
K_PARETO = 3                          # vehicles a l'Experiment B
K_COMPLETA = [2, 3, 4]                # vehicles a l'Experiment C
FACTOR_Q = 1.25                       # Q = (demanda_total / K) * FACTOR_Q
FACTOR_TMAX = 1.25                    # T_max = FACTOR_TMAX * durada de la ruta original
REDUCCIO_EPSILON = 0.98               # cada nou ε = 98% de la conducció de la solució anterior
MAX_PUNTS_PARETO = 10                 # màxim de punts de la corba de compromís
TEMPS_LIMIT_A = 60                    # segons per MILP a l'Experiment A
TEMPS_LIMIT_B = 30                    # segons per MILP a l'Experiment B
CARPETA_RESULTATS = "results"


def minuts(x):
    return x / 60


def imprimeix_taula(capcaleres, files):
    amplades = [max(len(str(c)), *(len(str(f[i])) for f in files)) for i, c in enumerate(capcaleres)]
    print("  " + " | ".join(str(c).ljust(amplades[i]) for i, c in enumerate(capcaleres)))
    print("  " + "-+-".join("-" * a for a in amplades))
    for f in files:
        print("  " + " | ".join(str(f[i]).ljust(amplades[i]) for i in range(len(f))))
    print()


def fmt_gap(gap):
    return "-" if gap is None else f"{gap:.2f}"


# ======================================================================
# EXPERIMENT A: MILP exacte vs heurística (subinstància petita)
# ======================================================================
def experiment_a(sub):
    print("=" * 70)
    print(f"EXPERIMENT A: MILP exacte vs heurística (n = {len(sub['t']) - 1} parades)")
    print("=" * 70)
    t, s, q = sub["t"], sub["s"], sub["q"]
    T_max = FACTOR_TMAX * metriques_baseline(sub)["durada"]
    demanda_total = sum(q)

    files = []
    for K in K_PETITA:
        Q = demanda_total / K * FACTOR_Q

        res = resol_milp(t, s, q, K, Q, T_max, time_limit=TEMPS_LIMIT_A)
        rutes_h, temps_h = resol_heuristica(sub["lat"], sub["lng"], t, s, q, K, Q, T_max)
        m_h = calcula_metriques(rutes_h, t, s, q, Q, temps_h)

        if res["rutes"] is None:
            print(f"  K = {K}: el MILP no ha trobat solució ({res['estat']})")
            continue
        m_e = calcula_metriques(res["rutes"], t, s, q, Q, res["temps_calcul"], res["gap"])

        # Comprovació: la Z del MILP és exactament sum(T_i) recalculada a partir de les rutes
        coincideix = abs(res["Z"] - m_e["suma_T"]) < 1.0
        print(f"  K = {K}: Z del MILP = sum(T_i) recalculada? {'SÍ' if coincideix else 'NO'}")

        dif = 100 * (m_h["suma_T"] - m_e["suma_T"]) / m_e["suma_T"]
        optim_demostrat = (res["estat"] == "Optimal") or (res["gap"] is not None and res["gap"] < 0.01)
        for nom, m in [("MILP exacte", m_e), ("Heurística", m_h)]:
            files.append([K, nom, f"{minuts(m['suma_T']):.1f}", f"{minuts(m['T_mitja']):.2f}",
                          f"{minuts(m['makespan']):.1f}", f"{minuts(m['conduccio_total']):.1f}",
                          fmt_gap(m["gap"]), f"{m['temps_calcul']:.2f}"])
        if optim_demostrat:
            print(f"  K = {K}: MILP òptim demostrat. Heurística vs òptim: {dif:+.2f}% en sum(T_i)")
        else:
            print(f"  K = {K}: AVÍS: el MILP ha parat pel límit de temps (gap {fmt_gap(res['gap'])}%), no és un òptim demostrat. "
                  f"Heurística vs MILP: {dif:+.2f}% en sum(T_i)")

        grafic_mapa(sub["lat"], sub["lng"], res["rutes"], f"Rutes òptimes del MILP (n = {len(t) - 1}, K = {K})",
                    f"{CARPETA_RESULTATS}/mapa_milp_K{K}.png")

    print()
    imprimeix_taula(["K", "Mètode", "sum T_i (min)", "T mitjà (min)", "Makespan (min)",
                     "Conducció (min)", "Gap (%)", "Temps càlcul (s)"], files)


# ======================================================================
# EXPERIMENT B: ε-constraint (subinstància petita)
# ======================================================================
def experiment_b(sub):
    print("=" * 70)
    print(f"EXPERIMENT B: ε-constraint (n = {len(sub['t']) - 1}, K = {K_PARETO})")
    print("=" * 70)
    t, s, q = sub["t"], sub["s"], sub["q"]
    K = K_PARETO
    Q = sum(q) / K * FACTOR_Q
    T_max = FACTOR_TMAX * metriques_baseline(sub)["durada"]

    # Recorregut ε-constraint: primer sense restricció (ε = None) i després, cada vegada,
    # exigim que la conducció total sigui un 2% menor que la de la solució anterior.
    punts = []
    files = []
    epsilon = None
    for pas in range(MAX_PUNTS_PARETO):
        res = resol_milp(t, s, q, K, Q, T_max, epsilon=epsilon, time_limit=TEMPS_LIMIT_B)
        if res["rutes"] is None:
            print(f"  ε = {minuts(epsilon):.1f} min: sense solució ({res['estat']}); aturem el recorregut")
            break
        m = calcula_metriques(res["rutes"], t, s, q, Q, res["temps_calcul"], res["gap"])
        punts.append((m["conduccio_total"], m["T_mitja"]))
        files.append(["-" if epsilon is None else f"{minuts(epsilon):.1f}", f"{minuts(m['conduccio_total']):.1f}",
                      f"{minuts(m['T_mitja']):.2f}", f"{minuts(m['makespan']):.1f}",
                      fmt_gap(m["gap"]), f"{m['temps_calcul']:.1f}"])
        epsilon = REDUCCIO_EPSILON * m["conduccio_total"]

    imprimeix_taula(["ε (min)", "Conducció (min)", "T mitjà (min)", "Makespan (min)", "Gap (%)", "Temps (s)"], files)
    grafic_pareto(punts, f"{CARPETA_RESULTATS}/pareto_epsilon.png")


# ======================================================================
# EXPERIMENT C: ruta real completa, baseline vs heurística
# ======================================================================
def experiment_c(dades):
    n = len(dades["t"]) - 1
    print("=" * 70)
    print(f"EXPERIMENT C: ruta real {dades['route_id']} ({n} parades): baseline vs K vehicles")
    print("=" * 70)
    lat, lng, t, s, q = dades["lat"], dades["lng"], dades["t"], dades["s"], dades["q"]
    T_max = FACTOR_TMAX * metriques_baseline(dades)["durada"]
    demanda_total = sum(q)

    resultats = {"Baseline (1 furgoneta)": calcula_metriques([dades["seq_baseline"]], t, s, q, dades["capacitat_van"])}
    grafic_mapa(lat, lng, [dades["seq_baseline"]], "Ruta real d'Amazon (baseline, 1 furgoneta)",
                f"{CARPETA_RESULTATS}/mapa_baseline.png")

    for K in K_COMPLETA:
        Q = demanda_total / K * FACTOR_Q
        rutes, temps_calcul = resol_heuristica(lat, lng, t, s, q, K, Q, T_max)
        resultats[f"K = {K}"] = calcula_metriques(rutes, t, s, q, Q, temps_calcul)
        grafic_mapa(lat, lng, rutes, f"Rutes de la heurística amb K = {K} vehicles",
                    f"{CARPETA_RESULTATS}/mapa_rutes_K{K}.png")

    base = resultats["Baseline (1 furgoneta)"]
    files = []
    for nom, m in resultats.items():
        millora = 100 * (base["T_mitja"] - m["T_mitja"]) / base["T_mitja"]
        files.append([nom, f"{minuts(m['T_mitja']):.1f}", f"{millora:.1f}%", f"{minuts(m['makespan']):.1f}",
                      f"{minuts(m['conduccio_total']):.1f}", f"{100 * m['ocupacio_mitjana']:.1f}%",
                      f"{m['equilibri_carrega']:.3f}",
                      "-" if m["temps_calcul"] is None else f"{m['temps_calcul']:.1f}"])
    imprimeix_taula(["Configuració", "T mitjà (min)", "Millora T mitjà", "Makespan (min)", "Conducció (min)",
                     "Ocupació mitjana", "Equilibri càrrega", "Temps càlcul (s)"], files)
    print("  (Ocupació del baseline respecte a la capacitat real de la furgoneta; la dels K vehicles respecte a Q.)")
    print("  (Equilibri de càrrega = desviació típica / mitjana de les càrregues; 0 = perfectament equilibrat.)\n")

    grafic_comparativa(resultats, f"{CARPETA_RESULTATS}/comparativa_baseline_vs_K.png")


# ======================================================================
# PROGRAMA PRINCIPAL
# ======================================================================
if __name__ == "__main__":
    os.makedirs(CARPETA_RESULTATS, exist_ok=True)

    dades = carrega_ruta(min_parades=MIN_PARADES)
    sub = extreu_subinstancia(dades, n=N_PETITA, inici=0)

    experiment_a(sub)
    experiment_b(sub)
    experiment_c(dades)

    print(f"Gràfics guardats a la carpeta '{CARPETA_RESULTATS}/'")
