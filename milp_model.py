# milp_model.py
# Model exacte MILP de l'Apartat 3.2 de l'informe (Ec. 1 a 8, 10 i 11).
# No s'inclouen les finestres temporals opcionals (Ec. 9).
#
# Nomenclatura (igual que l'informe):
#   C = clients, V = {0} U C, K = nombre de vehicles, t[i][j], s[i], q[i],
#   Q = capacitat, T_max = autonomia, M = Big-M, x[i,j,k] binària, T[i] instant d'arribada.

import time
import pulp


def resol_milp(t, s, q, K, Q, T_max, epsilon=None, time_limit=60):
    n = len(t) - 1
    V = range(n + 1)          # V = {0} U C
    C = range(1, n + 1)       # C = {1, ..., n}
    K_set = range(K)          # conjunt de vehicles
    A = [(i, j) for i in V for j in V if i != j]   # arcs (i, j), i != j

    # Big-M ajustada: M = T_max + max(s_i + t_ij)
    M = T_max + max(s[i] + t[i][j] for (i, j) in A)

    prob = pulp.LpProblem("Ultima_milla_K_vehicles", pulp.LpMinimize)

    # Ec. (10): x_ijk binària
    x = pulp.LpVariable.dicts("x", [(i, j, k) for (i, j) in A for k in K_set], cat="Binary")

    # Ec. (11): T_i >= 0 i T_0 = 0
    # (la cota superior T_max és implícita en les Ec. 7 i 8 i fa vàlida la Big-M)
    T = {0: 0}
    for i in C:
        T[i] = pulp.LpVariable(f"T_{i}", lowBound=0, upBound=T_max)

    # Ec. (1): funció objectiu -> minimitzar la suma dels temps d'arribada
    prob += pulp.lpSum(T[i] for i in C)

    # Ec. (2): visita única a cada client
    for j in C:
        prob += pulp.lpSum(x[i, j, k] for k in K_set for i in V if i != j) == 1

    # Ec. (3): conservació de flux
    for h in C:
        for k in K_set:
            prob += (pulp.lpSum(x[i, h, k] for i in V if i != h)
                     - pulp.lpSum(x[h, j, k] for j in V if j != h)) == 0

    for k in K_set:
        # Ec. (4): cada vehicle surt com a màxim una vegada del dipòsit
        prob += pulp.lpSum(x[0, j, k] for j in C) <= 1
        # Ec. (5): tot vehicle que surt del dipòsit hi retorna
        prob += pulp.lpSum(x[i, 0, k] for i in C) == pulp.lpSum(x[0, j, k] for j in C)
        # Ec. (6): capacitat màxima de càrrega
        prob += pulp.lpSum(q[i] * x[i, j, k] for i in C for j in V if j != i) <= Q

    # Ec. (7): propagació del temps i eliminació de subcicles
    for i in V:
        for j in C:
            if i != j:
                prob += T[j] >= T[i] + s[i] + t[i][j] - M * (1 - pulp.lpSum(x[i, j, k] for k in K_set))

    # Ec. (8): límit d'autonomia T_max
    for i in C:
        prob += T[i] + s[i] + t[i][0] <= T_max + M * (1 - pulp.lpSum(x[i, 0, k] for k in K_set))

    # Restricció ε-constraint: temps total de conducció de la flota <= epsilon
    if epsilon is not None:
        prob += pulp.lpSum(t[i][j] * x[i, j, k] for (i, j) in A for k in K_set) <= epsilon

    # Resolució amb HiGHS i límit de temps
    solver = pulp.HiGHS(msg=False, timeLimit=time_limit)
    inici = time.time()
    prob.solve(solver)
    temps_calcul = time.time() - inici

    resultat = {"rutes": None, "T": None, "Z": None, "temps_calcul": temps_calcul, "gap": None,
                "estat": pulp.LpStatus[prob.status]}

    # Si no hi ha solució (infactible o sense solució en el temps donat) sortim
    if prob.status == pulp.LpStatusInfeasible or any(T[i].varValue is None for i in C):
        return resultat

    # Gap d'optimalitat en % (si el solver el dóna)
    try:
        resultat["gap"] = prob.solverModel.getInfo().mip_gap * 100
    except Exception:
        resultat["gap"] = None

    # Reconstrucció de les rutes seguint els arcs amb x = 1
    rutes = []
    for k in K_set:
        ruta = []
        actual = 0
        while len(ruta) <= n:
            seguent = None
            for j in V:
                if j != actual and x[actual, j, k].varValue > 0.5:
                    seguent = j
                    break
            if seguent is None or seguent == 0:
                break
            ruta.append(seguent)
            actual = seguent
        rutes.append(ruta)

    if sorted(i for r in rutes for i in r) != list(C):
        return resultat  # solució incompleta: no la fem servir

    resultat["rutes"] = rutes
    resultat["T"] = {i: T[i].varValue for i in C}
    resultat["Z"] = sum(T[i].varValue for i in C)
    return resultat
