"""
Программа для автоматизированного исследования алгоритмов SA и ACO
Собирает статистику по множеству запусков для различных параметров
"""

import math
import random
import time
from matrices import BERLIN52, WORLD666

INF = float("inf")

# Используем небольшой граф для быстрых тестов
MATRIX_TEST = [
    [0,   3,   INF, INF, 1,   INF],
    [3,   0,   8,   INF, INF, 3],
    [INF, 3,   0,   1,   INF, 3],
    [INF, INF, 8,   0,   3,   INF],
    [3,   INF, INF, 1,   0,   INF],
    [3,   INF, 1,   5,   4,   0],
]

def route_cost(matrix, path):
    total = 0
    for i in range(len(path)):
        weight = matrix[path[i]][path[(i + 1) % len(path)]]
        if weight == INF:
            return INF
        total += weight
    return total

def random_path(matrix):
    base_path = list(range(len(matrix)))
    while True:
        path = base_path[:]
        random.shuffle(path)
        if route_cost(matrix, path) != INF:
            return path

def mutate_path(path):
    new_path = path[:]
    i, j = random.sample(range(len(new_path)), 2)
    new_path[i], new_path[j] = new_path[j], new_path[i]
    return new_path

def mutate_path_cauchy(path):
    new_path = path[:]
    n = len(new_path)
    if n < 2:
        return new_path
    i = random.randrange(n)
    u = random.random()
    cauchy_value = math.tan(math.pi * (u - 0.5))
    shift = int(abs(cauchy_value)) % (n - 1) + 1
    j = (i + shift) % n
    new_path[i], new_path[j] = new_path[j], new_path[i]
    return new_path

def next_temperature(mode, t_now, step, t_start, alpha):
    if mode == "base":
        return t_now * alpha
    if mode == "cauchy":
        return t_start / (1 + step)

def simulated_annealing(matrix, mode, t_start, t_min, alpha, iters_per_t):
    t = t_start
    current = random_path(matrix)
    current_cost = route_cost(matrix, current)
    best_path = current[:]
    best_cost = current_cost
    initial_cost = current_cost
    step = 0
    
    while t > t_min:
        for _ in range(iters_per_t):
            if mode == "cauchy":
                candidate_path = mutate_path_cauchy(current)
            else:
                candidate_path = mutate_path(current)
            candidate_cost = route_cost(matrix, candidate_path)
            if candidate_cost == INF:
                continue
            delta = candidate_cost - current_cost
            if delta <= 0 or random.random() < math.exp(-delta / t):
                current = candidate_path
                current_cost = candidate_cost
                if current_cost < best_cost:
                    best_path = current[:]
                    best_cost = current_cost
        t = next_temperature(mode, t, step, t_start, alpha)
        step += 1
    
    return {
        "best_cost": best_cost,
        "initial_cost": initial_cost,
        "steps": step,
    }

def build_heuristic(matrix):
    n = len(matrix)
    h = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(n):
            d = matrix[i][j]
            if i != j and d != INF and d > 0:
                h[i][j] = 1.0 / d
    return h

def build_neighbors(matrix):
    n = len(matrix)
    neighbors = []
    for i in range(n):
        row = [j for j in range(n) if i != j and matrix[i][j] != INF]
        neighbors.append(row)
    return neighbors

def choose_next_city(current, unvisited, pheromone, heuristic, alpha, beta, neighbors):
    candidates = [j for j in neighbors[current] if j in unvisited]
    if not candidates:
        return None
    weights = []
    for j in candidates:
        tau = pheromone[current][j] ** alpha
        eta = heuristic[current][j] ** beta
        weights.append(tau * eta)
    total = sum(weights)
    if total <= 0:
        return random.choice(candidates)
    r = random.random() * total
    acc = 0.0
    for city, w in zip(candidates, weights):
        acc += w
        if acc >= r:
            return city
    return candidates[-1]

def build_ant_tour(matrix, pheromone, heuristic, neighbors, alpha, beta):
    n = len(matrix)
    start = random.randrange(n)
    path = [start]
    unvisited = set(range(n))
    unvisited.remove(start)
    total = 0.0
    while unvisited:
        current = path[-1]
        nxt = choose_next_city(current, unvisited, pheromone, heuristic, alpha, beta, neighbors)
        if nxt is None:
            return None, INF
        w = matrix[current][nxt]
        if w == INF:
            return None, INF
        total += w
        path.append(nxt)
        unvisited.remove(nxt)
    back = matrix[path[-1]][path[0]]
    if back == INF:
        return None, INF
    total += back
    return path, total

def tour_edges(path):
    n = len(path)
    for i in range(n):
        yield path[i], path[(i + 1) % n]

def run_aco(matrix, mode, ants_count, iterations, alpha, beta, rho, q, elite_weight):
    n = len(matrix)
    pheromone = [[1.0] * n for _ in range(n)]
    for i in range(n):
        pheromone[i][i] = 0.0
    heuristic = build_heuristic(matrix)
    neighbors = build_neighbors(matrix)
    best_path = None
    best_cost = INF
    
    for _ in range(iterations):
        tours = []
        for _ in range(ants_count):
            path, cost = build_ant_tour(matrix, pheromone, heuristic, neighbors, alpha, beta)
            if path is None or cost == INF:
                continue
            tours.append((path, cost))
            if cost < best_cost:
                best_cost = cost
                best_path = path[:]
        
        evap = 1.0 - rho
        for i in range(n):
            row = pheromone[i]
            for j in range(n):
                row[j] *= evap
                if row[j] < 1e-12:
                    row[j] = 1e-12
        
        for path, cost in tours:
            delta = q / cost
            for a, b in tour_edges(path):
                pheromone[a][b] += delta
                pheromone[b][a] += delta
        
        if mode == "elite" and best_path is not None:
            delta = elite_weight * (q / best_cost)
            for a, b in tour_edges(best_path):
                pheromone[a][b] += delta
                pheromone[b][a] += delta
    
    return {
        "best_cost": best_cost,
    }

def run_sa_experiment(matrix, params, runs=10):
    """Запустить SA с заданными параметрами несколько раз"""
    results = []
    times = []
    for _ in range(runs):
        start = time.time()
        result = simulated_annealing(
            matrix,
            params["mode"],
            params["t_start"],
            params["t_min"],
            params["alpha"],
            params["iters_per_t"]
        )
        elapsed = time.time() - start
        if result["best_cost"] != INF:
            results.append(result["best_cost"])
            times.append(elapsed)
    
    if not results:
        return None
    
    return {
        "min": min(results),
        "max": max(results),
        "mean": sum(results) / len(results),
        "std": (sum((x - sum(results)/len(results))**2 for x in results) / len(results)) ** 0.5,
        "time_mean": sum(times) / len(times),
        "runs": len(results)
    }

def run_aco_experiment(matrix, params, runs=10):
    """Запустить ACO с заданными параметрами несколько раз"""
    results = []
    times = []
    for _ in range(runs):
        start = time.time()
        result = run_aco(
            matrix,
            params["mode"],
            params["ants"],
            params["iterations"],
            params["alpha"],
            params["beta"],
            params["rho"],
            params["q"],
            params.get("elite_weight", 0)
        )
        elapsed = time.time() - start
        if result["best_cost"] != INF:
            results.append(result["best_cost"])
            times.append(elapsed)
    
    if not results:
        return None
    
    return {
        "min": min(results),
        "max": max(results),
        "mean": sum(results) / len(results),
        "std": (sum((x - sum(results)/len(results))**2 for x in results) / len(results)) ** 0.5,
        "time_mean": sum(times) / len(times),
        "runs": len(results)
    }

if __name__ == "__main__":
    random.seed(42)
    
    print("=" * 80)
    print("ИССЛЕДОВАНИЕ АЛГОРИТМОВ SA И ACO ДЛЯ ЗАДАЧИ КОММИВОЯЖЁРА")
    print("=" * 80)
    
    # === ИССЛЕДОВАНИЕ SA ===
    print("\n\n=== ЧАСТЬ 1: АЛГОРИТМ ОТЖИГА (SA) ===\n")
    
    # Эксперимент 1.1: Влияние начальной температуры
    print("Эксперимент 1.1: Влияние начальной температуры T_start")
    print("-" * 70)
    base_params = {"mode": "base", "t_min": 0.01, "alpha": 0.95, "iters_per_t": 20}
    t_starts = [10, 50, 100, 200, 500]
    
    print(f"{'T_start':<12} {'Min':<12} {'Max':<12} {'Mean':<12} {'Std':<12} {'Time(s)':<10}")
    print("-" * 70)
    
    sa_tstart_results = {}
    for t in t_starts:
        params = {**base_params, "t_start": t}
        result = run_sa_experiment(MATRIX_TEST, params, runs=15)
        if result:
            sa_tstart_results[t] = result
            print(f"{t:<12} {result['min']:<12.2f} {result['max']:<12.2f} {result['mean']:<12.2f} {result['std']:<12.2f} {result['time_mean']:<10.3f}")
    
    # Эксперимент 1.2: Влияние коэффициента охлаждения alpha
    print("\nЭксперимент 1.2: Влияние коэффициента охлаждения α")
    print("-" * 70)
    base_params = {"mode": "base", "t_start": 100, "t_min": 0.01, "iters_per_t": 20}
    alphas = [0.8, 0.85, 0.9, 0.95, 0.98]
    
    print(f"{'Alpha':<12} {'Min':<12} {'Max':<12} {'Mean':<12} {'Std':<12} {'Time(s)':<10}")
    print("-" * 70)
    
    sa_alpha_results = {}
    for a in alphas:
        params = {**base_params, "alpha": a}
        result = run_sa_experiment(MATRIX_TEST, params, runs=15)
        if result:
            sa_alpha_results[a] = result
            print(f"{a:<12} {result['min']:<12.2f} {result['max']:<12.2f} {result['mean']:<12.2f} {result['std']:<12.2f} {result['time_mean']:<10.3f}")
    
    # Эксперимент 1.3: Влияние количества итераций на температуру
    print("\nЭксперимент 1.3: Влияние количества итераций на температуру")
    print("-" * 70)
    base_params = {"mode": "base", "t_start": 100, "t_min": 0.01, "alpha": 0.95}
    iters_list = [5, 10, 20, 30, 50]
    
    print(f"{'Iters/T':<12} {'Min':<12} {'Max':<12} {'Mean':<12} {'Std':<12} {'Time(s)':<10}")
    print("-" * 70)
    
    sa_iters_results = {}
    for it in iters_list:
        params = {**base_params, "iters_per_t": it}
        result = run_sa_experiment(MATRIX_TEST, params, runs=15)
        if result:
            sa_iters_results[it] = result
            print(f"{it:<12} {result['min']:<12.2f} {result['max']:<12.2f} {result['mean']:<12.2f} {result['std']:<12.2f} {result['time_mean']:<10.3f}")
    
    # Эксперимент 1.4: Сравнение режимов охлаждения
    print("\nЭксперимент 1.4: Сравнение режимов охлаждения")
    print("-" * 70)
    
    print(f"{'Режим':<20} {'Min':<12} {'Max':<12} {'Mean':<12} {'Std':<12} {'Time(s)':<10}")
    print("-" * 70)
    
    sa_mode_results = {}
    for mode in ["base", "cauchy"]:
        params = {"mode": mode, "t_start": 100, "t_min": 0.01, "alpha": 0.95, "iters_per_t": 20}
        result = run_sa_experiment(MATRIX_TEST, params, runs=15)
        if result:
            sa_mode_results[mode] = result
            mode_name = "Базовый (геом.)" if mode == "base" else "Коши"
            print(f"{mode_name:<20} {result['min']:<12.2f} {result['max']:<12.2f} {result['mean']:<12.2f} {result['std']:<12.2f} {result['time_mean']:<10.3f}")
    
    # === ИССЛЕДОВАНИЕ ACO ===
    print("\n\n=== ЧАСТЬ 2: МУРАВЬИНЫЙ АЛГОРИТМ (ACO) ===\n")
    
    # Эксперимент 2.1: Влияние количества муравьёв
    print("Эксперимент 2.1: Влияние количества муравьёв")
    print("-" * 70)
    base_params = {"mode": "base", "iterations": 30, "alpha": 1.0, "beta": 3.0, "rho": 0.5, "q": 100}
    ants_list = [4, 8, 12, 16, 24]
    
    print(f"{'Ants':<12} {'Min':<12} {'Max':<12} {'Mean':<12} {'Std':<12} {'Time(s)':<10}")
    print("-" * 70)
    
    aco_ants_results = {}
    for ants in ants_list:
        params = {**base_params, "ants": ants}
        result = run_aco_experiment(MATRIX_TEST, params, runs=15)
        if result:
            aco_ants_results[ants] = result
            print(f"{ants:<12} {result['min']:<12.2f} {result['max']:<12.2f} {result['mean']:<12.2f} {result['std']:<12.2f} {result['time_mean']:<10.3f}")
    
    # Эксперимент 2.2: Влияние параметра alpha (феромон)
    print("\nЭксперимент 2.2: Влияние параметра α (вес феромона)")
    print("-" * 70)
    base_params = {"mode": "base", "ants": 12, "iterations": 30, "beta": 3.0, "rho": 0.5, "q": 100}
    alphas = [0.5, 1.0, 1.5, 2.0, 2.5]
    
    print(f"{'Alpha':<12} {'Min':<12} {'Max':<12} {'Mean':<12} {'Std':<12} {'Time(s)':<10}")
    print("-" * 70)
    
    aco_alpha_results = {}
    for a in alphas:
        params = {**base_params, "alpha": a}
        result = run_aco_experiment(MATRIX_TEST, params, runs=15)
        if result:
            aco_alpha_results[a] = result
            print(f"{a:<12} {result['min']:<12.2f} {result['max']:<12.2f} {result['mean']:<12.2f} {result['std']:<12.2f} {result['time_mean']:<10.3f}")
    
    # Эксперимент 2.3: Влияние параметра beta (эвристика)
    print("\nЭксперимент 2.3: Влияние параметра β (вес эвристики)")
    print("-" * 70)
    base_params = {"mode": "base", "ants": 12, "iterations": 30, "alpha": 1.0, "rho": 0.5, "q": 100}
    betas = [1.0, 2.0, 3.0, 4.0, 5.0]
    
    print(f"{'Beta':<12} {'Min':<12} {'Max':<12} {'Mean':<12} {'Std':<12} {'Time(s)':<10}")
    print("-" * 70)
    
    aco_beta_results = {}
    for b in betas:
        params = {**base_params, "beta": b}
        result = run_aco_experiment(MATRIX_TEST, params, runs=15)
        if result:
            aco_beta_results[b] = result
            print(f"{b:<12} {result['min']:<12.2f} {result['max']:<12.2f} {result['mean']:<12.2f} {result['std']:<12.2f} {result['time_mean']:<10.3f}")
    
    # Эксперимент 2.4: Влияние параметра rho (испарение)
    print("\nЭксперимент 2.4: Влияние параметра ρ (скорость испарения)")
    print("-" * 70)
    base_params = {"mode": "base", "ants": 12, "iterations": 30, "alpha": 1.0, "beta": 3.0, "q": 100}
    rhos = [0.2, 0.4, 0.5, 0.7, 0.9]
    
    print(f"{'Rho':<12} {'Min':<12} {'Max':<12} {'Mean':<12} {'Std':<12} {'Time(s)':<10}")
    print("-" * 70)
    
    aco_rho_results = {}
    for r in rhos:
        params = {**base_params, "rho": r}
        result = run_aco_experiment(MATRIX_TEST, params, runs=15)
        if result:
            aco_rho_results[r] = result
            print(f"{r:<12} {result['min']:<12.2f} {result['max']:<12.2f} {result['mean']:<12.2f} {result['std']:<12.2f} {result['time_mean']:<10.3f}")
    
    # Эксперимент 2.5: Сравнение базового и элитного режимов
    print("\nЭксперимент 2.5: Сравнение базового и элитного режимов")
    print("-" * 70)
    
    print(f"{'Режим':<20} {'Min':<12} {'Max':<12} {'Mean':<12} {'Std':<12} {'Time(s)':<10}")
    print("-" * 70)
    
    aco_mode_results = {}
    for mode in ["base", "elite"]:
        params = {"mode": mode, "ants": 12, "iterations": 30, "alpha": 1.0, "beta": 3.0, "rho": 0.5, "q": 100, "elite_weight": 2.0}
        result = run_aco_experiment(MATRIX_TEST, params, runs=15)
        if result:
            aco_mode_results[mode] = result
            mode_name = "Базовый" if mode == "base" else "Элитные муравьи"
            print(f"{mode_name:<20} {result['min']:<12.2f} {result['max']:<12.2f} {result['mean']:<12.2f} {result['std']:<12.2f} {result['time_mean']:<10.3f}")
    
    # === СРАВНЕНИЕ ЛУЧШИХ КОНФИГУРАЦИЙ ===
    print("\n\n=== ЧАСТЬ 3: СРАВНЕНИЕ АЛГОРИТМОВ НА ЛУЧШИХ ПАРАМЕТРАХ ===\n")
    
    # Найти лучшие параметры для SA
    best_sa_mean = float('inf')
    best_sa_params = {"mode": "base", "t_start": 100, "t_min": 0.01, "alpha": 0.95, "iters_per_t": 20}
    
    for t, res in sa_tstart_results.items():
        if res["mean"] < best_sa_mean:
            best_sa_mean = res["mean"]
            best_sa_params = {"mode": "base", "t_start": t, "t_min": 0.01, "alpha": 0.95, "iters_per_t": 20}
    
    for a, res in sa_alpha_results.items():
        if res["mean"] < best_sa_mean:
            best_sa_mean = res["mean"]
            best_sa_params = {"mode": "base", "t_start": 100, "t_min": 0.01, "alpha": a, "iters_per_t": 20}
    
    for it, res in sa_iters_results.items():
        if res["mean"] < best_sa_mean:
            best_sa_mean = res["mean"]
            best_sa_params = {"mode": "base", "t_start": 100, "t_min": 0.01, "alpha": 0.95, "iters_per_t": it}
    
    for mode, res in sa_mode_results.items():
        if res["mean"] < best_sa_mean:
            best_sa_mean = res["mean"]
            best_sa_params = {"mode": mode, "t_start": 100, "t_min": 0.01, "alpha": 0.95, "iters_per_t": 20}
    
    # Найти лучшие параметры для ACO
    best_aco_mean = float('inf')
    best_aco_params = {"mode": "base", "ants": 12, "iterations": 30, "alpha": 1.0, "beta": 3.0, "rho": 0.5, "q": 100, "elite_weight": 2.0}
    
    for ants, res in aco_ants_results.items():
        if res["mean"] < best_aco_mean:
            best_aco_mean = res["mean"]
            best_aco_params = {"mode": "base", "ants": ants, "iterations": 30, "alpha": 1.0, "beta": 3.0, "rho": 0.5, "q": 100, "elite_weight": 2.0}
    
    for a, res in aco_alpha_results.items():
        if res["mean"] < best_aco_mean:
            best_aco_mean = res["mean"]
            best_aco_params = {"mode": "base", "ants": 12, "iterations": 30, "alpha": a, "beta": 3.0, "rho": 0.5, "q": 100, "elite_weight": 2.0}
    
    for b, res in aco_beta_results.items():
        if res["mean"] < best_aco_mean:
            best_aco_mean = res["mean"]
            best_aco_params = {"mode": "base", "ants": 12, "iterations": 30, "alpha": 1.0, "beta": b, "rho": 0.5, "q": 100, "elite_weight": 2.0}
    
    for r, res in aco_rho_results.items():
        if res["mean"] < best_aco_mean:
            best_aco_mean = res["mean"]
            best_aco_params = {"mode": "base", "ants": 12, "iterations": 30, "alpha": 1.0, "beta": 3.0, "rho": r, "q": 100, "elite_weight": 2.0}
    
    for mode, res in aco_mode_results.items():
        if res["mean"] < best_aco_mean:
            best_aco_mean = res["mean"]
            best_aco_params = {"mode": mode, "ants": 12, "iterations": 30, "alpha": 1.0, "beta": 3.0, "rho": 0.5, "q": 100, "elite_weight": 2.0}
    
    # Запуск финального сравнения
    print("Финальное сравнение на лучших конфигурациях:")
    print("-" * 70)
    print(f"{'Алгоритм':<20} {'Min':<12} {'Max':<12} {'Mean':<12} {'Std':<12} {'Time(s)':<10}")
    print("-" * 70)
    
    # Запустить SA с лучшими параметрами
    sa_final = run_sa_experiment(MATRIX_TEST, best_sa_params, runs=30)
    if sa_final:
        print(f"{'SA (лучшие парам.)':<20} {sa_final['min']:<12.2f} {sa_final['max']:<12.2f} {sa_final['mean']:<12.2f} {sa_final['std']:<12.2f} {sa_final['time_mean']:<10.3f}")
    
    # Запустить ACO с лучшими параметрами
    aco_final = run_aco_experiment(MATRIX_TEST, best_aco_params, runs=30)
    if aco_final:
        print(f"{'ACO (лучшие парам.)':<20} {aco_final['min']:<12.2f} {aco_final['max']:<12.2f} {aco_final['mean']:<12.2f} {aco_final['std']:<12.2f} {aco_final['time_mean']:<10.3f}")
    
    print("\n" + "=" * 80)
    print("ИССЛЕДОВАНИЕ ЗАВЕРШЕНО")
    print("=" * 80)
