"""
Avaliação quantitativa do pipeline de localização de geradores (TDA).

Executa os experimentos do artigo em múltiplas sementes aleatórias e reporta:
  - métricas por feature: clusters encontrados, holes/NA e features casadas;
  - métricas por ponto: precisão, recall e IoU contra o ground truth sintético;
  - métricas de agrupamento: ARI/NMI do método proposto e do DBSCAN (Exp1);
  - sensibilidade a tau, m e lambda (--sensitivity);
  - tempo de execução em função de N (--runtime).

Uso:
    python evaluate.py --out results
    python evaluate.py --experiments exp1 exp2 --seeds 5
    python evaluate.py --sensitivity --runtime
"""

import argparse
import contextlib
import csv
import io
import os
import random
import time

import numpy as np
from scipy.spatial import cKDTree
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

from border_detect import BorderDetect
from cluster_calculator import ClusterCalculator
from dataset_generator_2d import DatasetGenerator2D
from dataset_generator_3d import DatasetGenerator3D
from tda_calculator import TDACalculator

# Parâmetros de TDA usados em todos os experimentos (my_constants.py)
MAX_EDGE_LENGTH = 0.3
SPARSE = 0.3
PI_MIN = 0.03
COHERENCE_THRESHOLD = 0.9

# Tolerância relativa para casar o death de um cluster com uma feature do diagrama
MATCH_TOL = 0.10

# Configuração dos experimentos do artigo (Seção 4)
EXPERIMENTS = {
    'exp1': {'label': 'Two circles', 'dim': 2, 'n_points': 5000, 'm': 100, 'tau': 4.49, 'lam': 2.5, 'n_targets': 2},
    'exp2': {'label': 'Three circular voids', 'dim': 2, 'n_points': 5000, 'm': 100, 'tau': 6.32, 'lam': 5.0, 'n_targets': 3},
    'exp3': {'label': 'Sierpinski triangle', 'dim': 2, 'n_points': 5000, 'm': 100, 'tau': 4.47, 'lam': 5.0, 'n_targets': 4},
    'exp4': {'label': 'Torus (3D)', 'dim': 3, 'n_points': 5000, 'm': 40, 'tau': 4.00, 'lam': 3.0, 'n_targets': 1},
}

# Vazios circulares do Exp2: (cx, cy, raio)
VOIDS = [(0.3, 0.3, 0.10), (0.7, 0.4, 0.08), (0.5, 0.7, 0.12)]


@contextlib.contextmanager
def quiet(enabled=True):
    """Silencia os prints do pipeline (BorderDetect/TDACalculator)."""
    if not enabled:
        yield
        return
    with contextlib.redirect_stdout(io.StringIO()):
        yield


def build_dataset(exp_key, seed, n_points):
    """Gera o dataset do experimento com a semente indicada."""
    random.seed(seed)
    np.random.seed(seed)
    if exp_key == 'exp1':
        gen = DatasetGenerator2D(N_POINTS_RANDOM_SAMPLE=n_points)
        return gen.generate_2_circles()
    if exp_key == 'exp2':
        gen = DatasetGenerator2D(N_POINTS_RANDOM_SAMPLE=n_points)
        return gen.generate_circular_holes_dataset(random_state=seed)
    if exp_key == 'exp3':
        gen = DatasetGenerator2D(N_POINTS_RANDOM_SAMPLE=n_points)
        return gen.generate_sierpinski_triangule()
    if exp_key == 'exp4':
        gen = DatasetGenerator3D(N_POINTS_RANDOM_SAMPLE=n_points)
        return gen.generate_toro()
    raise ValueError(f'Experimento desconhecido: {exp_key}')


def ground_truth_labels(exp_key, pts):
    """Rótulos verdadeiros por ponto (apenas Exp1: dois círculos)."""
    if exp_key == 'exp1':
        n = len(pts) // 2
        return np.array([0] * n + [1] * (len(pts) - n))
    return None


def ground_truth_sets(exp_key, pts, params):
    """Conjuntos de pontos que geram cada feature (Exp1: círculos; Exp2: anéis)."""
    if exp_key == 'exp1':
        n = len(pts) // 2
        return [np.arange(0, n), np.arange(n, len(pts))]
    if exp_key == 'exp2':
        band = params['lam'] / params['m']
        sets = []
        for cx, cy, r in VOIDS:
            dist = np.hypot(pts[:, 0] - cx, pts[:, 1] - cy)
            sets.append(np.where((dist >= r) & (dist <= r + band))[0])
        return sets
    return None


def death_cut(tau, m, dim, homology_dim=1):
    """Death de corte estimado (Eq. death-cut do artigo)."""
    kappa = np.sqrt((homology_dim + 1) / (2.0 * (homology_dim + 2)))
    return (tau / (2.0 * m) + np.sqrt(dim) / (2.0 * m)) / kappa


def h1_deaths(points):
    """Deaths finitos de H1 do diagrama original, em ordem decrescente."""
    persistence, _, _ = TDACalculator(points, MAX_EDGE_LENGTH, SPARSE).apply()
    return sorted((d for dim, (b, d) in persistence
                   if dim == 1 and np.isfinite(b) and np.isfinite(d)), reverse=True)


def classify_group(group, pi_min=PI_MIN):
    """Mesma classificação de tda_app.classify_border (sem depender da UI)."""
    points = np.asarray(group['pts_data'])
    death = None
    if len(points) >= 4:
        persistence, _, _ = TDACalculator(points, MAX_EDGE_LENGTH, SPARSE).apply()
        death = max((d for dim, (b, d) in persistence
                     if dim == 1 and np.isfinite(b) and np.isfinite(d) and d - b >= pi_min),
                    default=None)
    group['hole_death'] = death
    group['kind'] = 'hole' if death is not None else 'NA'


def run_pipeline(points, params, is3D):
    """Executa BorderDetect + classificação; devolve bordas e tempos (s)."""
    t0 = time.perf_counter()
    borders = BorderDetect(
        data=points,
        grid_size=params['m'],
        incoherent_cells_filter=params['tau'],
        search_margin=params['lam'],
        is3D=is3D,
        coherence_threshold=COHERENCE_THRESHOLD,
    ).get_borders()
    t1 = time.perf_counter()
    for group in borders.values():
        classify_group(group)
    t2 = time.perf_counter()
    return borders, t1 - t0, t2 - t1


def recovered_indices(pts, holes):
    """Índices dos pontos originais recuperados por cada cluster hole."""
    tree = cKDTree(pts)
    out = {}
    for k, group in holes:
        if len(group['pts_data']) == 0:
            out[k] = np.array([], dtype=int)
            continue
        _, idx = tree.query(group['pts_data'])
        out[k] = np.unique(idx)
    return out


def match_features(target_deaths, holes, tol=MATCH_TOL):
    """Casa cada feature alvo com o cluster hole de death mais próximo (1-para-1)."""
    pairs = []
    for ti, target in enumerate(target_deaths):
        for ci, (_, group) in enumerate(holes):
            death = group['hole_death']
            if death is None:
                continue
            rel = abs(death - target) / target
            if rel <= tol:
                pairs.append((rel, ti, ci))
    pairs.sort()
    used_t, used_c, matched = set(), set(), []
    for rel, ti, ci in pairs:
        if ti in used_t or ci in used_c:
            continue
        used_t.add(ti)
        used_c.add(ci)
        matched.append((ti, ci, rel))
    return matched


def point_metrics(idx_by_cluster, gt_sets):
    """Precisão, recall e IoU de cada conjunto ground truth contra o melhor cluster."""
    ious, precs, recs = [], [], []
    for gt in gt_sets:
        best = (0.0, 0.0, 0.0)
        for idx in idx_by_cluster.values():
            inter = np.intersect1d(idx, gt).size
            union = np.union1d(idx, gt).size
            iou = inter / union if union else 0.0
            prec = inter / len(idx) if len(idx) else 0.0
            rec = inter / len(gt) if len(gt) else 0.0
            if iou > best[0]:
                best = (iou, prec, rec)
        ious.append(best[0])
        precs.append(best[1])
        recs.append(best[2])
    return ious, precs, recs


def clustering_metrics(pts, idx_by_cluster, gt_labels):
    """ARI/NMI do agrupamento proposto e do DBSCAN contra os rótulos verdadeiros."""
    pred = np.full(len(pts), -1)
    for k, idx in idx_by_cluster.items():
        pred[idx] = k
    ari_prop = adjusted_rand_score(gt_labels, pred)
    nmi_prop = normalized_mutual_info_score(gt_labels, pred)

    db_labels, eps, _ = ClusterCalculator().cluster(pts)
    ari_db = adjusted_rand_score(gt_labels, db_labels)
    nmi_db = normalized_mutual_info_score(gt_labels, db_labels)
    return ari_prop, nmi_prop, ari_db, nmi_db, eps


def evaluate_once(exp_key, seed, n_points=None, params_override=None, verbose=False):
    """Roda um experimento em uma semente e devolve o dicionário de métricas."""
    cfg = EXPERIMENTS[exp_key]
    n_points = int(n_points or cfg['n_points'])
    params = {'m': cfg['m'], 'tau': cfg['tau'], 'lam': cfg['lam']}
    if params_override:
        params.update(params_override)
    is3D = cfg['dim'] == 3

    with quiet(not verbose):
        pts = build_dataset(exp_key, seed, n_points)
        targets = h1_deaths(pts)[:cfg['n_targets']]
        borders, t_border, t_class = run_pipeline(pts, params, is3D)
        gt_sets = ground_truth_sets(exp_key, pts, params)
        gt_labels = ground_truth_labels(exp_key, pts)

    holes = [(k, g) for k, g in borders.items() if g['kind'] == 'hole']
    idx_by_cluster = recovered_indices(pts, holes)
    matched = match_features(targets, holes)

    row = {
        'experiment': exp_key,
        'seed': seed,
        'n_points': n_points,
        'm': params['m'],
        'tau': params['tau'],
        'lam': params['lam'],
        'd_cut': death_cut(params['tau'], params['m'], cfg['dim']),
        'n_clusters': len(borders),
        'n_holes': len(holes),
        'n_NA': len(borders) - len(holes),
        'n_targets': len(targets),
        'n_matched': len(matched),
        'match_rate': len(matched) / len(targets) if targets else float('nan'),
        'mean_rel_err': float(np.mean([m[2] for m in matched])) if matched else float('nan'),
        'n_points_recovered': int(len(np.unique(np.concatenate(list(idx_by_cluster.values())))) if idx_by_cluster else 0),
        'time_border_s': t_border,
        'time_classify_s': t_class,
        'time_total_s': t_border + t_class,
    }

    if gt_sets:
        ious, precs, recs = point_metrics(idx_by_cluster, gt_sets)
        row['mean_iou'] = float(np.mean(ious))
        row['min_iou'] = float(np.min(ious))
        row['mean_precision'] = float(np.mean(precs))
        row['mean_recall'] = float(np.mean(recs))
    else:
        row['mean_iou'] = row['min_iou'] = row['mean_precision'] = row['mean_recall'] = float('nan')

    if gt_labels is not None:
        with quiet(not verbose):
            ari_p, nmi_p, ari_d, nmi_d, eps = clustering_metrics(pts, idx_by_cluster, gt_labels)
        row['ari_proposed'] = ari_p
        row['nmi_proposed'] = nmi_p
        row['ari_dbscan'] = ari_d
        row['nmi_dbscan'] = nmi_d
        row['dbscan_eps'] = eps
    else:
        row['ari_proposed'] = row['nmi_proposed'] = row['ari_dbscan'] = row['nmi_dbscan'] = float('nan')
        row['dbscan_eps'] = float('nan')

    return row


def run_seeds(exp_keys, seeds, n_points=None, verbose=False):
    """Executa cada experimento em várias sementes."""
    rows = []
    for exp_key in exp_keys:
        for seed in range(seeds):
            t0 = time.perf_counter()
            row = evaluate_once(exp_key, seed, n_points=n_points, verbose=verbose)
            rows.append(row)
            print(f"[{exp_key}] seed={seed} clusters={row['n_clusters']} holes={row['n_holes']} "
                  f"matched={row['n_matched']}/{row['n_targets']} iou={row['mean_iou']:.3f} "
                  f"({time.perf_counter() - t0:.1f}s)", flush=True)
    return rows


def aggregate(rows):
    """Média e desvio padrão das métricas por experimento."""
    by_exp = {}
    for row in rows:
        by_exp.setdefault(row['experiment'], []).append(row)

    keys = ('n_clusters', 'n_holes', 'n_NA', 'n_matched', 'match_rate', 'mean_rel_err',
            'mean_iou', 'min_iou', 'mean_precision', 'mean_recall',
            'ari_proposed', 'nmi_proposed', 'ari_dbscan', 'nmi_dbscan',
            'time_border_s', 'time_classify_s', 'time_total_s')
    summary = []
    for exp_key, rs in by_exp.items():
        entry = {'experiment': exp_key, 'runs': len(rs)}
        for key in keys:
            vals = [r[key] for r in rs if not (isinstance(r[key], float) and np.isnan(r[key]))]
            entry[key + '_mean'] = float(np.mean(vals)) if vals else float('nan')
            entry[key + '_std'] = float(np.std(vals)) if vals else float('nan')
        summary.append(entry)
    return summary


def run_sensitivity(exp_keys, seed=0, n_points=None, verbose=False):
    """Varia tau, m e lambda um de cada vez em torno dos valores do artigo."""
    rows = []
    for exp_key in exp_keys:
        cfg = EXPERIMENTS[exp_key]
        base = {'m': cfg['m'], 'tau': cfg['tau'], 'lam': cfg['lam']}
        grid = {
            'tau': [round(base['tau'] * f, 2) for f in (0.5, 0.75, 1.0, 1.25, 1.5)],
            'm': sorted({max(10, int(round(base['m'] * f))) for f in (0.5, 0.75, 1.0, 1.25, 1.5)}),
            'lam': [1.0, 2.0, 3.0, 5.0],
        }
        for param, values in grid.items():
            for value in values:
                params = dict(base)
                params[param] = value
                row = evaluate_once(exp_key, seed, n_points=n_points, params_override=params, verbose=verbose)
                row['varied'] = param
                row['value'] = value
                rows.append(row)
                print(f"[{exp_key}] {param}={value} clusters={row['n_clusters']} holes={row['n_holes']} "
                      f"matched={row['n_matched']}/{row['n_targets']} iou={row['mean_iou']:.3f}", flush=True)
    return rows


def run_runtime(exp_keys, seed=0, verbose=False):
    """Tempo de execução em função do número de pontos N."""
    rows = []
    for exp_key in exp_keys:
        cfg = EXPERIMENTS[exp_key]
        n_values = (1000, 2000, 5000, 10000) if cfg['dim'] == 2 else (1000, 2000, 5000)
        for n in n_values:
            row = evaluate_once(exp_key, seed, n_points=n, verbose=verbose)
            rows.append(row)
            print(f"[{exp_key}] N={n} border={row['time_border_s']:.2f}s "
                  f"classify={row['time_classify_s']:.2f}s total={row['time_total_s']:.2f}s", flush=True)
    return rows


def write_csv(path, rows):
    """Grava uma lista de dicionários em CSV."""
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    for row in rows[1:]:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with open(path, 'w', newline='', encoding='utf-8') as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: (f'{v:.6g}' if isinstance(v, float) else v) for k, v in row.items()})


def _fmt(mean, std, digits=3):
    if isinstance(mean, float) and np.isnan(mean):
        return '--'
    if isinstance(std, float) and np.isnan(std):
        return f'{mean:.{digits}f}'
    return f'{mean:.{digits}f} ± {std:.{digits}f}'


def print_summary(summary):
    """Imprime a tabela agregada em Markdown."""
    print('\n## Resumo por experimento (média ± desvio)\n')
    print('| Exp | Runs | Clusters | Holes | Matched | Match rate | Mean IoU | Precision | Recall | ARI prop | ARI DBSCAN | Tempo (s) |')
    print('|---|---|---|---|---|---|---|---|---|---|---|---|')
    for s in summary:
        print(f"| {s['experiment']} | {s['runs']} | {_fmt(s['n_clusters_mean'], s['n_clusters_std'], 2)} | "
              f"{_fmt(s['n_holes_mean'], s['n_holes_std'], 2)} | "
              f"{_fmt(s['n_matched_mean'], s['n_matched_std'], 2)} | "
              f"{_fmt(s['match_rate_mean'], s['match_rate_std'])} | "
              f"{_fmt(s['mean_iou_mean'], s['mean_iou_std'])} | "
              f"{_fmt(s['mean_precision_mean'], s['mean_precision_std'])} | "
              f"{_fmt(s['mean_recall_mean'], s['mean_recall_std'])} | "
              f"{_fmt(s['ari_proposed_mean'], s['ari_proposed_std'])} | "
              f"{_fmt(s['ari_dbscan_mean'], s['ari_dbscan_std'])} | "
              f"{_fmt(s['time_total_s_mean'], s['time_total_s_std'], 2)} |")


def print_sensitivity(rows):
    """Imprime a tabela de sensibilidade em Markdown."""
    print('\n## Sensibilidade a parâmetros\n')
    print('| Exp | Parâmetro | Valor | Clusters | Holes | Matched | Mean IoU |')
    print('|---|---|---|---|---|---|---|')
    for r in rows:
        print(f"| {r['experiment']} | {r['varied']} | {r['value']} | {r['n_clusters']} | {r['n_holes']} | "
              f"{r['n_matched']}/{r['n_targets']} | {r['mean_iou']:.3f} |")


def print_runtime(rows):
    """Imprime a tabela de tempo de execução em Markdown."""
    print('\n## Tempo de execução\n')
    print('| Exp | N | Border (s) | Classify (s) | Total (s) |')
    print('|---|---|---|---|---|')
    for r in rows:
        print(f"| {r['experiment']} | {r['n_points']} | {r['time_border_s']:.2f} | "
              f"{r['time_classify_s']:.2f} | {r['time_total_s']:.2f} |")


def main():
    parser = argparse.ArgumentParser(description='Avaliação quantitativa do pipeline TDA.')
    parser.add_argument('--experiments', nargs='+', default=list(EXPERIMENTS), choices=list(EXPERIMENTS))
    parser.add_argument('--seeds', type=int, default=5, help='número de sementes por experimento')
    parser.add_argument('--n-points', type=int, default=None, help='sobrescreve N (padrão: valores do artigo)')
    parser.add_argument('--out', default='evaluation_results', help='diretório de saída dos CSVs')
    parser.add_argument('--sensitivity', action='store_true', help='varredura de tau, m e lambda')
    parser.add_argument('--runtime', action='store_true', help='tempo de execução em função de N')
    parser.add_argument('--verbose', action='store_true', help='mostra os prints do pipeline')
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)

    rows = run_seeds(args.experiments, args.seeds, n_points=args.n_points, verbose=args.verbose)
    write_csv(os.path.join(args.out, 'runs.csv'), rows)
    summary = aggregate(rows)
    write_csv(os.path.join(args.out, 'summary.csv'), summary)
    print_summary(summary)

    if args.sensitivity:
        sens = run_sensitivity(args.experiments, seed=0, n_points=args.n_points, verbose=args.verbose)
        write_csv(os.path.join(args.out, 'sensitivity.csv'), sens)
        print_sensitivity(sens)

    if args.runtime:
        rt = run_runtime(args.experiments, seed=0, verbose=args.verbose)
        write_csv(os.path.join(args.out, 'runtime.csv'), rt)
        print_runtime(rt)

    print(f'\nResultados gravados em: {os.path.abspath(args.out)}')


if __name__ == '__main__':
    main()
