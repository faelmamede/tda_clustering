"""
Avaliação quantitativa do pipeline de localização de geradores (TDA).

Executa os experimentos do artigo em múltiplas sementes aleatórias e reporta:
  - métricas por gerador (Tabela 1): localização, erro de death e birth, precisão, recall,
    IoU, fração de pontos recuperados e features H1 extras no subconjunto;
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
from scipy.optimize import linear_sum_assignment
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
    'exp1': {'label': 'Two circles', 'dim': 2, 'n_points': 5000, 'm': 100, 'tau': 4.49, 'lam': 2.5},
    'exp2': {'label': 'Three circular voids', 'dim': 2, 'n_points': 5000, 'm': 100, 'tau': 6.32, 'lam': 5.0},
    'exp3': {'label': 'Sierpinski triangle', 'dim': 2, 'n_points': 5000, 'm': 100, 'tau': 4.47, 'lam': 5.0},
    'exp4': {'label': 'Torus (3D)', 'dim': 3, 'n_points': 5000, 'm': 40, 'tau': 4.00, 'lam': 3.0},
}

# Vazios circulares do Exp2: (cx, cy, raio)
VOIDS = [(0.3, 0.3, 0.10), (0.7, 0.4, 0.08), (0.5, 0.7, 0.12)]

# Círculos do Exp1: (cx, cy, raio), com o centro deslocado pela média do ruído U[0, 0.02)
CIRCLES = [(0.26, 0.26, 0.05), (0.41, 0.26, 0.10)]

# Toro do Exp4: centro, raio maior e raio menor
TORUS_CENTER, TORUS_R, TORUS_r = (0.5, 0.5, 0.5), 0.22, 0.08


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


def sierpinski_holes(levels=3):
    """Buracos triangulares do Sierpinski normalizado, como listas de vértices por nível."""
    triangles = [np.array([[0.0, 0.0], [1.0, 0.0], [0.5, 1.0]])]
    holes = []
    for _ in range(levels):
        holes.append([(t + np.roll(t, -1, axis=0)) / 2 for t in triangles])
        triangles = [(t + v) / 2 for t in triangles for v in t]
    return holes


def in_triangle(pts, tri):
    """Máscara dos pontos no interior do triângulo."""
    nxt = np.roll(tri, -1, axis=0)
    side = np.stack([(b[0] - a[0]) * (pts[:, 1] - a[1]) - (b[1] - a[1]) * (pts[:, 0] - a[0])
                     for a, b in zip(tri, nxt)])
    return np.all(side > 0, axis=0) | np.all(side < 0, axis=0)


def triangle_boundary_distance(pts, tri):
    """Distância euclidiana de cada ponto à fronteira do triângulo."""
    dists = []
    for a, b in zip(tri, np.roll(tri, -1, axis=0)):
        t = np.clip((pts - a) @ (b - a) / np.dot(b - a, b - a), 0.0, 1.0)
        dists.append(np.linalg.norm(pts - (a + t[:, None] * (b - a)), axis=1))
    return np.min(dists, axis=0)


def ground_truth_generators(exp_key, pts, features):
    """
    Geradores verdadeiros, na ordem decrescente de death do diagrama original.

    Cada gerador tem um nome (geradores do mesmo nível compartilham o nome), o teste
    'inside' da região vazia e os índices 'gt' dos pontos que a delimitam. Quando o
    gerador é uma faixa ao redor do buraco, sua largura é o birth da feature no
    diagrama original, que não depende dos parâmetros do método (tau, m, lambda).
    """
    def radial(q, cx, cy):
        return np.hypot(q[:, 0] - cx, q[:, 1] - cy)

    gens = []
    if exp_key == 'exp1':
        half = len(pts) // 2
        for i, name, idx in ((1, 'Large circle', np.arange(half, len(pts))),
                             (0, 'Small circle', np.arange(half))):
            cx, cy, r = CIRCLES[i]
            gens.append({'name': name, 'gt': idx,
                         'inside': lambda q, cx=cx, cy=cy, r=r: radial(q, cx, cy) < r})
    elif exp_key == 'exp2':
        for rank, (cx, cy, r) in enumerate(sorted(VOIDS, key=lambda v: -v[2])):
            gens.append({'name': f'Void r={r:.2f}',
                         'gt': np.flatnonzero(radial(pts, cx, cy) - r <= features[rank][0]),
                         'inside': lambda q, cx=cx, cy=cy, r=r: radial(q, cx, cy) < r})
    elif exp_key == 'exp3':
        for level, holes in enumerate(sierpinski_holes(), start=1):
            width = np.mean([b for b, _ in features[len(gens):len(gens) + len(holes)]])
            for tri in holes:
                gens.append({'name': f'Level {level}',
                             'gt': np.flatnonzero(triangle_boundary_distance(pts, tri) <= width),
                             'inside': lambda q, tri=tri: in_triangle(q, tri)})
    elif exp_key == 'exp4':
        cx, cy, cz = TORUS_CENTER
        inner = TORUS_R - TORUS_r
        gens.append({'name': 'Central hole',
                     'gt': np.flatnonzero(radial(pts, cx, cy) - inner <= features[0][0]),
                     'inside': lambda q: radial(q, cx, cy) < inner})
        gens.append({'name': 'Tube', 'gt': np.arange(len(pts)),
                     'inside': lambda q: np.hypot(radial(q, cx, cy) - TORUS_R, q[:, 2] - cz) < TORUS_r})
    return gens


def death_cut(tau, m, dim, homology_dim=1):
    """Death de corte estimado (Eq. death-cut do artigo)."""
    kappa = np.sqrt((homology_dim + 1) / (2.0 * (homology_dim + 2)))
    return (tau / (2.0 * m) + np.sqrt(dim) / (2.0 * m)) / kappa


def h1_features(points, pi_min=0.0):
    """Pares (birth, death) finitos de H1 com persistência >= pi_min, por death decrescente."""
    persistence, _, _ = TDACalculator(points, MAX_EDGE_LENGTH, SPARSE).apply()
    return sorted(((b, d) for dim, (b, d) in persistence
                   if dim == 1 and np.isfinite(b) and np.isfinite(d) and d - b >= pi_min),
                  key=lambda f: -f[1])


def classify_group(group, pi_min=PI_MIN):
    """Mesma classificação de tda_app.classify_border (sem depender da UI)."""
    points = np.asarray(group['pts_data'])
    group['h1'] = h1_features(points, pi_min) if len(points) >= 4 else []
    group['hole_death'] = group['h1'][0][1] if group['h1'] else None
    group['kind'] = 'hole' if group['h1'] else 'NA'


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
    """Índices dos pontos originais recuperados por cada cluster hole (inclui duplicatas)."""
    tree = cKDTree(pts)
    out = {}
    for k, group in holes:
        lists = tree.query_ball_point(group['pts_data'], r=1e-12)
        out[k] = np.unique(np.concatenate([np.asarray(l, dtype=int) for l in lists]))
    return out


def locate_generators(gens, holes):
    """
    Associa a cada gerador o cluster cujas células de baixa coerência estão, em maioria,
    dentro da sua região vazia (None se não houver). Não usa IoU nem death.
    """
    located = []
    for gen in gens:
        best, best_count = None, 0
        for k, group in holes:
            inside = gen['inside'](group['pts_inc'])
            if inside.mean() > 0.5 and inside.sum() > best_count:
                best, best_count = k, inside.sum()
        located.append(best)
    return located


def feature_errors(gens, located, features, groups):
    """
    Erro relativo de death e de birth entre cada feature original e a feature do diagrama
    do cluster localizado com death mais próximo. Entre geradores de mesmo nome, que têm
    deaths equivalentes, a correspondência com as features é a de menor erro total.
    O birth recalculado depende da densidade do subconjunto, por isso pode diferir do
    original mesmo quando o death é preservado.
    """
    death_err = np.full(len(gens), np.nan)
    birth_err = np.full(len(gens), np.nan)
    for name in dict.fromkeys(g['name'] for g in gens):
        members = [i for i, g in enumerate(gens) if g['name'] == name]
        found = [i for i in members if located[i] is not None]
        if not found:
            continue
        cost = np.array([[min(abs(d - features[t][1]) for _, d in groups[located[i]]['h1']) / features[t][1]
                          for t in members] for i in found])
        for r, c in zip(*linear_sum_assignment(cost)):
            i, t = found[r], members[c]
            b_orig, d_orig = features[t]
            b_rec, d_rec = min(groups[located[i]]['h1'], key=lambda f: abs(f[1] - d_orig))
            death_err[i] = abs(d_rec - d_orig) / d_orig
            birth_err[i] = abs(b_rec - b_orig) / b_orig
    return death_err, birth_err


def generator_metrics(pts, gens, features, holes, idx_by_cluster):
    """Uma linha de métricas por gerador (Tabela 1)."""
    groups = dict(holes)
    located = locate_generators(gens, holes)
    errors, birth_errors = feature_errors(gens, located, features, groups)
    rows = []
    for gen, k, err, birth_err in zip(gens, located, errors, birth_errors):
        idx = idx_by_cluster[k] if k is not None else np.array([], dtype=int)
        inter = np.intersect1d(idx, gen['gt']).size
        rows.append({
            'generator': gen['name'],
            'located': int(k is not None),
            'matched': int(err <= MATCH_TOL),
            'death_rel_err': float(err),
            'birth_rel_err': float(birth_err),
            'iou': inter / np.union1d(idx, gen['gt']).size,
            'precision': inter / len(idx) if len(idx) else 0.0,
            'recall': inter / len(gen['gt']),
            'recovered_frac': len(idx) / len(pts) if k is not None else float('nan'),
            'gt_frac': len(gen['gt']) / len(pts),
            'extra_h1': len(groups[k]['h1']) - 1 if k is not None else float('nan'),
        })
    return rows


def partition_labels(pts, holes, idx_by_cluster):
    """
    Partição induzida pelos subconjuntos recuperados (-1 = não recuperado). Um ponto em
    mais de um subconjunto fica com a região mais próxima, isto é, a de menor
    ||p - c|| - R(c) entre suas células c; o resultado não depende da ordem dos clusters.
    """
    labels = np.full(len(pts), -1)
    best = np.full(len(pts), np.inf)
    for k, group in holes:
        idx = idx_by_cluster[k]
        diff = pts[idx][:, None, :] - group['pts_inc'][None, :, :]
        excess = (np.linalg.norm(diff, axis=2) - group['radii']).min(axis=1)
        closer = excess < best[idx]
        labels[idx[closer]] = k
        best[idx[closer]] = excess[closer]
    return labels


def clustering_metrics(pts, holes, idx_by_cluster, gt_labels):
    """ARI/NMI do agrupamento proposto e do DBSCAN contra os rótulos verdadeiros."""
    pred = partition_labels(pts, holes, idx_by_cluster)
    ari_prop = adjusted_rand_score(gt_labels, pred)
    nmi_prop = normalized_mutual_info_score(gt_labels, pred)

    db_labels, eps, _ = ClusterCalculator().cluster(pts)
    ari_db = adjusted_rand_score(gt_labels, db_labels)
    nmi_db = normalized_mutual_info_score(gt_labels, db_labels)
    return ari_prop, nmi_prop, ari_db, nmi_db, eps


def evaluate_once(exp_key, seed, n_points=None, params_override=None, verbose=False):
    """Roda um experimento em uma semente; devolve as métricas da execução e as de cada gerador."""
    cfg = EXPERIMENTS[exp_key]
    n_points = int(n_points or cfg['n_points'])
    params = {'m': cfg['m'], 'tau': cfg['tau'], 'lam': cfg['lam']}
    if params_override:
        params.update(params_override)
    is3D = cfg['dim'] == 3

    with quiet(not verbose):
        pts = build_dataset(exp_key, seed, n_points)
        features = h1_features(pts)
        borders, t_border, t_class = run_pipeline(pts, params, is3D)
        gens = ground_truth_generators(exp_key, pts, features)
        gt_labels = ground_truth_labels(exp_key, pts)

    holes = [(k, g) for k, g in borders.items() if g['kind'] == 'hole']
    idx_by_cluster = recovered_indices(pts, holes)
    gen_rows = generator_metrics(pts, gens, features, holes, idx_by_cluster)
    n_matched = sum(g['matched'] for g in gen_rows)
    errors = [g['death_rel_err'] for g in gen_rows if g['located']]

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
        'n_targets': len(gens),
        'n_matched': n_matched,
        'match_rate': n_matched / len(gens),
        'mean_rel_err': float(np.mean(errors)) if errors else float('nan'),
        'n_points_recovered': int(len(np.unique(np.concatenate(list(idx_by_cluster.values())))) if idx_by_cluster else 0),
        'time_border_s': t_border,
        'time_classify_s': t_class,
        'time_total_s': t_border + t_class,
    }

    scored = [g for g in gen_rows if g['gt_frac'] < 1.0]
    row['mean_iou'] = float(np.mean([g['iou'] for g in scored]))
    row['min_iou'] = float(np.min([g['iou'] for g in scored]))
    row['mean_precision'] = float(np.mean([g['precision'] for g in scored]))
    row['mean_recall'] = float(np.mean([g['recall'] for g in scored]))

    if gt_labels is not None:
        with quiet(not verbose):
            ari_p, nmi_p, ari_d, nmi_d, eps = clustering_metrics(pts, holes, idx_by_cluster, gt_labels)
        row['ari_proposed'] = ari_p
        row['nmi_proposed'] = nmi_p
        row['ari_dbscan'] = ari_d
        row['nmi_dbscan'] = nmi_d
        row['dbscan_eps'] = eps
    else:
        row['ari_proposed'] = row['nmi_proposed'] = row['ari_dbscan'] = row['nmi_dbscan'] = float('nan')
        row['dbscan_eps'] = float('nan')

    keys = {k: row[k] for k in ('experiment', 'seed', 'n_points', 'm', 'tau', 'lam')}
    return row, [{**keys, **g} for g in gen_rows]


def run_seeds(exp_keys, seeds, n_points=None, verbose=False):
    """Executa cada experimento em várias sementes; devolve linhas por execução e por gerador."""
    rows, gen_rows = [], []
    for exp_key in exp_keys:
        for seed in range(seeds):
            t0 = time.perf_counter()
            row, gens = evaluate_once(exp_key, seed, n_points=n_points, verbose=verbose)
            rows.append(row)
            gen_rows.extend(gens)
            print(f"[{exp_key}] seed={seed} clusters={row['n_clusters']} holes={row['n_holes']} "
                  f"matched={row['n_matched']}/{row['n_targets']} iou={row['mean_iou']:.3f} "
                  f"({time.perf_counter() - t0:.1f}s)", flush=True)
    return rows, gen_rows


def aggregate_generators(gen_rows):
    """Média e desvio padrão das métricas por gerador (Tabela 1)."""
    groups = {}
    for row in gen_rows:
        groups.setdefault((row['experiment'], row['generator']), []).append(row)

    keys = ('located', 'matched', 'death_rel_err', 'birth_rel_err', 'iou', 'precision', 'recall',
            'recovered_frac', 'gt_frac', 'extra_h1')
    table = []
    for (exp_key, name), rs in groups.items():
        entry = {'experiment': exp_key, 'generator': name, 'instances': len(rs)}
        for key in keys:
            vals = np.array([r[key] for r in rs], dtype=float)
            vals = vals[~np.isnan(vals)]
            entry[key + '_mean'] = float(vals.mean()) if vals.size else float('nan')
            entry[key + '_std'] = float(vals.std()) if vals.size else float('nan')
        table.append(entry)
    return table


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
                row, _ = evaluate_once(exp_key, seed, n_points=n_points, params_override=params, verbose=verbose)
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
            row, _ = evaluate_once(exp_key, seed, n_points=n, verbose=verbose)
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


def print_generators(table):
    """Imprime a Tabela 1 (localização por gerador) em Markdown."""
    print('\n## Tabela 1: localização por gerador (média ± desvio)\n')
    print('| Exp | Gerador | n | Localizados | Casados | Erro death (%) | Erro birth (%) | IoU | Precision | Recall | '
          'Recuperados (%) | Verdadeiros (%) | H1 extras |')
    print('|---|---|---|---|---|---|---|---|---|---|---|---|---|')
    for t in table:
        def pct(key):
            return _fmt(100 * t[key + '_mean'], 100 * t[key + '_std'], 1)
        print(f"| {t['experiment']} | {t['generator']} | {t['instances']} | "
              f"{t['located_mean']:.3f} | {t['matched_mean']:.3f} | {pct('death_rel_err')} | "
              f"{pct('birth_rel_err')} | "
              f"{_fmt(t['iou_mean'], t['iou_std'])} | {_fmt(t['precision_mean'], t['precision_std'])} | "
              f"{_fmt(t['recall_mean'], t['recall_std'])} | {pct('recovered_frac')} | {pct('gt_frac')} | "
              f"{_fmt(t['extra_h1_mean'], t['extra_h1_std'], 2)} |")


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

    rows, gen_rows = run_seeds(args.experiments, args.seeds, n_points=args.n_points, verbose=args.verbose)
    write_csv(os.path.join(args.out, 'runs.csv'), rows)
    summary = aggregate(rows)
    write_csv(os.path.join(args.out, 'summary.csv'), summary)
    print_summary(summary)
    write_csv(os.path.join(args.out, 'generators.csv'), gen_rows)
    table = aggregate_generators(gen_rows)
    write_csv(os.path.join(args.out, 'table1.csv'), table)
    print_generators(table)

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
