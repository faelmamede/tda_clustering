import numpy as np

from scipy.spatial import KDTree

from incoerent_cells_calculator import IncoerentCellsCalculator
from cluster_calculator import ClusterCalculator


class BorderDetect:
    """
    Detecção de bordas com BUSCA ADAPTATIVA (sem raio de busca fixo).

    Para cada célula incoerente c:
        r(c) = sqrt(f_D(c))   -> distância de c ao centro de grid ocupado mais próximo
                                 (f_D = campo de Morse, que guarda a distância AO QUADRADO)
        δ    = λ * Δ          -> "gordura", com Δ = 1 / grid_size (espaçamento da grade)
        R(c) = r(c) + δ       -> raio de busca adaptativo

        A_δ(c) = { s ∈ D_m(P) : ||s - c||_2 <= R(c) }

    Como a bola aberta B(c, r(c)) não contém nenhum ponto de D_m(P), a condição
    inferior r(c) <= ||s - c|| é redundante: basta buscar no raio R(c).

    Para cada região (cluster) de incoerência I_j:
        S_j = U_{c ∈ I_j} A_δ(c)
    """

    def __init__(self, data, grid_size, incoherent_cells_filter, search_margin, is3D=False, coherence_threshold=0.9):
        """
        data         : pontos do dataset (normalizados em [0, 1])
        grid_size    : resolução da grade (m)
        incoherent_cells_filter : filtro das células incoerentes (distância mínima aos dados)
        fat          : λ (adimensional). δ = fat / grid_size
        is3D         : bool
        """
        self.data = np.asarray(data, dtype=float)
        self.grid_size = grid_size
        self.is3D = is3D
        self.search_margin = search_margin
        self.incoerentCellsCalculator = IncoerentCellsCalculator(
            data=self.data, grid_size=grid_size, incoherent_cells_filter=incoherent_cells_filter, is3D=is3D,
            coherence_threshold=coherence_threshold
        )
        self.clusterCalculator = ClusterCalculator()

    def _grid_cells_to_data_points(self, grid_pts, tree_data):
        """
        Mapeia os centros de grid recuperados de volta para os pontos originais
        que caem dentro dessas células (mesmo critério do data2grid:
        distância de Chebyshev <= 1/(2m)).
        """
        if len(grid_pts) == 0:
            return np.empty((0, self.data.shape[1]))

        half_cell = 1.0 / (2 * self.grid_size)
        lists = tree_data.query_ball_point(grid_pts, r=half_cell, p=np.inf)
        non_empty = [l for l in lists if len(l) > 0]
        if not non_empty:
            return np.empty((0, self.data.shape[1]))

        idx = np.unique(np.concatenate(non_empty).astype(int))
        return self.data[idx]

    def _find_borders_adaptive(self, incoherence_cells, morse_values, data_grid):
        if len(incoherence_cells) == 0:
            return {}
        print("\nAgrupando células de baixa coerência...")
        cluster_labels, eps_opt, knn_dists = self.clusterCalculator.cluster(incoherence_cells, k=5)

        # Com amostra insuficiente, os zeros da guarda não representam um grupo.
        if not knn_dists.size or not np.any(cluster_labels >= 0):
            return {}

        # Raio adaptativo por célula
        delta = self.search_margin / self.grid_size     # δ = λ Δ
        r_c = np.sqrt(morse_values)           # r(c) = sqrt(f_D(c))
        R_c = r_c + delta                     # R(c) = r(c) + δ

        tree_grid = KDTree(data_grid)         # D_m(P): centros de grid ocupados
        tree_data = KDTree(self.data)         # pontos originais (para o TDA)

        unique_clusters = sorted([l for l in set(cluster_labels) if l >= 0])
        print(f"Grupos válidos: {unique_clusters}")
        print(f"Busca adaptativa: δ = {self.search_margin} / {self.grid_size} = {delta:.5f}")

        borders = {}

        for cl in unique_clusters:
            mask_cl = cluster_labels == cl
            pts_inc = incoherence_cells[mask_cl]
            radii_cl = R_c[mask_cl]

            # A_δ(c) para cada c do cluster (um raio diferente por célula)
            neighbor_lists = tree_grid.query_ball_point(pts_inc, r=radii_cl)

            non_empty = [nl for nl in neighbor_lists if len(nl) > 0]
            if non_empty:
                grid_idx = np.unique(np.concatenate(non_empty).astype(int))
            else:
                grid_idx = np.array([], dtype=int)

            # S_j = união dos A_δ(c)  (centros de grid)
            pts_grid = data_grid[grid_idx]

            # Pontos originais contidos nessas células
            pts_data = self._grid_cells_to_data_points(pts_grid, tree_data)

            print(f"\n  Cluster {cl}: {pts_inc.shape[0]} células de baixa coerência | "
                  f"{pts_grid.shape[0]} células da grade | {pts_data.shape[0]} pts | "
                  f"r(c) em [{r_c[mask_cl].min():.4f}, {r_c[mask_cl].max():.4f}]")

            borders[cl] = {
                'pts_data': pts_data,   # pontos originais (usados no TDA e nos plots)
                'pts_grid': pts_grid,   # S_j: centros de grid recuperados
                'pts_inc': pts_inc,     # células incoerentes do cluster
                'radii': radii_cl       # R(c) de cada célula incoerente
            }

        return borders

    def get_borders(self):
        incoherence_cells, data_grid, morse_values = self.incoerentCellsCalculator.calculate()
        self.n_incoherent = len(incoherence_cells)
        return self._find_borders_adaptive(incoherence_cells, morse_values, data_grid)
