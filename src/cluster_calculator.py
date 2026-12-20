import numpy as np

from sklearn.cluster import DBSCAN
from sklearn.neighbors import NearestNeighbors

class ClusterCalculator:
    def _calibrate_eps(self, points, k=5):
        if len(points) < k + 1:
            return 0.0, np.array([])
        nbrs = NearestNeighbors(n_neighbors=k).fit(points)
        distances, _ = nbrs.kneighbors(points)
        knn_dists = np.sort(distances[:, k-1])[::-1]

        # Detecta cotovelo: maior diferença de segunda derivada
        d2 = np.diff(np.diff(knn_dists))
        elbow_idx = np.argmax(np.abs(d2)) + 1
        eps_opt = knn_dists[elbow_idx]
        return eps_opt, knn_dists

    def cluster(self, pts, k=5):
        if len(pts) < k + 1:
            print(f"Aviso: apenas {len(pts)} pontos; são necessários {k + 1} para o agrupamento.")
            return np.zeros(len(pts), dtype=int), 0.0, np.array([])
        eps_opt, knn_dists = self._calibrate_eps(pts, k=k)
        print(f"eps calibrado automaticamente: {eps_opt:.5f}")

        db = DBSCAN(eps=eps_opt, min_samples=3).fit(pts)
        labels = db.labels_
        n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
        print(f"Grupos encontrados: {n_clusters}  |  Ruído: {(labels == -1).sum()} pts")
        return labels, eps_opt, knn_dists
