import threading
import ttkbootstrap as tb
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

import numpy as np

import tkinter as tk
from tkinter import messagebox
from tkinter import ttk

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure

from border_detect import BorderDetect
from cluster_calculator import ClusterCalculator
from dataset_generator_2d import DatasetGenerator2D
from dataset_generator_3d import DatasetGenerator3D
from tda_calculator import TDACalculator
import my_constants


# ---------------------------------------------------------------------------
# Ponte entre o INCOHERENT_CELLS_FILTER e o diagrama de persistência
#
# Raio efetivo do filtro (unidades normalizadas, as mesmas do diagrama):
#     r = filtro / (2m)          -> filtro/2 é o raio em células de grade
#
# Um buraco cujo ponto mais profundo está a distância rho dos dados:
#   - mantém o ponto mais profundo se r < rho - 2*eps  (retenção garantida)
#   - não mantém nenhuma célula se r >= rho + eps
# com eps = sqrt(d)/(2m) (d = dimensão ambiente, erro de discretização).
# Para um buraco aproximadamente redondo, rho ~ kappa * death, com
# kappa = sqrt((k+1) / (2(k+2))) (k = dimensão da homologia; para H1, kappa = 1/sqrt(3)
# em 2D e em 3D). Logo o limite superior de retenção é
#     death_corte = (r + eps) / kappa
# H1 com death acima dessa linha são garantidamente retidas; abaixo de
# (r - eps)/kappa são garantidamente descartadas; entre as duas há uma zona de transição.
# É uma ESTIMATIVA: forma do buraco (elipse), SPARSE e cobertura dos pontos
# deslocam o corte real, por isso convém deixar folga abaixo da classe de interesse.
# ---------------------------------------------------------------------------
def _kappa(homology_dim=1):
    return np.sqrt((homology_dim + 1) / (2.0 * (homology_dim + 2)))


def filter_to_death_cut(inc_filter, m, dim, homology_dim=1):
    r = inc_filter / (2.0 * m)
    eps = np.sqrt(dim) / (2.0 * m)
    return (r + eps) / _kappa(homology_dim)


def death_cut_to_filter(death, m, dim, homology_dim=1):
    eps = np.sqrt(dim) / (2.0 * m)
    r = max(_kappa(homology_dim) * death - eps, 0.0)
    return 2.0 * m * r


def classify_border(group, max_edge_length, sparse, pi_min):
    """Classifica o grupo pela maior morte de H1 finita com persistência significativa."""
    points = np.asarray(group['pts_data'])
    death = None
    if len(points) >= 4:
        persistence, _, _ = TDACalculator(points, max_edge_length, sparse).apply()
        death = max((d for dim, (b, d) in persistence
                     if dim == 1 and np.isfinite(d) and np.isfinite(b) and d - b >= pi_min),
                    default=None)
    group['hole_death'] = death
    group['kind'] = 'hole' if death is not None else 'NA'


class TopologicalDataAnalysisApplication:
    def _plot_groups(self, groups, axis, *, borders=False):
        """Desenha os pontos compartilhados em cinza primeiro para preservar as bordas."""
        seen = set()
        for i, group in sorted(enumerate(groups), key=lambda item: item[1]['kind'] == 'hole'):
            hole = group['kind'] == 'hole'
            color = ('black' if borders else plt.cm.hsv(i / len(groups))) if hole else 'gray'
            name = f'border_{i}' if hole else 'NA'
            if borders:
                name = 'border' if hole else 'NA'
                inc_name = 'low-coherence' if hole else '_nolegend_'
                axis.scatter(*group['pts_inc'].T, color='blue' if hole else 'gray', s=0.3,
                             label=inc_name if inc_name not in seen else '_nolegend_')
                seen.add(inc_name)
            axis.scatter(*group['pts_data'].T, color=color, s=0.5,
                         label=name if name not in seen else '_nolegend_')
            seen.add(name)
        if seen:
            axis.legend(markerscale=7, fontsize=8, loc='upper right')
        if borders:
            axis.set_xlabel('X')
            axis.set_ylabel('Y')
            if self.DATASET_DIMENSION == '3D':
                axis.set_zlabel('Z')

    def plot_points(self, points, axes, show_grid=False):
        if self.DATASET_DIMENSION == '2D':
            points = np.array(points)
            axes.scatter(points[:,0], points[:,1], color='black', s=0.5)
            axes.set_xlabel('X')
            axes.set_ylabel('Y')
        else:
            points = np.array(points)
            axes.scatter(points[:,0], points[:,1], points[:,2], color='black', s=0.5)
            axes.set_xlabel('X')
            axes.set_ylabel('Y')
            axes.set_zlabel('Z')

    def plot_persistence_diagram(self, persistence, axes, x_lim=None, y_lim=None):
        data = [(p[0], p[1][0], p[1][1]) for p in persistence]
        arr = np.array(data)

        dims = arr[:, 0]
        births = arr[:, 1]
        deaths = arr[:, 2]

        inf_mask = (deaths == np.inf)
        finite_deaths = deaths[~inf_mask]
        max_val = np.max(finite_deaths) * 1.1 if finite_deaths.size > 0 else 1.0
        inf_y = max_val * 1.02
        deaths_plot = np.where(inf_mask, inf_y, deaths)

        config = {
            0: {'color': 'red', 'label': 'H0'},
            1: {'color': 'blue', 'label': 'H1'},
            2: {'color': 'green', 'label': 'H2'}
        }

        for d in sorted(np.unique(dims)):
            if d in config:
                mask = (dims == d)

                finite = mask & ~inf_mask
                if finite.any():
                    axes.scatter(births[finite], deaths_plot[finite],
                            color=config[d]['color'],
                            label=config[d]['label'],
                            alpha=0.6, s=30, edgecolors='none')

                inf_pts = mask & inf_mask
                if inf_pts.any():
                    label = config[d]['label'] if not finite.any() else '_nolegend_'
                    axes.scatter(births[inf_pts], deaths_plot[inf_pts],
                            color=config[d]['color'],
                            label=label,
                            alpha=0.6, s=30, edgecolors='none', marker='D')

        if inf_mask.any():
            lim_max_line = max_val * 1.05
            axes.axhline(y=inf_y, color='gray', linestyle='--', linewidth=1, alpha=0.8, label='∞')
            axes.text(lim_max_line * 0.01, inf_y, '∞', va='bottom', ha='left',
                    fontsize=11, color='gray')

        lims = [0, max_val * 1.05]
        axes.plot(lims, lims, 'k--', alpha=0.6, lw=1)

        if (x_lim is None) and (y_lim is None):
            x_lim = lims
            y_lim = [lims[0], inf_y * 1.03]

        axes.set_xlim(x_lim)
        axes.set_ylim(y_lim)
        axes.set_xlabel('Birth')
        axes.set_ylabel('Death')
        axes.legend(loc='lower right')
        axes.grid(True, linestyle=':', alpha=0.5)

        return x_lim, y_lim

    def plot_clusters(self, topological_cluster, dbscan_cluster, axes):
        ax_cluster_custom, ax_cluster_dbscan = axes

        self._plot_groups(list(topological_cluster.values()), ax_cluster_custom)
        ax_cluster_custom.set_aspect('equal')
        
        unique_dbscan_clusters = sorted(dbscan_cluster.keys())
        colors = [plt.cm.hsv(i / len(unique_dbscan_clusters)) for i in range(len(unique_dbscan_clusters))]

        for i, cl in enumerate(unique_dbscan_clusters):
            pts = dbscan_cluster[cl]

            if self.DATASET_DIMENSION == '2D':
                ax_cluster_dbscan.scatter(pts[:, 0], pts[:, 1], color=colors[i], s=0.5)
            else:
                ax_cluster_dbscan.scatter(pts[:, 0], pts[:, 1], pts[:, 2], color=colors[i], s=0.5)

        ax_cluster_dbscan.set_aspect('equal')

    def get_params_from_ui_fields(self):
        self.DATASET_DIMENSION = self.var_dataset_dimension.get()
        self.GRAPH_TYPE = self.var_graph_type.get()
        self.N_RAMDOM_SAMPLES = self.var_n_ramdom_samples.get()

        self.GRID_SIZE = int(self.var_grid_size.get())
        self.MAX_EDGE_LENGTH = float(self.var_max_edge_length.get())
        self.SPARSE = float(self.var_sparse.get())
        self.MIN_PERSISTENCE = float(self.var_min_persistence.get())
        if not np.isfinite(self.MIN_PERSISTENCE) or self.MIN_PERSISTENCE < 0:
            raise ValueError("A persistência mínima deve ser finita e não negativa.")
        self.SELECTED_CLUSTER = self.var_selected_cluster.get()
        self.INCOHERENT_CELLS_FILTER = float(self.var_incoherent_cells_filter.get())
        self.COHERENCE_THRESHOLD = float(self.var_coherence_threshold.get())
        self.SEARCH_MARGIN = float(self.var_search_margin.get())

        print(f"DATASET DIMENSION: {self.DATASET_DIMENSION} | GRAPH: {self.GRAPH_TYPE}")
        print(f"N_RAMDOM_SAMPLES: {self.N_RAMDOM_SAMPLES}")

        print(f"GRID_SIZE: {self.GRID_SIZE}")
        print(f"SELECTED_CLUSTER: {self.SELECTED_CLUSTER}")
        print(f"INCOHERENT_CELLS_FILTER: {self.INCOHERENT_CELLS_FILTER}")
        print(f"COHERENCE_THRESHOLD: {self.COHERENCE_THRESHOLD}")
        print(f"SEARCH_MARGIN (lambda): {self.SEARCH_MARGIN}")

        print(f"MAX_EDGE_LENGTH: {self.MAX_EDGE_LENGTH}")
        print(f"SPARSE: {self.SPARSE}")
    
    def handle_dataset_generation(self, on_done=None):
        print("\n#################################################")
        print("\nGENERATING NEW DATASET... \n")

        self.persistence = None
        self._cut_changed()
        ax_pts, ax_pd = self.axes_dataset
        ax_pts.clear()
        ax_pd.clear()

        try:
            self.get_params_from_ui_fields()
        except ValueError:
            messagebox.showwarning("Parâmetros inválidos", "Confira os campos numéricos. A persistência mínima deve ser finita e não negativa.")
            return

        # Captura os parâmetros necessários para a thread (evita race condition)
        dimension   = self.DATASET_DIMENSION
        graph_type  = self.GRAPH_TYPE
        n_samples   = self.N_RAMDOM_SAMPLES
        # O diagrama é a referência do operador: usa os mesmos parâmetros TDA da UI
        tda_params  = (self.MAX_EDGE_LENGTH, self.SPARSE)

        self._start_loading("Generating dataset...")

        def _work():
            gen2d = DatasetGenerator2D(N_POINTS_RANDOM_SAMPLE=n_samples)
            gen3d = DatasetGenerator3D(N_POINTS_RANDOM_SAMPLE=n_samples)
            dataset = gen2d.generate_dataset(graph_type) if dimension == '2D' else gen3d.generate_dataset(graph_type)
            persistence, _, _ = TDACalculator(dataset, *tda_params).apply()
            return dataset, persistence

        def _done(result, error):
            self._stop_loading()
            if error:
                messagebox.showerror("Error", f"Error generating dataset:\n{error}")
                return
            dataset, persistence = result
            self.dataset = dataset
            self.persistence = persistence
            self.plot_points(dataset, ax_pts)
            self.x_lim, self.y_lim = self.plot_persistence_diagram(persistence, ax_pd)
            self._cut_line = None
            self.update_filter_cut_line()

            # Encadeia a próxima etapa (ex.: análise de borda na inicialização)
            if callable(on_done):
                on_done()

        self._run_threaded(_work, _done)
    
    def handle_find_borders(self):
        print("\n#################################################")
        print("\nFINDING TOPOLOGICAL BORDERS...\n")

        self.var_cut_warning.set("")
        revision = self._cut_revision
        self._border_cut_line = None
        self._border_cut = None
        ax_pts, ax_pd = self.axes_tda_border
        ax_pts.clear()
        ax_pd.clear()

        try:
            self.get_params_from_ui_fields()
        except ValueError:
            messagebox.showwarning("Parâmetros inválidos", "Confira os campos numéricos. A persistência mínima deve ser finita e não negativa.")
            return

        if getattr(self, 'dataset', None) is None:
            messagebox.showwarning("No dataset", "Generate a dataset before running the border analysis.")
            return

        # Captura parâmetros e dataset antes de entrar na thread
        dataset             = self.dataset
        grid_size           = self.GRID_SIZE
        inc_filter          = self.INCOHERENT_CELLS_FILTER
        search_margin       = self.SEARCH_MARGIN
        coherence           = self.COHERENCE_THRESHOLD
        is3D                = self.DATASET_DIMENSION == '3D'
        selected_cluster    = self.SELECTED_CLUSTER
        pi_min = self.MIN_PERSISTENCE
        tda_params          = (self.MAX_EDGE_LENGTH, self.SPARSE)

        self._start_loading("Finding topological borders...")

        def _work():
            topological_borders = BorderDetect(
                data=dataset,
                grid_size=grid_size,
                incoherent_cells_filter=inc_filter,
                search_margin=search_margin,
                is3D=is3D,
                coherence_threshold=coherence
            ).get_borders()

            for group in topological_borders.values():
                classify_border(group, *tda_params, pi_min)
            holes = sum(group['kind'] == 'hole' for group in topological_borders.values())
            cluster_labels, _, _ = ClusterCalculator().cluster(pts=dataset)

            out = {'borders': topological_borders, 'labels': cluster_labels,
                   'error': None, 'warnings': [], 'to_plot': [], 'selected': [], 'persistence': None,
                   'n_holes': holes, 'n_NA': len(topological_borders) - holes}

            if len(topological_borders) == 0:
                out['error'] = ("No border was found",
                                "No border was found! Change the parameters and try again!")
                return out

            if selected_cluster == '0..n':
                ids = list(range(len(topological_borders)))
            else:
                ids = [int(i) for i in selected_cluster.split(',')]

            for id in ids:
                if id >= len(topological_borders):
                    out['error'] = ("Invalid cluster", f"The {id} cluster do not exist.")
                    return out
                pts_data = topological_borders[id]['pts_data']
                if selected_cluster != '0..n' and len(pts_data) == 0:
                    out['warnings'].append(("Invalid cluster",
                                            f"The {id} cluster {id} only has low-coherence cells."))
                out['selected'].append(topological_borders[id])
                out['to_plot'].extend(pts_data)

            if len(out['to_plot']) == 0:
                out['error'] = ("No points", "The selected clusters did not recover any data point.")
                return out

            print("\nTOPOLOGICAL CLUSTERS SELECTED, PREPARE TO RUN TDA...\n")
            out['persistence'], _, _ = TDACalculator(out['to_plot'], *tda_params).apply()
            return out

        def _done(result, error):
            self._stop_loading()
            if error:
                messagebox.showerror("Error", f"Error finding borders:\n{error}")
                return

            topological_borders = result['borders']
            cluster_labels      = result['labels']

            count = len(topological_borders)
            holes, missing = result['n_holes'], result['n_NA']
            hole_text = '1 border' if holes == 1 else f'{holes} borders'
            sep_text = '1 NA' if missing == 1 else f'{missing} NA'
            self.var_found_clusters.set(f"Clusters: {count} ({hole_text}, {sep_text})")
            cut = filter_to_death_cut(inc_filter, grid_size, 3 if is3D else 2)
            if revision == self._cut_revision and self.persistence is not None:
                self._show_cut_warning(holes, inc_filter, cut, missing)

            if result['error']:
                messagebox.showerror(*result['error'])
                return

            for w in result['warnings']:
                messagebox.showerror(*w)

            self._plot_groups(result['selected'], ax_pts, borders=True)
            self.plot_persistence_diagram(result['persistence'], ax_pd, self.x_lim, self.y_lim)
            # Mesma linha de corte no diagrama das bordas, para comparar com o do dataset
            if revision == self._cut_revision:
                self._border_cut = cut
                self._draw_cut_lines(cut)
            self.plot_borders_canvas.draw()

            ax_custom_cluster, ax_dbscan_cluster = self.axes_cluster_dbscan_compare
            ax_custom_cluster.clear()
            ax_dbscan_cluster.clear()

            unique_dbscan = sorted([l for l in set(cluster_labels) if l >= 0])
            dbscan_cluster = {cl: dataset[cluster_labels == cl] for cl in unique_dbscan}

            self.plot_clusters(topological_cluster=topological_borders,
                               dbscan_cluster=dbscan_cluster,
                               axes=self.axes_cluster_dbscan_compare)
            self.plot_cluster_dbscan_compare_canvas.draw()

        self._run_threaded(_work, _done)

    def change_dataset_dimension(self, event):
        self.DATASET_DIMENSION = self.var_dataset_dimension.get()  
        self.persistence = None  # o diagrama anterior não vale para a nova dimensão
  
        if self.DATASET_DIMENSION == '2D':  
            self.GRID_SIZE = 101  
            self.INCOHERENT_CELLS_FILTER = 4.49   # mesmo raio do antigo 0.1 (r ~ 0.0222)
            self.SEARCH_MARGIN = 1
            
            self.graph_type_box.config(values=my_constants.DATASET_2D_LIST)  
            self.var_graph_type.set(my_constants.DATASET_2D_LIST[0])  
        else:  
            self.GRID_SIZE = 41 
            self.INCOHERENT_CELLS_FILTER = 4.05   # mesmo raio do antigo 0.2 (r ~ 0.0494)
            self.SEARCH_MARGIN = 1
            
            self.graph_type_box.config(values=my_constants.DATASET_3D_LIST)  
            self.var_graph_type.set(my_constants.DATASET_3D_LIST[0])
        
        self.var_grid_size.set(str(self.GRID_SIZE))
        self.var_incoherent_cells_filter.set(str(self.INCOHERENT_CELLS_FILTER))
        self.var_search_margin.set(str(self.SEARCH_MARGIN))

        self.reload_dataset_canvas()
        self.reload_borders_canvas()
        self.reload_cluster_compare_dbscan_canvas()

    def set_control_frame(self):
        self.control_frame = ttk.Frame(self.content_frame, padding="10")
        self.control_frame.pack(side=tk.TOP, fill=tk.X)

        self.PAD = dict(padx=6, pady=4)

        dataset_frame = ttk.LabelFrame(self.control_frame, text="Dataset Params", padding="6")
        dataset_frame.pack(side=tk.TOP, fill=tk.X, padx=5, pady=(0, 4))

        ttk.Label(dataset_frame, text="DIMENSION:").pack(side=tk.LEFT, **self.PAD)
        self.var_dataset_dimension = tk.StringVar(value=my_constants.DEFAULT_DATASET_DIMENSION)
        dataset_dimension_box = ttk.Combobox(dataset_frame, textvariable=self.var_dataset_dimension,
                                            values=["2D", "3D"], width=5)
        dataset_dimension_box.bind("<<ComboboxSelected>>", self.change_dataset_dimension)
        dataset_dimension_box.pack(side=tk.LEFT, **self.PAD)

        ttk.Separator(dataset_frame, orient=tk.VERTICAL).pack(side=tk.LEFT, fill=tk.Y, padx=8, pady=2)

        self.graph_type_label = ttk.Label(dataset_frame, text="GRAPH TYPE:")
        self.graph_type_label.pack(side=tk.LEFT, **self.PAD)
        self.var_graph_type = tk.StringVar(value=my_constants.DEFAULT_GRAPH_TYPE)
        self.graph_type_box = ttk.Combobox(dataset_frame, textvariable=self.var_graph_type,
                                            values=my_constants.DATASET_2D_LIST, width=14)
        self.graph_type_box.pack(side=tk.LEFT, **self.PAD)

        ttk.Separator(dataset_frame, orient=tk.VERTICAL).pack(side=tk.LEFT, fill=tk.Y, padx=8, pady=2)

        ttk.Label(dataset_frame, text="N SAMPLES:").pack(side=tk.LEFT, **self.PAD)
        self.var_n_ramdom_samples = tk.StringVar(value=my_constants.DAFAULT_N_POINTS_RANDOM_SAMPLE)
        ttk.Entry(dataset_frame, textvariable=self.var_n_ramdom_samples, width=8).pack(side=tk.LEFT, **self.PAD)

        self._btn_generate = ttk.Button(dataset_frame, text="Generate Dataset",
                                         command=self.handle_dataset_generation, width=16)
        self._btn_generate.pack(side=tk.RIGHT, padx=8, pady=4)

        ###################################################
        # ROW 1: BORDERS PARAMS
        ###################################################
        borders_frame = ttk.LabelFrame(self.control_frame, text="Border Params", padding="6")
        borders_frame.pack(side=tk.TOP, fill=tk.X, padx=5, pady=(0, 4))

        # GRID SIZE
        self.grid_label = ttk.Label(borders_frame, text="GRID SIZE:")
        self.grid_label.pack(side=tk.LEFT, **self.PAD)
        self.var_grid_size = tk.StringVar(value=my_constants.DEFAULT_GRID_SIZE)
        self.grid_entry = ttk.Entry(borders_frame, textvariable=self.var_grid_size, width=6)
        self.grid_entry.pack(side=tk.LEFT, **self.PAD)

        ttk.Separator(borders_frame, orient=tk.VERTICAL).pack(side=tk.LEFT, fill=tk.Y, padx=8, pady=2)

        # SELECTED CLUSTER
        ttk.Label(borders_frame, text="SELECTED CLUSTER:").pack(side=tk.LEFT, **self.PAD)
        self.var_selected_cluster = tk.StringVar(value=my_constants.DEFAULT_SELECTED_CLUSTER)
        ttk.Entry(borders_frame, textvariable=self.var_selected_cluster, width=6).pack(side=tk.LEFT, **self.PAD)

        ttk.Separator(borders_frame, orient=tk.VERTICAL).pack(side=tk.LEFT, fill=tk.Y, padx=8, pady=2)

        # INCOHERENT CELLS FILTER: distância mínima aos dados para uma célula incoerente ser considerada
        self.incoherent_cells_filter_label = ttk.Label(borders_frame, text="INCOHERENT CELLS FILTER:")
        self.incoherent_cells_filter_label.pack(side=tk.LEFT, **self.PAD)
        self.var_incoherent_cells_filter = tk.StringVar(value=my_constants.DEFAULT_INCOHERENT_CELLS_FILTER)
        self.incoherent_cells_filter_entry = ttk.Entry(borders_frame, textvariable=self.var_incoherent_cells_filter, width=6)
        self.incoherent_cells_filter_entry.pack(side=tk.LEFT, **self.PAD)

        ttk.Separator(borders_frame, orient=tk.VERTICAL).pack(side=tk.LEFT, fill=tk.Y, padx=8, pady=2)

        # SEARCH MARGIN (λ): margem extra somada ao raio adaptativo -> R(c) = sqrt(morse(c)) + λ / GRID_SIZE
        self.search_margin_label = ttk.Label(borders_frame, text="SEARCH MARGIN (λ):")
        self.search_margin_label.pack(side=tk.LEFT, **self.PAD)
        self.var_search_margin = tk.StringVar(value=my_constants.DEFAULT_SEARCH_MARGIN)
        self.search_margin_entry = ttk.Entry(borders_frame, textvariable=self.var_search_margin, width=6)
        self.search_margin_entry.pack(side=tk.LEFT, **self.PAD)

        ttk.Separator(borders_frame, orient=tk.VERTICAL).pack(side=tk.LEFT, fill=tk.Y, padx=8, pady=2)

        # COHERENCE THRESHOLD: células com coerência <= limiar são candidatas (antes fixo em 0.9)
        ttk.Label(borders_frame, text="COHERENCE THRESHOLD:").pack(side=tk.LEFT, **self.PAD)
        self.var_coherence_threshold = tk.StringVar(value=my_constants.DEFAULT_COHERENCE_THRESHOLD)
        ttk.Entry(borders_frame, textvariable=self.var_coherence_threshold, width=6).pack(side=tk.LEFT, **self.PAD)

        self.var_found_clusters = tk.StringVar(value="")
        self.found_clusteres_label = ttk.Label(self.control_frame, textvariable=self.var_found_clusters)
        self.found_clusteres_label.pack(side=tk.TOP, fill=tk.X, padx=11)

        # Leitura do filtro em termos do diagrama (atualizada ao digitar ou clicar no diagrama)
        filter_info_frame = ttk.Frame(self.control_frame)
        filter_info_frame.pack(side=tk.TOP, fill=tk.X, padx=5)
        self._cut_revision = 0
        self._border_cut = self._border_cut_line = None
        self.var_show_cut_line = tk.BooleanVar(value=True)
        self.show_cut_line_check = ttk.Checkbutton(
            filter_info_frame, text="SHOW CUT LINE", variable=self.var_show_cut_line,
            command=self.update_filter_cut_line)
        self.show_cut_line_check.pack(side=tk.LEFT, **self.PAD)
        self.var_cut_warning = tk.StringVar(value="")
        self.cut_warning_label = ttk.Label(self.control_frame, textvariable=self.var_cut_warning,
                                           wraplength=900)
        self.cut_warning_label.pack(side=tk.TOP, fill=tk.X, padx=11)
        self.var_filter_info = tk.StringVar(value="")
        ttk.Label(filter_info_frame, textvariable=self.var_filter_info, foreground="darkorange", wraplength=800).pack(side=tk.LEFT, **self.PAD)

        self.var_incoherent_cells_filter.trace_add("write", self._cut_changed)
        self.var_grid_size.trace_add("write", self._cut_changed)

        ###################################################
        # ROW 2: TDA PARAMS
        ###################################################
        tda_frame = ttk.LabelFrame(self.control_frame, text="TDA Params", padding="6")
        tda_frame.pack(side=tk.TOP, fill=tk.X, padx=5, pady=(0, 4))

        # MAX EDGE LENGTH
        ttk.Label(tda_frame, text="MAX EDGE LENGTH:").pack(side=tk.LEFT, **self.PAD)
        self.var_max_edge_length = tk.StringVar(value=my_constants.DEFAULT_MAX_EDGE_LENGTH)
        ttk.Entry(tda_frame, textvariable=self.var_max_edge_length, width=6).pack(side=tk.LEFT, **self.PAD)

        ttk.Separator(tda_frame, orient=tk.VERTICAL).pack(side=tk.LEFT, fill=tk.Y, padx=8, pady=2)

        # SPARSE
        ttk.Label(tda_frame, text="SPARSE:").pack(side=tk.LEFT, **self.PAD)
        self.var_sparse = tk.StringVar(value=my_constants.DEFAULT_SPARSE)
        ttk.Entry(tda_frame, textvariable=self.var_sparse, width=6).pack(side=tk.LEFT, **self.PAD)

        # Limiar que separa um buraco real do ruído ao classificar cada grupo.
        ttk.Separator(tda_frame, orient=tk.VERTICAL).pack(side=tk.LEFT, fill=tk.Y, padx=8, pady=2)
        ttk.Label(tda_frame, text="MIN PERSISTENCE (π_min)").pack(side=tk.LEFT, **self.PAD)
        self.var_min_persistence = tk.StringVar(value=my_constants.DEFAULT_MIN_PERSISTENCE)
        ttk.Entry(tda_frame, textvariable=self.var_min_persistence, width=6).pack(side=tk.LEFT, **self.PAD)
        self.var_min_persistence.trace_add("write", self._cut_changed)

        self._btn_borders = ttk.Button(tda_frame, text="Border Analysis",
                                        command=self.handle_find_borders, width=16)
        self._btn_borders.pack(side=tk.RIGHT, padx=8, pady=4)

        # --- LOADING BAR (oculta por padrão) ---
        self._loading_frame = ttk.Frame(self.control_frame)
        self._loading_bar = tb.Progressbar(
            self._loading_frame, mode='indeterminate', bootstyle='info', length=300)
        self._loading_bar.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 8))
        self._loading_status = ttk.Label(self._loading_frame, text="", foreground="gray")
        self._loading_status.pack(side=tk.LEFT)
        # não empacota agora; _start_loading() faz o pack quando necessário

    def _cut_changed(self, *_):
        # Um resultado em andamento não deve restaurar o aviso de um filtro anterior.
        self._cut_revision += 1
        self.var_found_clusters.set("")
        self.var_cut_warning.set("")
        self._border_cut = None
        self.update_filter_cut_line()

    def _h1_counts(self, cut):
        deaths = [d for h, (_, d) in self.persistence if h == 1 and np.isfinite(d)]
        return sum(1 for d in deaths if d > cut), len(deaths)

    def _show_cut_warning(self, count, inc_filter, cut, n_NA):
        above, _ = self._h1_counts(cut)
        if count == above:
            text = f"Bordas encontradas ({count}) = H1 acima da linha ({above}). Linha consistente."
            color = "#198754"
        else:
            groups = "1 borda encontrada" if count == 1 else f"{count} bordas encontradas"
            action = ("alta demais — desça o filtro" if count < above
                      else "baixa demais — suba o filtro")
            text = f"Atenção: {groups}, mas {above} H1 acima da linha. A linha está {action}."
            color = "#c44d00"
        self.cut_warning_label.configure(foreground=color)
        text += f" Filtro: {inc_filter:g} | Altura: {cut:.4f}"
        if n_NA == 1:
            text += " | 1 cluster é NA e não entra na comparação."
        elif n_NA:
            text += (f" | {n_NA} clusters são NA/esqueleto e não entram na comparação.")
        self.var_cut_warning.set(text)

    def _draw_cut_lines(self, cut):
        visible = self.var_show_cut_line.get()
        for name, axis, height in (("_cut_line", self.axes_dataset[1], cut),
                                   ("_border_cut_line", self.axes_tda_border[1], self._border_cut)):
            line = getattr(self, name, None)
            if line is not None and line in axis.lines:
                line.remove()
            line = None
            if visible and height is not None:
                line = axis.axhline(height, color='darkorange', linestyle='-.', linewidth=1.2)
            setattr(self, name, line)
            axis.figure.canvas.draw_idle()

    def update_filter_cut_line(self):
        """Atualiza os números mesmo com a linha oculta."""
        if not hasattr(self, 'axes_tda_border'):
            return
        try:
            m = int(self.var_grid_size.get())
            inc_filter = float(self.var_incoherent_cells_filter.get())
            if m <= 0 or not np.isfinite(inc_filter):
                raise ValueError
        except (ValueError, tk.TclError):
            self.var_filter_info.set("")
            self._draw_cut_lines(None)
            return

        dim = 3 if self.DATASET_DIMENSION == '3D' else 2
        r = inc_filter / (2.0 * m)
        cut = filter_to_death_cut(inc_filter, m, dim)
        info = (f"Filtro {inc_filter:g} → raio r = {r:.4f} ({inc_filter / 2:g} células) | "
                f"corte no diagrama: death ≈ {cut:.4f}")
        if self.persistence is not None:
            above, total = self._h1_counts(cut)
            info += f" | H1 acima do corte: {above} de {total}"
        self.var_filter_info.set(info)
        self._draw_cut_lines(cut if self.persistence is not None else None)

    def _on_dataset_diagram_click(self, event):
        """Clique no diagrama do dataset: a altura (death) clicada vira o corte do filtro."""
        if event.inaxes is not self.axes_dataset[1] or event.ydata is None:
            return
        if self.plot_dataset_toolbar.mode:  # zoom/pan ativo: não interferir
            return
        try:
            m = int(self.var_grid_size.get())
        except ValueError:
            return
        dim = 3 if self.DATASET_DIMENSION == '3D' else 2
        self.var_incoherent_cells_filter.set(f"{death_cut_to_filter(event.ydata, m, dim):.2f}")

    def _start_loading(self, message):
        """Desativa botões e exibe a barra de progresso indeterminada."""
        self._btn_generate.config(state='disabled')
        self._btn_borders.config(state='disabled')
        self._loading_status.config(text=message)
        self._loading_frame.pack(side=tk.TOP, fill=tk.X, padx=5, pady=(0, 4))
        self._loading_bar.start(12)
        self.root.update_idletasks()

    def _stop_loading(self):
        """Para a barra de progresso e reativa os botões."""
        self._loading_bar.stop()
        self._loading_frame.pack_forget()
        self._btn_generate.config(state='normal')
        self._btn_borders.config(state='normal')

    def _run_threaded(self, work_fn, done_fn):
        """
        Executa work_fn em thread de fundo, para não congelar a interface.
        A thread NÃO toca no Tkinter (não é thread-safe): ela apenas guarda o
        resultado. O main thread verifica periodicamente (root.after) se a
        thread terminou e então chama done_fn(result, error).
        """
        box = {}

        def _body():
            try:
                box['result'] = work_fn()
            except Exception as exc:
                import traceback; traceback.print_exc()
                box['error'] = exc

        thread = threading.Thread(target=_body, daemon=True)
        thread.start()

        def _poll():
            if thread.is_alive():
                self.root.after(100, _poll)
            else:
                done_fn(box.get('result'), box.get('error'))

        self.root.after(100, _poll)

    def set_dataset_frame(self):
        self.plot_dataset_frame = ttk.Frame(self.content_frame)  
        self.plot_dataset_frame.pack(side=tk.TOP, fill=tk.BOTH, expand=True)  
       
        self.reload_dataset_canvas()

        if self.DATASET_DIMENSION == '2D':
            datasetGenerator = DatasetGenerator2D()
            self.dataset = datasetGenerator.generate_elipse_and_2_circles()
        else:
            datasetGenerator = DatasetGenerator3D()
            self.dataset = datasetGenerator.generate_toro()
    
    def reload_dataset_canvas(self): 
        if hasattr(self, 'plot_dataset_canvas'):  
            self.plot_dataset_canvas.get_tk_widget().destroy() 

        if hasattr(self, 'plot_dataset_toolbar'):  
            self.plot_dataset_toolbar.destroy()  
      
        fig = Figure(figsize=(10, 4), dpi=100)  
    
        if self.DATASET_DIMENSION == '2D':  
            self.axes_dataset = fig.subplots(1, 2)  
        else:  
            gs = gridspec.GridSpec(1, 2, height_ratios=[1])  
            self.axes_dataset = (  
                fig.add_subplot(gs[0, 0], projection='3d'),  
                fig.add_subplot(gs[0, 1])  
            )  
    
        self.plot_dataset_canvas = FigureCanvasTkAgg(fig, master=self.plot_dataset_frame)  
        self.plot_dataset_canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        self.plot_dataset_toolbar = NavigationToolbar2Tk(self.plot_dataset_canvas, self.plot_dataset_frame)  
        self.plot_dataset_toolbar.update()

        self.plot_dataset_canvas.mpl_connect('button_press_event', self._on_dataset_diagram_click)
        self._cut_line = None

    def set_border_frame(self):
        self.plot_border_frame = ttk.Frame(self.content_frame)  
        self.plot_border_frame.pack(side=tk.TOP, fill=tk.BOTH, expand=True)  
        
        self.reload_borders_canvas()

    def reload_borders_canvas(self):  
        if hasattr(self, 'plot_borders_canvas'):  
            self.plot_borders_canvas.get_tk_widget().destroy()

        if hasattr(self, 'plot_borders_toolbar'):  
            self.plot_borders_toolbar.destroy()  
    
        fig = Figure(figsize=(10, 4), dpi=100)  
    
        if self.DATASET_DIMENSION == '2D':  
            self.axes_tda_border = fig.subplots(1, 2)  
        else:  
            gs = gridspec.GridSpec(1, 2, height_ratios=[1])  
            self.axes_tda_border = (  
                fig.add_subplot(gs[0, 0], projection='3d'),  
                fig.add_subplot(gs[0, 1])  
            )  
    
        self.plot_borders_canvas = FigureCanvasTkAgg(fig, master=self.plot_border_frame)  
        self.plot_borders_canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
  
        self.plot_borders_toolbar = NavigationToolbar2Tk(self.plot_borders_canvas, self.plot_border_frame)  
        self.plot_borders_toolbar.update()

    def set_cluster_compare_dbscan_frame(self):
        self.plot_cluster_compare_dbscan_frame = ttk.Frame(self.content_frame)  
        self.plot_cluster_compare_dbscan_frame.pack(side=tk.TOP, fill=tk.BOTH, expand=True)  
         
        self.reload_cluster_compare_dbscan_canvas()

    def reload_cluster_compare_dbscan_canvas(self):  
        if hasattr(self, 'plot_cluster_dbscan_compare_canvas'):  
            self.plot_cluster_dbscan_compare_canvas.get_tk_widget().destroy()  

        if hasattr(self, 'plot_cluster_compare_dbscan_toolbar'):  
            self.plot_cluster_compare_dbscan_toolbar.destroy() 
    
        fig = Figure(figsize=(10, 4), dpi=100)  
    
        if self.DATASET_DIMENSION == '2D':  
            self.axes_cluster_dbscan_compare = fig.subplots(1, 2)  
        else:  
            gs = gridspec.GridSpec(1, 2, height_ratios=[1])  
            self.axes_cluster_dbscan_compare = (  
                fig.add_subplot(gs[0, 0], projection='3d'),  
                fig.add_subplot(gs[0, 1], projection='3d') 
            )  
    
        self.plot_cluster_dbscan_compare_canvas = FigureCanvasTkAgg(fig, master=self.plot_cluster_compare_dbscan_frame)  
        self.plot_cluster_dbscan_compare_canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        self.plot_cluster_compare_dbscan_toolbar = NavigationToolbar2Tk(self.plot_cluster_dbscan_compare_canvas, self.plot_cluster_compare_dbscan_frame)  
        self.plot_cluster_compare_dbscan_toolbar.update()

    def __init__(self, root):
        self.root = root
        self.root.title("TDA ANALYSIS")
        self.root.state("zoomed")

        self.DATASET_DIMENSION = my_constants.DEFAULT_DATASET_DIMENSION
        self.dataset = None
        self.persistence = None
        self.x_lim = None
        self.y_lim = None
        
        container = tk.Frame(root)
        container.pack(fill=tk.BOTH, expand=True)

        self.scroll_canvas = tk.Canvas(container)
        scrollbar = tk.Scrollbar(container, orient="vertical", command=self.scroll_canvas.yview)

        self.scroll_canvas.configure(yscrollcommand=scrollbar.set)

        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        self.scroll_canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        self.content_frame = ttk.Frame(self.scroll_canvas)

        def _on_frame_configure(event):
            self.scroll_canvas.configure(scrollregion=self.scroll_canvas.bbox("all"))

        def _on_canvas_configure(event):
            self.scroll_canvas.itemconfig(self.content_window, width=event.width)
        
        def _on_mousewheel(event):
            self.scroll_canvas.yview_scroll(int(-1*(event.delta/120)), "units")

        self.content_window = self.scroll_canvas.create_window(
            (0, 0), window=self.content_frame, anchor="nw"
        )

        self.content_frame.bind("<Configure>", _on_frame_configure)
        self.scroll_canvas.bind("<Configure>", _on_canvas_configure)
        self.scroll_canvas.bind_all("<MouseWheel>", _on_mousewheel)
        
        self.set_control_frame()
        self.set_dataset_frame()
        self.set_border_frame()
        self.set_cluster_compare_dbscan_frame()
        
        # Na inicialização, a análise de borda só começa quando o dataset terminar de ser gerado
        self.handle_dataset_generation(on_done=self.handle_find_borders)