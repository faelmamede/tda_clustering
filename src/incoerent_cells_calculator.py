import numpy as np

from scipy.spatial import KDTree

from pre_processing import PreProcessing

class IncoerentCellsCalculator:
    # Margem (em células) somada ao corte automático: cobre a incoerência
    # causada pela própria discretização logo ao lado das células ocupadas.
    DISCRETIZATION_MARGIN = 1.0
    # Quantil usado para medir o maior "buraco" típico entre células ocupadas
    # vizinhas (ignora os 1% mais extremos, ex.: pontos isolados).
    GAP_QUANTILE = 0.99

    def __init__(self, data, grid_size, is3D=False):
        self.data = data
        self.grid_size = grid_size
        self.is3D = is3D
        self.preProcessing = PreProcessing(is3D)
    
    def _morse_func(self, data_grid, grid_size):  
        m = grid_size

        if self.is3D:
            cx, cy, cz = self.preProcessing.build_grid_centers(m)  
            centers = np.column_stack([cx.ravel(), cy.ravel(), cz.ravel()])  

            tree = KDTree(data_grid)  
 
            dists, _ = tree.query(centers, k=1)  

            return (dists ** 2).reshape(m, m, m)  
        else: 
            cx, cy = self.preProcessing.build_grid_centers(m)  
            centers = np.column_stack([cx.ravel(), cy.ravel()])  
  
            tree = KDTree(data_grid)

            dists, _ = tree.query(centers, k=1)  
  
            return (dists ** 2).reshape(m, m)  
    
    def _gradient(self, data, grid_size):
        """
        Calcula o gradiente do campo de Morse em todos os pontos da grade.

        Pontos interiores: diferença central (igual ao método anterior).
        Molduras (bordas): diferença unilateral (forward/backward) de 2ª ordem,
        via np.gradient — garante que NENHUM ponto fica com gradiente zero fictício.
        O espaçamento da grade normalizada [0,1] é h = 1/m.
        """
        m = grid_size
        h = 1.0 / m   # espaçamento entre centros de grid no espaço normalizado

        if self.is3D:
            # np.gradient retorna [df/daxis0, df/daxis1, df/daxis2]
            # axis 0 → linhas  (direção y)
            # axis 1 → colunas (direção x)
            # axis 2 → profundidade (direção z)
            Dy, Dx, Dz = np.gradient(data, h, h, h)
            return Dx, Dy, Dz
        else:
            # axis 0 → linhas  (direção y)
            # axis 1 → colunas (direção x)
            Dy, Dx = np.gradient(data, h, h)
            return Dx, Dy
    
    def _gradient_coherence(self, Dx, Dy, Dz=None, grid_size=None):
        """
        Calcula a coerência do gradiente.

        Com _gradient baseado em np.gradient, TODOS os índices possuem
        gradiente válido (diferença unilateral nas bordas). Portanto agora é
        possível calcular a coerência também na SEGUNDA MOLDURA (índices 1 e m-2),
        que antes era incorreta (vizinho zero) ou estava excluída.

        Região calculada: índices 1 .. m-2  (2ª moldura até a penúltima)
        Região excluída : índices 0 e m-1  (moldura mais externa — sem vizinhos fora)

        Valores do campo retornado (mesmo formato em 2D e 3D, tamanho m):
            [0, 1] -> coerência calculada
            0.0    -> estêncil com gradiente nulo (ponto crítico) -> incoerente
            NaN    -> não calculado (moldura externa)
        """
        m = grid_size
        eps0 = 1e-12

        # Slices atualizados: agora incluem a 2ª moldura em ambos os lados
        sl       = slice(1, m - 1)   # 1 .. m-2  (antes era 1 .. m-3)
        sl_plus  = slice(2, m)       # 2 .. m-1
        sl_minus = slice(0, m - 2)   # 0 .. m-3

        if self.is3D:
            gx = np.stack([
                Dx[sl,       sl,       sl      ],
                Dx[sl_plus,  sl,       sl      ],
                Dx[sl_minus, sl,       sl      ],
                Dx[sl,       sl_plus,  sl      ],
                Dx[sl,       sl_minus, sl      ],
                Dx[sl,       sl,       sl_plus ],
                Dx[sl,       sl,       sl_minus],
            ])

            gy = np.stack([
                Dy[sl,       sl,       sl      ],
                Dy[sl_plus,  sl,       sl      ],
                Dy[sl_minus, sl,       sl      ],
                Dy[sl,       sl_plus,  sl      ],
                Dy[sl,       sl_minus, sl      ],
                Dy[sl,       sl,       sl_plus ],
                Dy[sl,       sl,       sl_minus],
            ])

            gz = np.stack([
                Dz[sl,       sl,       sl      ],
                Dz[sl_plus,  sl,       sl      ],
                Dz[sl_minus, sl,       sl      ],
                Dz[sl,       sl_plus,  sl      ],
                Dz[sl,       sl_minus, sl      ],
                Dz[sl,       sl,       sl_plus ],
                Dz[sl,       sl,       sl_minus],
            ])

            norms = np.sqrt(gx**2 + gy**2 + gz**2)
            valid = norms.min(axis=0) > eps0
            safe  = np.where(norms > eps0, norms, 1.0)

            mx = (gx / safe).mean(axis=0)
            my = (gy / safe).mean(axis=0)
            mz = (gz / safe).mean(axis=0)

            coh = np.sqrt(mx**2 + my**2 + mz**2)

            # Moldura externa: coerência não calculada -> NaN (NaN <= 0.9 é False,
            # então essas células nunca entram na máscara de incoerência).
            cf = np.full((m, m, m), np.nan)
            # Gradiente nulo no estêncil (pontos críticos do campo de Morse:
            # centros de buracos, selas): a direção é indefinida, então a célula
            # é classificada como incoerente DE PROPÓSITO (coerência = 0).
            cf[sl, sl, sl] = np.where(valid, coh, 0.0)

            return cf

        else:
            gx = np.stack([
                Dx[sl,       sl      ],
                Dx[sl,       sl_plus ],
                Dx[sl,       sl_minus],
                Dx[sl_plus,  sl      ],
                Dx[sl_minus, sl      ],
            ])

            gy = np.stack([
                Dy[sl,       sl      ],
                Dy[sl,       sl_plus ],
                Dy[sl,       sl_minus],
                Dy[sl_plus,  sl      ],
                Dy[sl_minus, sl      ],
            ])

            norms = np.sqrt(gx**2 + gy**2)
            valid = norms.min(axis=0) > eps0
            safe  = np.where(norms > eps0, norms, 1.0)

            mx = (gx / safe).mean(axis=0)
            my = (gy / safe).mean(axis=0)

            coh = np.sqrt(mx**2 + my**2)

            # Mesmo tratamento do 3D: NaN = não calculado (moldura externa),
            # 0.0 = gradiente nulo no estêncil -> incoerente de propósito.
            cf = np.full((m, m), np.nan)
            cf[sl, sl] = np.where(valid, coh, 0.0)

            return cf

    def _min_distance_auto(self, data_grid):
        """
        Distância mínima (espaço normalizado) que uma célula incoerente precisa
        ter do conjunto de dados para ser considerada — substitui o antigo
        parâmetro morse_filter.

        Células logo ao lado dos dados são quase sempre incoerentes por causa
        da discretização (cada vizinha "enxerga" um centro ocupado diferente),
        e células no vão entre duas amostras consecutivas de uma mesma curva
        são buracos falsos, criados pela amostragem. Ambas ficam a uma
        distância de no máximo:

            gap / 2 + margem

        onde gap é o espaçamento típico entre células ocupadas vizinhas
        (quantil GAP_QUANTILE da distância ao vizinho ocupado mais próximo).
        """
        m = self.grid_size
        if len(data_grid) < 2:
            return self.DISCRETIZATION_MARGIN / m

        gaps = KDTree(data_grid).query(data_grid, k=2)[0][:, 1]   # normalizado
        gap = np.quantile(gaps, self.GAP_QUANTILE)
        r_min = gap / 2 + self.DISCRETIZATION_MARGIN / m

        print(f"Corte automático: gap = {gap * m:.2f} células -> "
              f"r_min = {r_min * m:.2f} células")
        return r_min

    def _find_incoherence(self, cf, morse, grid_size, r_min):
        m = grid_size
        # morse guarda a distância AO QUADRADO: compara com r_min²
        r = r_min ** 2

        # sl estendido para incluir a 2ª moldura (antes era slice(1, m-2))
        sl = slice(1, m - 1)

        if self.is3D:
            mask = (cf[sl, sl, sl] <= 0.9) & (morse[sl, sl, sl] > r)

            ii, jj, kk = np.where(mask)

            ii += 1
            jj += 1
            kk += 1

            cx = (2 * jj - 1) / (2 * m)
            cy = (2 * (m - ii) + 1) / (2 * m)
            cz = (2 * (m - kk) + 1) / (2 * m)

            morse_values = morse[ii, jj, kk]

            if len(cx) > 0:
                return np.column_stack([cx, cy, cz]), morse_values
            else:
                return np.empty((0, 3)), np.empty((0,))

        else:
            mask = (cf[sl, sl] <= 0.9) & (morse[sl, sl] > r)

            ii, jj = np.where(mask)

            ii += 1
            jj += 1

            cx = (2 * jj - 1) / (2 * m)
            cy = (2 * (m - ii) + 1) / (2 * m)

            morse_values = morse[ii, jj]

            if len(cx) > 0:
                return np.column_stack([cx, cy]), morse_values
            else:
                return np.empty((0, 2)), np.empty((0,))

    def calculate(self):
        data_grid = self.preProcessing.data2grid(self.data, self.grid_size)

        morse = self._morse_func(data_grid, self.grid_size)

        if self.is3D:
            Dx, Dy, Dz = self._gradient(morse, self.grid_size)
            coherence_field = self._gradient_coherence(Dx=Dx, Dy=Dy, Dz=Dz, grid_size=self.grid_size)
        else:
            Dx, Dy = self._gradient(morse, self.grid_size)
            coherence_field = self._gradient_coherence(Dx=Dx, Dy=Dy, grid_size=self.grid_size)

        r_min = self._min_distance_auto(data_grid)
        incoherence_cells, morse_values = self._find_incoherence(coherence_field, morse, self.grid_size, r_min)

        # Sem filtragem adicional: com o gradiente corrigido (np.gradient com
        # diferenças unilaterais), as células da 2ª moldura têm coerência válida
        # e não devem ser descartadas (o antigo _remove_frame foi removido).
        return incoherence_cells, data_grid, morse_values