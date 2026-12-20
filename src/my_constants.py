INF = 1000000.0

N_POINTS = 1_000_000

#TDA
MAX_DIMENSION = 2
HOMOLOGY_COEFF_FIELD = 2
DIMENSION = 1

DEFAULT_DATASET_DIMENSION="2D"
DAFAULT_N_POINTS_RANDOM_SAMPLE="1000"
DEFAULT_GRAPH_TYPE="2 circles, 1 elipse"

DEFAULT_MIN_PERSISTENCE = "0.03"
DEFAULT_COHERENCE_THRESHOLD = "0.9"
DEFAULT_GRID_SIZE="101"
DEFAULT_SEARCH_MARGIN="2"
# Escala linear: raio r = filtro / (2*GRID_SIZE). 4.49 reproduz o raio do antigo 0.1 com GRID_SIZE=101
DEFAULT_INCOHERENT_CELLS_FILTER='4.49'
DEFAULT_MAX_EDGE_LENGTH="0.3"
DEFAULT_SPARSE="0.3"
DEFAULT_SELECTED_CLUSTER="0"

DATASET_2D_LIST = [
    "2 circles, 1 elipse",
    "2 circles",
    "Triangulo de Sierpinksi",
    "Tapete de Sierpinksi",
    "Buracos circulares",
    "Queijo suiço",
    "Formato de C",
    "Buraco Compartilhado",
    "Anéis Concêntricos"
]

DATASET_3D_LIST = [
    "Toro",
    "Mistery",
    "Tetraedro de Sierpinski"
]