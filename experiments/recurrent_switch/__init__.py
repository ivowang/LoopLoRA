"""Frozen, per-repetition Q/V interventions on archived sequential LoRA."""

BUDGETS = (16000, 128000, 256000)
# (old task position, last completed stage before the intervention)
TASKS = {
    "binary_alternation": (2, 2),
    "binary_matrix": (3, 3),
    "isomorphic_strings": (6, 8),
    "rotate_matrix": (8, 8),
}
MATRICES = ("binary_matrix", "rotate_matrix")
CHOICE = "isomorphic_strings"
MASKS = tuple(f"{i:04b}" for i in range(16))
ROWS, CHUNK, BATCH = 256, 64, 32
