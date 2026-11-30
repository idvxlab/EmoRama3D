"""Stable benchmark constants shared by data, models, and evaluation."""

VAD_SCORES = (1, 2, 3, 4, 5, 6, 7)
VAD_DIMENSIONS = ("valence", "arousal", "dominance")
EMOTION_LABELS = (
    "amusement",
    "contentment",
    "awe",
    "excitement",
    "fear",
    "sadness",
    "disgust",
    "anger",
)
AUXILIARY_LABEL = "no_obvious_feeling"
CUBEMAP_FACES = ("front", "right", "back", "left", "up", "down")
DEFAULT_TRAINING_SEEDS = (42, 677, 3407)
PREDICTION_SCHEMA_VERSION = 3
PROTOCOL_VERSION = "emorama3d"


# Fixed across every scene fold, seed and backbone. Zero disables an ablation term.
SUPERVISION_WEIGHTS = {
    'baseline': {'variance': 0.25, 'dist': 0.0, 'top3': 0.0},
    'distribution': {'variance': 0.25, 'dist': 0.1, 'top3': 0.0},
    'ranking': {'variance': 0.25, 'dist': 0.0, 'top3': 0.1},
    'full': {'variance': 0.25, 'dist': 0.1, 'top3': 0.1},
}
