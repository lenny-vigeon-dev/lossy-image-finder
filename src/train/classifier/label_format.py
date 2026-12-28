from typing import Literal, TypeAlias

LabelFormat: TypeAlias = Literal[
    "SingleLabel", # These generation can only predict one compression (use softmax and CrossEntropyLoss)
    "MultiLabel", # These generation can predict several compressions at once (use sigmoid and BCEWithLogitsLoss)
]