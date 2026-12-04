"""Intent / sub-intent classification (owner: P2).

Main entry points:
* ``features.build_input`` — shared input builder (message + context);
* ``train.train_baseline`` / ``train.train_transformer`` — training from a config dict;
* ``predictor.TextClassifier`` — inference for any trained model;
* ``predictor.ClassificationModule`` — intent + sub-intent for the pipeline;
* ``commands.run_*`` — CLI hooks.

torch/transformers are imported lazily (only in ``hf_trainer`` and the HF predictor backend).
"""

from triage.classification.features import build_input
from triage.classification.predictor import ClassificationModule, TextClassifier

__all__ = ["build_input", "TextClassifier", "ClassificationModule"]
