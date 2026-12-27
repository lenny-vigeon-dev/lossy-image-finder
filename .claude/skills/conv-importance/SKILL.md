---
name: conv-importance
description: Measure how much each convolution branch of a trained classifier matters for its validation accuracy, in total and relative to its number of channels. Use when the user asks which convolutions, kernel sizes or channels are useful, useless or worth growing in a model of this project, or wants to compare that between versions (V3b, V3c...).
argument-hint: "[run name, e.g. big-foal-331, or several. Default: the latest run]"
---

# Convolution importance

The script neutralizes one branch at a time: its output is replaced by its average over the validation images, so it no longer depends on the image. The accuracy lost is what the trained model gets from that branch.

## Steps

1. Check that no training is running, since both would slow down: look for a `train_classifier.py` process. If there is one, tell the user and ask before going on.
2. From the root of this project (the folder with `train_classifier.py`), run:

   ```
   uv run python .claude/skills/conv-importance/scripts/conv_importance.py [run ...]
   ```

   - `run` is an MLflow run name. If the user gives a version ("V3c"), run with `--list` to find its run.
   - Without a run, it takes the latest local one.
   - `--epochs 3` averages the last 3 epochs (default). The checkpoints are read from `checkpoints/classifiers`, then from MLflow.
   - It only reads: no training, nothing written to the project or MLflow.
3. Report the table, most useful branch first: channels, accuracy lost, accuracy lost per 32 channels, each with its margin (±).

## Reading the results

- **Below about 2 times its margin, an accuracy change is noise.** Say so instead of ranking it. Check it against the loss, which is steadier.
- **The per-channel score is unreliable for branches with few channels**: at 8 channels, everything is multiplied by 4, noise included.
- **A low score doesn't prove a branch is useless.** Branches overlap, and another one can cover for it. Only a new training without it proves that.
- **The per-channel score doesn't promise that more channels would help.** V3c is the example: 8x8 had the best score in V3b, but doubling it didn't improve the model.
- The order changes between trainings of similar models. Be careful with conclusions from a single run.
- The margin covers the choice of validation images, not the luck of the training itself.
