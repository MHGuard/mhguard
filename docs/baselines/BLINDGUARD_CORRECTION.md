# BlindGuard correction: the feature-endpoint mismatch

Found while reproducing BlindGuard's PI-MMLU result with the released code (2026-07-21). The released training script and evaluation
script read different node features: the dataset builder stores, for every edge, the embedding of the *receiver's* response
(`gen_training_dataset.py`), training scatters these by the *sender* index (`train_un1.py`), so a node's training feature was the mean of
its out-neighbours' responses, while evaluation (`main_defense_for_different_topology1.py`) scatters by the receiver index, so a node's
evaluation feature was its own response (the paper's Eq. 2). The same model therefore saw two feature spaces.

Correction: training uses the receiver endpoint (`[0]` → `[1]`), the corruption mask is drawn per graph (3 of n), tensors are moved to
the model's device, and an undefined name in the test metric is fixed (patch 01). Re-validation on our regenerated PI-MMLU graphs
(five seeds, hidden/latent 512, 100 epochs, the authors' evaluation logic): per-graph continuous AUROC 0.64 ± 0.01 (attacked-train)
and 0.65 ± 0.01 (benign-only), against about 0.56 before the correction; the binary top-k AUC the authors report stayed at 0.60 ± 0.01
against the 0.80-0.86 of the paper, so the mismatch explains part of the gap, not all of it. Patches 02 and 03 (`docs/BASELINES.md`)
address the remaining differences between the released code and the paper's equations (neighbour orientation, projection head,
positive set, detector input).
