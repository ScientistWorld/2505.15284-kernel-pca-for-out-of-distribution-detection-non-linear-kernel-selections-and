# Problem Definition

## Research Question

Given a classifier trained only on in-distribution images, decide at test time whether an input image belongs to the training distribution or comes from a different visual distribution. The detector should use the trained model's responses without requiring labeled out-of-distribution examples during fitting.

## Why It Matters

Reliable out-of-distribution detection helps prevent classifiers from making overconfident predictions on unfamiliar data, which is important for deployment in safety-sensitive or shifting environments.

## Success Criteria

A successful detector assigns higher in-distribution confidence scores to held-out in-distribution images than to out-of-distribution images, while remaining practical to run after the classifier is trained. The main metrics are low false positive rate at 95% true positive rate and high AUROC.
