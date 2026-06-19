# Research Direction

## Research Problem

Improve post-hoc OoD detection from features of an already trained image classifier. The research question is how to transform or model in-distribution features so shifted inputs receive clearly worse in-distribution scores.

## Core Contribution

The relevant contribution area is non-linear feature-subspace modeling for OoD detection. Improvements should address how the in-distribution subspace is represented, approximated, regularized, or scored.

## Approach Scope

Work within feature-space OoD detectors that fit detector state from in-distribution features and produce scalar test scores. Changes to kernels, explicit mappings, landmark selection, dimensionality selection, reconstruction scoring, and post-hoc feature preprocessing are in scope.

## Out of Bounds

Do not switch to a fundamentally different paradigm such as training a supervised OoD classifier on the evaluation OoD data, using generative likelihood models unrelated to classifier features, or improving results primarily by replacing the backbone with a larger pretrained model.
