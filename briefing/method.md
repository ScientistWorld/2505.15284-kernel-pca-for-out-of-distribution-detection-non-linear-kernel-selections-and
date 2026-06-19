# Paper's Method

## Key Contribution

The paper proposes an OoD detector that models in-distribution neural features with a non-linear feature subspace and uses reconstruction error in that subspace as the detection signal.

## Approach

The method extracts penultimate-layer features from a classifier trained on in-distribution data. It applies an exact cosine normalization mapping to remove feature-norm imbalance, then approximates a Gaussian kernel on the normalized features either with random Fourier features or with a Nyström mapping. The Nyström version selects low-energy in-distribution training samples as landmarks, using the classifier's logits to identify boundary-like examples. PCA is fitted in the resulting explicit kernel feature space, and test samples are scored by the negative reconstruction error after projection to the learned principal subspace.

## Main Claims

The central claim is that a Cosine-Gaussian KPCA feature subspace separates in-distribution and OoD samples better than linear PCA and nearest-neighbor feature distances. A secondary claim is that the explicit RFF and Nyström approximations avoid the full kernel matrix and make the detector much cheaper than KNN at inference time, with the energy-selected Nyström landmarks giving the best accuracy-efficiency tradeoff.
