# Project Overview: PCA + ANN Face Recognition System

This document provides a technical overview of the system architecture, the mathematical formulas used for Eigenface extraction, the custom neural network backpropagation details, and the imposter detection methodologies.

---

## 1. System Pipeline Architecture

```text
  [Input Grayscale Face]
            │
            ▼
   [Resize to 100x100]
            │
            ▼
    [Scale to [0,1]]
            │
            ▼
  [Mean Face Subtraction]
            │
            ▼
  [Project to Eigenfaces (k)]  ◄─── PCA Model (Phi, Mean Face)
            │
            ▼
 [Feature Standardization (z-score)]
            │
            ▼
[Backprop Neural Network (ANN)]
            │
            ▼
   [Softmax Output Probs]
            │
            ├──────────────────────┐
            ▼                      ▼
  [Thresholding Checks]  ──► [Identity Classified]
  (Confidence/Dist/Rec)          OR
                         [Not Enrolled / Imposter]
```

---

## 2. Mathematical Steps: PCA Dimensionality Reduction

The system implements the **Surrogate Covariance** method introduced by Turk & Pentland (1991) to compute Eigenfaces efficiently:

### Step 1: Database Generation
Each image is resized to $100 \times 100$ and flattened to a column vector of size $mn \times 1$ ($10000 \times 1$). Given $p$ training images, the face database is represented as:
$$(Face\_Db)_{mn \times p}$$

### Step 2: Mean Face Calculation
We calculate the average face vector across all $p$ observations:
$$M_{mn \times 1} = \frac{1}{p} \sum_{j=1}^{p} Face\_Db(:, j)$$

### Step 3: Mean Centering
Subtract the average face from each image to represent deviation from the mean:
$$\Delta_{mn \times p} = Face\_Db - M_{mn \times 1}$$

### Step 4: Surrogate Covariance Matrix ($L$)
The actual covariance matrix is $C = \Delta \Delta^T$, which has dimensions $mn \times mn$ ($10000 \times 10000 = 100,000,000$ elements). To make computing eigenvalues computationally feasible, Turk & Pentland proposed using the surrogate matrix:
$$L_{p \times p} = \Delta^T \Delta$$

### Step 5: Eigenvalue Decomposition
We solve the eigenvalue problem for $L$:
$$L v_i = \lambda_i v_i$$
We sort the eigenvalues in descending order and select the top $k$ eigenvalues and their corresponding eigenvectors, forming the matrix:
$$\Psi_{p \times k}$$

### Step 6: Eigenface Generation
The eigenvectors of the original covariance matrix are obtained by mapping $\Psi$ back to the image pixel space:
$$\Phi_{k \times mn} = \Psi^T \Delta^T$$
We normalize each row of $\Phi$ (eigenface) to unit L2 norm to ensure a stable projection:
$$\Phi_i = \frac{\Phi_i}{\|\Phi_i\|_2}$$

### Step 7: Signature Generation
Each mean-centered training face is projected onto the eigenspace to obtain its signature:
$$\omega_{k \times p} = \Phi \Delta$$

---

## 3. Backpropagation Neural Network (ANN) from Scratch

The Multi-Layer Perceptron (MLP) contains 1 hidden layer and is trained using gradient descent and backpropagation implemented purely in NumPy:

### Forward Propagation
For an input projection batch $X$ of shape $(N, k)$:
1. **Hidden Layer Activation**:
   $$Z_1 = X W_1 + b_1$$
   $$A_1 = \sigma(Z_1) = \frac{1}{1 + e^{-Z_1}}$$
2. **Output Layer Softmax**:
   $$Z_2 = A_1 W_2 + b_2$$
   $$A_2 = \text{softmax}(Z_2) = \frac{e^{Z_2}}{\sum e^{Z_2}}$$

### Backpropagation Equations
Given one-hot encoded targets $Y$ of shape $(N, C)$ and learning rate $\alpha$:
1. **Output Error**:
   $$dZ_2 = A_2 - Y$$
2. **Output Weight and Bias Gradients**:
   $$dW_2 = \frac{1}{N} A_1^T dZ_2$$
   $$db_2 = \frac{1}{N} \sum_{\text{columns}} dZ_2$$
3. **Hidden Layer Error**:
   $$dZ_1 = (dZ_2 W_2^T) \odot (A_1 \odot (1 - A_1))$$
4. **Hidden Weight and Bias Gradients**:
   $$dW_1 = \frac{1}{N} X^T dZ_1$$
   $$db_1 = \frac{1}{N} \sum_{\text{columns}} dZ_1$$
5. **Parameter Updates**:
   $$W_1 \leftarrow W_1 - \alpha dW_1, \quad b_1 \leftarrow b_1 - \alpha db_1$$
   $$W_2 \leftarrow W_2 - \alpha dW_2, \quad b_2 \leftarrow b_2 - \alpha db_2$$

---

## 4. Imposter Detection Methods

When an unknown image $I$ is tested, we compute its projected coordinates $\Omega = \Phi (I - M)$. To reject unregistered people (imposters), we support three thresholding methods:

1. **Softmax Confidence Threshold**:
   We pass the projection through the ANN. If the highest class probability $\max(A_2) < \theta_{\text{softmax}}$, the subject is rejected as "Not Enrolled".
2. **Eigenspace Distance Threshold**:
   We compute the Euclidean distance from $\Omega$ to all enrolled training signatures in the $k$-dimensional eigenspace:
   $$d_{\text{min}} = \min_j \|\Omega - \omega_j\|_2$$
   If $d_{\text{min}} > \theta_{\text{dist}}$ (where $\theta_{\text{dist}}$ is relative to training distances), the subject is rejected.
3. **Reconstruction Error Threshold**:
   We reconstruct the face: $I_{\text{rec}} = \Phi^T \Omega + M$. We compute the L2 reconstruction difference:
   $$e_{\text{rec}} = \|(I - M) - (I_{\text{rec}} - M)\|_2$$
   If the reconstruction error is too high ($e_{\text{rec}} > \theta_{\text{rec}}$), it means the face cannot be represented by the enrolled face space, flagging it as an imposter.

---

## 5. File Structure and Modules

- **`pca_ann.py`**:
  - `load_dataset`: Reads images, resizes, and normalizes pixels to $[0, 1]$.
  - `PCAFaceRecognizer`: Conducts mean face calculation, surrogate covariance decomposition, eigenface normalization, and reconstruction.
  - `BackpropANN`: Custom network with weight initialization, forward, backward, and batch training.
  - `FaceClassifier`: Integrates PCA and ANN, performs scaling normalization, and handles predictions.
- **`app.py`**:
  - Main Streamlit application displaying tabs for visual evaluation, training loss, and testing.
- **`run_experiments.py`**:
  - Evaluates system parameters and plots charts showing recognition performance.
