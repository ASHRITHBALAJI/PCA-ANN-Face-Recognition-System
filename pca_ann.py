import os
import cv2
import numpy as np

def load_dataset(dataset_dir, target_size=(100, 100)):
    """
    Loads images from dataset_dir/faces, converts them to grayscale,
    resizes them, and returns a dictionary mapping identity -> numpy array of flattened images.
    """
    faces_dir = os.path.join(dataset_dir, "faces")
    if not os.path.exists(faces_dir):
        # Fallback if the path points directly to faces directory
        faces_dir = dataset_dir

    image_data = {}
    for name in sorted(os.listdir(faces_dir)):
        sub_dir = os.path.join(faces_dir, name)
        if os.path.isdir(sub_dir):
            images = []
            files = sorted(os.listdir(sub_dir))
            for file in files:
                if file.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
                    img_path = os.path.join(sub_dir, file)
                    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
                    if img is not None:
                        img_resized = cv2.resize(img, target_size)
                        images.append(img_resized.flatten() / 255.0)
            if len(images) > 0:
                image_data[name] = np.array(images) # shape: (num_images, mn)
    return image_data

def partition_dataset(image_data, enrolled_identities, imposter_identities, train_ratio=0.6):
    """
    Partitions the image data into:
    - X_train, y_train: Enrolled training images (column vectors) and integer class labels.
    - X_test, y_test: Enrolled test images (column vectors) and integer class labels.
    - X_imposter, y_imposter: Imposter images (column vectors) and name labels.
    """
    X_train = []
    y_train = []
    X_test = []
    y_test = []
    
    label_to_name = {name: idx for idx, name in enumerate(sorted(enrolled_identities))}
    name_to_label = {idx: name for name, idx in label_to_name.items()}
    
    for name in enrolled_identities:
        if name in image_data:
            images = image_data[name]
            n_images = len(images)
            n_train = int(n_images * train_ratio)
            
            X_train.extend(images[:n_train])
            y_train.extend([label_to_name[name]] * n_train)
            
            X_test.extend(images[n_train:])
            y_test.extend([label_to_name[name]] * (n_images - n_train))
            
    X_imposter = []
    y_imposter = []
    for name in imposter_identities:
        if name in image_data:
            images = image_data[name]
            X_imposter.extend(images)
            y_imposter.extend([name] * len(images))
            
    # We transpose to get (mn, p) for column-vector representations
    X_train_np = np.array(X_train).T if X_train else np.empty((0, 0))
    y_train_np = np.array(y_train)
    X_test_np = np.array(X_test).T if X_test else np.empty((0, 0))
    y_test_np = np.array(y_test)
    
    X_imposter_np = np.array(X_imposter).T if X_imposter else np.empty((0, 0))
    y_imposter_np = np.array(y_imposter)
    
    return X_train_np, y_train_np, X_test_np, y_test_np, X_imposter_np, y_imposter_np, label_to_name, name_to_label

class PCAFaceRecognizer:
    def __init__(self, k=30):
        self.k = k
        self.mean_face = None
        self.eigenfaces = None # Phi, shape (k, mn)
        self.training_signatures = None # omega, shape (k, p)
        self.training_labels = None
        
    def fit(self, Face_Db, labels):
        """
        Face_Db: numpy array of shape (mn, p)
        labels: numpy array of shape (p,)
        """
        mn, p = Face_Db.shape
        self.training_labels = labels
        
        # Step 2: Mean Calculation
        self.mean_face = np.mean(Face_Db, axis=1, keepdims=True) # shape: (mn, 1)
        
        # Step 3: Do Mean Zero
        Delta = Face_Db - self.mean_face # shape: (mn, p)
        
        # Step 4: Calculate Surrogate Covariance Matrix (p x p)
        # L = Delta^T * Delta
        L = np.dot(Delta.T, Delta) # shape: (p, p)
        
        # Step 5: Eigenvalue and eigenvector decomposition
        eigenvalues, eigenvectors = np.linalg.eigh(L)
        
        # Sort eigenvalues and eigenvectors in descending order
        idx = np.argsort(eigenvalues)[::-1]
        eigenvalues = eigenvalues[idx]
        
        # Step 6: Select top k directions
        k_actual = min(self.k, p)
        Psi = eigenvectors[:, idx[:k_actual]] # shape: (p, k)
        
        # Step 7: Generating Eigenfaces
        # Phi = Psi^T * Delta^T
        Phi = np.dot(Psi.T, Delta.T) # shape: (k, mn)
        
        # Normalize each eigenface (row of Phi) to unit length
        norms = np.linalg.norm(Phi, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        self.eigenfaces = Phi / norms
        
        # Step 8: Generate Signature of Each Face (k x p)
        self.training_signatures = np.dot(self.eigenfaces, Delta) # shape: (k, p)
        
        # Return explained variance ratio
        total_var = np.sum(eigenvalues)
        explained_var = eigenvalues[:k_actual]
        explained_variance_ratio = explained_var / total_var if total_var > 0 else np.ones(k_actual)
        return explained_variance_ratio

    def transform(self, I):
        """
        Projects a test image I (shape: mn x batch_size or mn x 1) to the eigenspace.
        Returns Omega: shape (k, batch_size)
        """
        if len(I.shape) == 1:
            I = I.reshape(-1, 1)
        # Step 2 (testing): Do mean Zero
        I_centered = I - self.mean_face
        # Step 3 (testing): Project mean aligned face to eigenfaces
        Omega = np.dot(self.eigenfaces, I_centered) # shape: (k, batch_size)
        return Omega
        
    def reconstruct(self, Omega):
        """
        Reconstructs the face image from its eigenspace projection Omega.
        """
        I_rec_centered = np.dot(self.eigenfaces.T, Omega) # shape: (mn, batch_size)
        I_rec = I_rec_centered + self.mean_face
        return I_rec

class BackpropANN:
    def __init__(self, input_dim, hidden_dim, output_dim, activation='sigmoid'):
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.activation = activation
        
        # Xavier initialization
        if activation == 'relu':
            self.W1 = np.random.randn(input_dim, hidden_dim) * np.sqrt(2.0 / input_dim)
        else:
            self.W1 = np.random.randn(input_dim, hidden_dim) * np.sqrt(1.0 / input_dim)
        self.b1 = np.zeros((1, hidden_dim))
        
        self.W2 = np.random.randn(hidden_dim, output_dim) * np.sqrt(1.0 / hidden_dim)
        self.b2 = np.zeros((1, output_dim))
        
    def _activate(self, Z):
        if self.activation == 'sigmoid':
            return 1.0 / (1.0 + np.exp(-np.clip(Z, -500, 500)))
        elif self.activation == 'tanh':
            return np.tanh(Z)
        elif self.activation == 'relu':
            return np.maximum(0, Z)
        else:
            raise ValueError("Unknown activation")
            
    def _activate_derivative(self, A):
        if self.activation == 'sigmoid':
            return A * (1.0 - A)
        elif self.activation == 'tanh':
            return 1.0 - A**2
        elif self.activation == 'relu':
            return (A > 0).astype(float)
        else:
            raise ValueError("Unknown activation")
            
    def _softmax(self, Z):
        exp_Z = np.exp(Z - np.max(Z, axis=1, keepdims=True))
        return exp_Z / np.sum(exp_Z, axis=1, keepdims=True)
        
    def forward(self, X):
        """
        X: shape (batch_size, input_dim)
        """
        self.Z1 = np.dot(X, self.W1) + self.b1
        self.A1 = self._activate(self.Z1)
        self.Z2 = np.dot(self.A1, self.W2) + self.b2
        self.A2 = self._softmax(self.Z2)
        return self.A2
        
    def backward(self, X, Y, lr):
        """
        X: input batch of shape (batch_size, input_dim)
        Y: one-hot encoded targets of shape (batch_size, output_dim)
        """
        m = X.shape[0]
        
        # Output layer gradients
        dZ2 = self.A2 - Y  # (batch_size, output_dim)
        dW2 = np.dot(self.A1.T, dZ2) / m
        db2 = np.sum(dZ2, axis=0, keepdims=True) / m
        
        # Hidden layer gradients
        dA1 = np.dot(dZ2, self.W2.T)
        dZ1 = dA1 * self._activate_derivative(self.A1)
        dW1 = np.dot(X.T, dZ1) / m
        db1 = np.sum(dZ1, axis=0, keepdims=True) / m
        
        # Update weights and biases
        self.W1 -= lr * dW1
        self.b1 -= lr * db1
        self.W2 -= lr * dW2
        self.b2 -= lr * db2
        
    def train(self, X, Y, epochs=1000, lr=0.1, batch_size=None, verbose=False):
        """
        X: shape (num_samples, input_dim)
        Y: shape (num_samples, output_dim) - one-hot encoded
        """
        num_samples = X.shape[0]
        losses = []
        
        for epoch in range(epochs):
            if batch_size is None:
                # Full batch gradient descent
                A2 = self.forward(X)
                # Compute Cross-Entropy Loss
                loss = -np.mean(np.sum(Y * np.log(A2 + 1e-15), axis=1))
                self.backward(X, Y, lr)
            else:
                # Mini-batch gradient descent
                indices = np.arange(num_samples)
                np.random.shuffle(indices)
                epoch_loss = 0
                batches = 0
                for start_idx in range(0, num_samples, batch_size):
                    batch_idx = indices[start_idx : start_idx + batch_size]
                    X_batch = X[batch_idx]
                    Y_batch = Y[batch_idx]
                    
                    A2 = self.forward(X_batch)
                    loss = -np.mean(np.sum(Y_batch * np.log(A2 + 1e-15), axis=1))
                    self.backward(X_batch, Y_batch, lr)
                    epoch_loss += loss
                    batches += 1
                loss = epoch_loss / batches
                
            losses.append(loss)
            if verbose and (epoch + 1) % 100 == 0:
                print(f"Epoch {epoch+1}/{epochs} - Loss: {loss:.4f}")
        return losses

class FaceClassifier:
    def __init__(self, k=30, hidden_dim=64, activation='sigmoid'):
        self.k = k
        self.hidden_dim = hidden_dim
        self.activation = activation
        
        self.pca = PCAFaceRecognizer(k=k)
        self.ann = None
        self.name_to_label = None
        self.label_to_name = None
        
        # Eigenspace training stats for threshold-based imposter detection
        self.mean_training_distance = None
        self.std_training_distance = None
        self.max_training_distance = None
        
        # Feature standardization stats
        self.feat_mean = None
        self.feat_std = None
        
    def fit(self, X_train, y_train, name_to_label, label_to_name, epochs=1000, lr=0.1, batch_size=None, verbose=False):
        """
        X_train: shape (mn, p)
        y_train: shape (p,) - integer class labels
        """
        self.name_to_label = name_to_label
        self.label_to_name = label_to_name
        output_dim = len(name_to_label)
        
        # Fit PCA
        self.pca.k = self.k
        self.pca.fit(X_train, y_train)
        
        # Project training data to eigenspace (k, p) -> transpose to (p, k) for ANN
        X_train_proj = self.pca.training_signatures.T
        
        # Calculate mean and std for each feature column for standardization
        self.feat_mean = np.mean(X_train_proj, axis=0, keepdims=True)
        self.feat_std = np.std(X_train_proj, axis=0, keepdims=True)
        self.feat_std[self.feat_std == 0] = 1.0 # avoid division by zero
        
        # Scale training projection
        X_train_proj_scaled = (X_train_proj - self.feat_mean) / self.feat_std
        
        # Convert labels to one-hot encoding
        p = X_train.shape[1]
        Y_train_onehot = np.zeros((p, output_dim))
        Y_train_onehot[np.arange(p), y_train] = 1.0
        
        # Initialize and train ANN
        self.ann = BackpropANN(input_dim=self.k, hidden_dim=self.hidden_dim, output_dim=output_dim, activation=self.activation)
        losses = self.ann.train(X_train_proj_scaled, Y_train_onehot, epochs=epochs, lr=lr, batch_size=batch_size, verbose=verbose)
        
        # Calculate training distance statistics for distance-based imposter detection
        # We calculate the distance of each projected training sample to the rest of the signatures
        distances = []
        for i in range(p):
            sig = X_train_proj[i]
            # Euclidean distance to other signatures
            other_sigs = np.delete(X_train_proj, i, axis=0)
            d = np.min(np.linalg.norm(other_sigs - sig, axis=1))
            distances.append(d)
        
        self.mean_training_distance = np.mean(distances)
        self.std_training_distance = np.std(distances)
        self.max_training_distance = np.max(distances)
        
        return losses

    def predict(self, I, threshold_method='softmax', threshold_val=0.5):
        """
        I: test image vector of shape (mn, 1) or a single image.
        Returns:
            predicted_name (str or 'Not Enrolled')
            probabilities (dict)
            confidence (float)
            reconstruction_error (float)
            min_eigenspace_distance (float)
        """
        if len(I.shape) == 1:
            I = I.reshape(-1, 1)
            
        # 1. Project test image to eigenspace
        Omega = self.pca.transform(I) # shape: (k, 1)
        Omega_flat = Omega.flatten()
        
        # Scale projection
        Omega_scaled = (Omega.T - self.feat_mean) / self.feat_std
        
        # 2. Get ANN predictions
        probs = self.ann.forward(Omega_scaled).flatten() # shape: (output_dim,)
        pred_class = np.argmax(probs)
        confidence = probs[pred_class]
        
        # 3. Calculate distance-based metric
        # Euclidean distance in eigenspace to nearest training sample signature
        train_sigs = self.pca.training_signatures.T # shape: (p, k)
        distances = np.linalg.norm(train_sigs - Omega_flat, axis=1)
        min_distance = np.min(distances)
        
        # 4. Calculate reconstruction error
        I_rec = self.pca.reconstruct(Omega)
        reconstruction_error = np.linalg.norm((I - self.pca.mean_face) - (I_rec - self.pca.mean_face))
        
        # 5. Apply Imposter Detection threshold
        is_imposter = False
        
        if threshold_method == 'softmax':
            # Reject if prediction confidence is below the threshold
            if confidence < threshold_val:
                is_imposter = True
        elif threshold_method == 'distance':
            # Reject if distance to nearest training signature is too large
            # threshold_val can represent a multiplier of max_training_distance (e.g. 1.5)
            if min_distance > (self.max_training_distance * threshold_val):
                is_imposter = True
        elif threshold_method == 'reconstruction':
            # Reject if reconstruction error exceeds threshold
            if reconstruction_error > threshold_val:
                is_imposter = True
                
        pred_name = "Not Enrolled" if is_imposter else self.label_to_name[pred_class]
        
        prob_dict = {self.label_to_name[idx]: float(prob) for idx, prob in enumerate(probs)}
        
        return pred_name, prob_dict, float(confidence), float(reconstruction_error), float(min_distance)
