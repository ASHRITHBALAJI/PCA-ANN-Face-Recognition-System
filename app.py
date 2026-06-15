import os
# pyrefly: ignore [missing-import]
import streamlit as st
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import cv2
from pca_ann import load_dataset, partition_dataset, FaceClassifier, PCAFaceRecognizer

# Set Page Config
st.set_page_config(
    page_title="PCA + ANN Face Recognition",
    page_icon="👤",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Premium styling
st.markdown("""
<style>
    .main {
        background-color: #0e1117;
        color: #e0e0e0;
    }
    h1, h2, h3 {
        font-family: 'Outfit', 'Inter', sans-serif;
        font-weight: 700;
        background: linear-gradient(90deg, #00f2fe 0%, #4facfe 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .stButton>button {
        background: linear-gradient(135deg, #00f2fe 0%, #4facfe 100%);
        color: white;
        border: none;
        border-radius: 8px;
        padding: 10px 24px;
        font-weight: bold;
        transition: all 0.3s ease;
        box-shadow: 0 4px 15px rgba(79, 172, 254, 0.4);
    }
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(79, 172, 254, 0.6);
        color: white;
    }
    .card {
        background-color: #1e222b;
        padding: 20px;
        border-radius: 12px;
        border: 1px solid #2d3139;
        margin-bottom: 20px;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
    }
</style>
""", unsafe_allow_html=True)

st.title("👤 PCA + ANN Face Recognition System")
st.write("A classic computer vision pipeline implementing Turkish & Pentland's Surrogate Covariance Eigenfaces (PCA) and a custom Backpropagation Multi-layer Perceptron (ANN) from scratch.")

# Helper to cache data loading
@st.cache_data
def get_cached_dataset(path):
    return load_dataset(path, target_size=(100, 100))

# ----------------- Sidebar Controls -----------------
st.sidebar.header("⚙️ Configuration & Parameters")

dataset_dir = st.sidebar.text_input("Dataset Directory", "data/dataset")

# Auto-extract dataset.zip if dataset_dir doesn't exist but dataset.zip is present
if dataset_dir == "data/dataset" and not os.path.exists(dataset_dir):
    if os.path.exists("dataset.zip"):
        with st.spinner("📦 Extracting dataset.zip to data/dataset..."):
            import zipfile
            os.makedirs("data", exist_ok=True)
            with zipfile.ZipFile("dataset.zip", "r") as zip_ref:
                zip_ref.extractall("data")

if not os.path.exists(dataset_dir):
    st.sidebar.error(f"Directory not found: {dataset_dir}")
    st.stop()

# Load raw dataset once
try:
    image_data = get_cached_dataset(dataset_dir)
except Exception as e:
    st.sidebar.error(f"Error loading dataset: {e}")
    st.stop()

all_identities = list(image_data.keys())

st.sidebar.subheader("Dataset Partitioning")
enrolled_identities = st.sidebar.multiselect(
    "Enrolled Identities (Training)", 
    all_identities, 
    default=all_identities[:7] if len(all_identities) >= 7 else all_identities
)

if not enrolled_identities:
    st.sidebar.warning("⚠️ Please select at least one identity to enroll.")
    st.stop()

imposter_identities = [name for name in all_identities if name not in enrolled_identities]
st.sidebar.info(f"Imposter Identities (Testing only): {imposter_identities}")

train_ratio = st.sidebar.slider("Training Split Ratio", 0.4, 0.9, 0.6, 0.05)

st.sidebar.subheader("PCA Components")
k = st.sidebar.slider("Number of Eigenfaces ($k$)", 2, 100, 30)

st.sidebar.subheader("Neural Network Parameters")
hidden_dim = st.sidebar.slider("Hidden Layer Units", 16, 256, 64)
activation = st.sidebar.selectbox("Activation Function", ["sigmoid", "tanh", "relu"])
lr = st.sidebar.number_input("Learning Rate", 0.01, 2.0, 0.15, 0.01)
epochs = st.sidebar.number_input("Training Epochs", 100, 5000, 1000, 100)

st.sidebar.subheader("Imposter Detection Threshold")
threshold_method = st.sidebar.selectbox("Thresholding Method", ["softmax", "distance", "reconstruction"])
if threshold_method == "softmax":
    threshold_val = st.sidebar.slider("Softmax Probability Threshold", 0.1, 0.99, 0.5, 0.01)
elif threshold_method == "distance":
    threshold_val = st.sidebar.slider("Eigenspace Distance Threshold (Multiplier of Max Train Dist)", 0.5, 3.0, 1.5, 0.1)
else: # reconstruction
    threshold_val = st.sidebar.slider("Reconstruction Error Threshold", 1.0, 50.0, 15.0, 0.5)


# ----------------- Core Partitioning -----------------
X_train, y_train, X_test, y_test, X_imposter, y_imposter, label_to_name, name_to_label = partition_dataset(
    image_data, enrolled_identities, imposter_identities, train_ratio=train_ratio
)

# Store model in session state
if 'classifier' not in st.session_state:
    st.session_state.classifier = None
    st.session_state.trained_params = None

# Tabs setup
tab1, tab2, tab3 = st.tabs(["📂 Dataset & PCA", "📊 Training & Metrics", "🔍 Live Recognizer"])

# ----------------- TAB 1: Dataset & PCA -----------------
with tab1:
    st.header("📂 Dataset Exploration & Eigenfaces")
    
    col1, col2 = st.columns([1, 2])
    
    with col1:
        st.subheader("Dataset Summary")
        st.write(f"**Total Identities Loaded:** {len(all_identities)}")
        st.write(f"**Enrolled (Training):** {len(enrolled_identities)}")
        st.write(f"**Imposters (Excluded):** {len(imposter_identities)}")
        st.write(f"**Training Set Size:** {X_train.shape[1]} images")
        st.write(f"**Enrolled Test Set Size:** {X_test.shape[1]} images")
        st.write(f"**Imposter Test Set Size:** {X_imposter.shape[1]} images")
        
        # Display sample subject select
        st.subheader("Browse Raw Images")
        selected_subject = st.selectbox("Select Subject", all_identities)
        if selected_subject in image_data:
            subject_imgs = image_data[selected_subject]
            img_idx = st.slider("Select Image Index", 0, len(subject_imgs)-1, 0)
            img_flat = subject_imgs[img_idx]
            img_rescaled = (img_flat.reshape(100, 100) * 255.0).astype(np.uint8)
            st.image(img_rescaled, caption=f"{selected_subject} - Image {img_idx}", width=200, clamp=True)
            
    with col2:
        st.subheader("PCA Visualization")
        if X_train.shape[1] > 0:
            # Fit a temporary PCA just for visualization of eigenfaces
            temp_pca = PCAFaceRecognizer(k=k)
            explained_var_ratio = temp_pca.fit(X_train, y_train)
            
            # Show Mean Face
            col_m1, col_m2 = st.columns([1, 3])
            with col_m1:
                st.write("**Average Face (Mean Face $M$):**")
                mean_img = (temp_pca.mean_face.reshape(100, 100) * 255.0).astype(np.uint8)
                st.image(mean_img, width=150, clamp=True)
            with col_m2:
                # Cumulative variance
                cum_var = np.cumsum(explained_var_ratio) * 100
                st.write("**PCA Explained Variance:**")
                fig_var, ax_var = plt.subplots(figsize=(6, 2.8))
                ax_var.plot(range(1, len(cum_var)+1), cum_var, marker='.', color='#00f2fe')
                ax_var.set_xlabel("No. of Components", fontsize=8)
                ax_var.set_ylabel("Cumulative Explained Var (%)", fontsize=8)
                ax_var.grid(True, linestyle=':', alpha=0.5)
                ax_var.tick_params(labelsize=7)
                st.pyplot(fig_var)
                plt.close(fig_var)
            
            # Show Eigenfaces
            st.write(rf"**Top Eigenfaces ($\Phi_{{row\_i}}$) for $k={k}$:**")
            num_eigen_to_show = min(k, 10)
            cols_eigen = st.columns(num_eigen_to_show)
            for i in range(num_eigen_to_show):
                with cols_eigen[i]:
                    eigenface = temp_pca.eigenfaces[i].reshape(100, 100)
                    # Normalize to [0, 255] for plotting
                    ef_min, ef_max = eigenface.min(), eigenface.max()
                    if ef_max > ef_min:
                        eigenface_norm = (eigenface - ef_min) / (ef_max - ef_min) * 255.0
                    else:
                        eigenface_norm = eigenface * 255.0
                    eigenface_norm = eigenface_norm.astype(np.uint8)
                    st.image(eigenface_norm, caption=f"PC {i+1}", width=90, clamp=True)
        else:
            st.warning("Please select Enrolled Identities to fit PCA.")

# ----------------- TAB 2: Training & Metrics -----------------
with tab2:
    st.header("📊 Model Training & Experiments")
    
    col_t1, col_t2 = st.columns([1, 1])
    
    with col_t1:
        st.subheader("Train the PCA + ANN Model")
        
        # Check configuration change
        current_params = (tuple(sorted(enrolled_identities)), train_ratio, k, hidden_dim, activation, lr, epochs)
        if st.session_state.classifier is not None and st.session_state.trained_params != current_params:
            st.info("⚠️ Parameters changed! Please retrain the model to apply updates.")
            
        if st.button("🚀 Train Model"):
            with st.spinner("Training PCA + Neural Network..."):
                classifier = FaceClassifier(k=k, hidden_dim=hidden_dim, activation=activation)
                losses = classifier.fit(
                    X_train, y_train, label_to_name, name_to_label, 
                    epochs=int(epochs), lr=lr, verbose=False
                )
                st.session_state.classifier = classifier
                st.session_state.losses = losses
                st.session_state.trained_params = current_params
                st.success("🎉 Model trained successfully!")
                
        # Display training results if available
        if st.session_state.classifier is not None:
            classifier = st.session_state.classifier
            losses = st.session_state.losses
            
            # Loss plot
            fig_loss, ax_loss = plt.subplots(figsize=(6, 3))
            ax_loss.plot(losses, color='#4facfe', linewidth=2)
            ax_loss.set_title("ANN Training Loss Curve", fontsize=10)
            ax_loss.set_xlabel("Epoch", fontsize=8)
            ax_loss.set_ylabel("Loss", fontsize=8)
            ax_loss.grid(True, linestyle=':', alpha=0.5)
            ax_loss.tick_params(labelsize=8)
            st.pyplot(fig_loss)
            plt.close(fig_loss)
            
            st.write(f"**Final Training Loss:** {losses[-1]:.5f}")
            
    with col_t2:
        st.subheader("Model Performance Evaluation")
        
        if st.session_state.classifier is not None:
            classifier = st.session_state.classifier
            
            # Evaluate model
            false_acceptances = 0
            false_rejections = 0
            correct_classifications = 0
            
            n_enrolled_test = X_test.shape[1]
            n_imposters = X_imposter.shape[1]
            
            # Enrolled test predictions
            enrolled_results = []
            for i in range(n_enrolled_test):
                I = X_test[:, i:i+1]
                true_label = y_test[i]
                true_name = name_to_label[true_label]
                
                pred_name, _, confidence, _, _ = classifier.predict(I, threshold_method=threshold_method, threshold_val=threshold_val)
                enrolled_results.append((true_name, pred_name))
                
                if pred_name == "Not Enrolled":
                    false_rejections += 1
                elif pred_name == true_name:
                    correct_classifications += 1
                    
            # Imposter test predictions
            for i in range(n_imposters):
                I = X_imposter[:, i:i+1]
                pred_name, _, _, _, _ = classifier.predict(I, threshold_method=threshold_method, threshold_val=threshold_val)
                if pred_name != "Not Enrolled":
                    false_acceptances += 1
                    
            # Calculate metrics
            far = (false_acceptances / n_imposters * 100) if n_imposters > 0 else 0
            frr = (false_rejections / n_enrolled_test * 100) if n_enrolled_test > 0 else 0
            acc = (correct_classifications / n_enrolled_test * 100) if n_enrolled_test > 0 else 0
            
            # Display metrics card style
            st.markdown(f"""
            <div class="card">
                <h3>Metrics with Current Threshold</h3>
                <p><b>Enrolled Classification Accuracy:</b> {acc:.2f}%</p>
                <p><b>False Acceptance Rate (FAR):</b> {far:.2f}% ({false_acceptances}/{n_imposters} imposters accepted)</p>
                <p><b>False Rejection Rate (FRR):</b> {frr:.2f}% ({false_rejections}/{n_enrolled_test} enrolled users rejected)</p>
            </div>
            """, unsafe_allow_html=True)
            
            # Show distance statistics
            st.write("**Model Training Stats:**")
            st.write(f"- Maximum Eigenspace Distance in Training: `{classifier.max_training_distance:.4f}`")
            st.write(f"- Mean Eigenspace Distance in Training: `{classifier.mean_training_distance:.4f}`")
            st.write(f"- Standard Deviation of Training Distance: `{classifier.std_training_distance:.4f}`")
            
        else:
            st.warning("Please train the model first to see evaluation metrics.")

# ----------------- TAB 3: Live Recognizer -----------------
with tab3:
    st.header("🔍 Test Face Recognition & Imposter Detection")
    
    if st.session_state.classifier is None:
        st.warning("Please train the model in the 'Training & Metrics' tab before using the Recognizer.")
    else:
        classifier = st.session_state.classifier
        
        col_r1, col_r2 = st.columns([1, 2])
        
        with col_r1:
            st.subheader("Select Test Image")
            
            test_source = st.radio("Choose Test Image Source", ["Select from Test Set", "Upload Custom Grayscale Image"])
            
            selected_img = None
            true_identity = "Unknown"
            
            if test_source == "Select from Test Set":
                # Select a group (Enrolled Test vs Imposter)
                test_group = st.selectbox("Select Test Group", ["Enrolled Test Images", "Imposter (Excluded) Images"])
                
                if test_group == "Enrolled Test Images":
                    selected_name = st.selectbox("Select Identity", enrolled_identities)
                    if selected_name in image_data:
                        # Fetch test images (index >= train_ratio * len)
                        images = image_data[selected_name]
                        n_train = int(len(images) * train_ratio)
                        test_imgs = images[n_train:]
                        img_idx = st.slider("Select Image", 0, len(test_imgs)-1, 0, key="live_enrolled_slider")
                        selected_img = test_imgs[img_idx]
                        true_identity = selected_name
                else:
                    if len(imposter_identities) == 0:
                        st.warning("No imposter identities available. Uncheck some identities in the sidebar to create imposters.")
                    else:
                        selected_name = st.selectbox("Select Imposter Identity", imposter_identities)
                        if selected_name in image_data:
                            images = image_data[selected_name]
                            img_idx = st.slider("Select Image", 0, len(images)-1, 0, key="live_imposter_slider")
                            selected_img = images[img_idx]
                            true_identity = selected_name
            else:
                # Custom upload
                uploaded_file = st.file_uploader("Upload Grayscale Image (100x100 pixels preferred)", type=["jpg", "jpeg", "png"])
                if uploaded_file is not None:
                    # Read image
                    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
                    img = cv2.imdecode(file_bytes, cv2.IMREAD_GRAYSCALE)
                    if img is not None:
                        img_resized = cv2.resize(img, (100, 100))
                        selected_img = img_resized.flatten() / 255.0
                        true_identity = "Uploaded Image (Unknown)"
            
            # Display raw image
            if selected_img is not None:
                img_display = (selected_img.reshape(100, 100) * 255.0).astype(np.uint8)
                st.image(img_display, caption=f"Selected Face (True Identity: {true_identity})", width=200, clamp=True)
                
        with col_r2:
            st.subheader("Recognition Decision & Visualizations")
            
            if selected_img is not None:
                # Predict
                I = selected_img.reshape(-1, 1)
                pred_name, probs, confidence, rec_error, min_dist = classifier.predict(
                    I, threshold_method=threshold_method, threshold_val=threshold_val
                )
                
                # Show Decision Card
                is_correct = (pred_name == true_identity) or (pred_name == "Not Enrolled" and true_identity in imposter_identities)
                color = "#2ca02c" if is_correct else "#d62728"
                border_color = "#34eb77" if is_correct else "#eb3434"
                
                st.markdown(f"""
                <div style="background-color: #1e222b; padding: 20px; border-radius: 12px; border-left: 8px solid {border_color}; border-right: 1px solid #2d3139; border-top: 1px solid #2d3139; border-bottom: 1px solid #2d3139; margin-bottom: 20px;">
                    <h2 style="margin: 0; color: {border_color}; font-size: 24px;">Prediction: {pred_name}</h2>
                    <p style="margin: 5px 0 0 0; color: #a0a0a0;">True Identity: <b>{true_identity}</b></p>
                    <p style="margin: 5px 0 0 0; color: #a0a0a0;">Match: <b>{"CORRECT" if is_correct else "INCORRECT"}</b></p>
                </div>
                """, unsafe_allow_html=True)
                
                # Display metrics
                col_m1, col_m2, col_m3 = st.columns(3)
                with col_m1:
                    st.metric("Neural Net Confidence", f"{confidence * 100:.1f}%")
                with col_m2:
                    st.metric("Min Eigenspace Distance", f"{min_dist:.4f}")
                with col_m3:
                    st.metric("PCA Reconstruction Error", f"{rec_error:.4f}")
                
                # Show original, reconstructed, and reconstruction error side-by-side
                st.write("**Face Reconstruction Verification:**")
                col_rec1, col_rec2, col_rec3 = st.columns([1, 1, 1.5])
                
                with col_rec1:
                    st.image(img_display, caption="Original Image", width=120, clamp=True)
                with col_rec2:
                    # Reconstruct
                    Omega = classifier.pca.transform(I)
                    I_rec = classifier.pca.reconstruct(Omega)
                    I_rec_display = (np.clip(I_rec.reshape(100, 100), 0, 1) * 255.0).astype(np.uint8)
                    st.image(I_rec_display, caption=f"Reconstruction ($k={k}$)", width=120, clamp=True)
                with col_rec3:
                    # Diff image
                    diff_img = np.abs(selected_img.reshape(100, 100) - np.clip(I_rec.reshape(100, 100), 0, 1))
                    diff_display = (diff_img * 255.0).astype(np.uint8)
                    st.image(diff_display, caption="Difference Map (Error)", width=120, clamp=True)
                
                # Softmax probabilities chart
                st.write("**ANN Output Class Probabilities:**")
                sorted_probs = sorted(probs.items(), key=lambda x: x[1])
                names = [x[0] for x in sorted_probs]
                values = [x[1] for x in sorted_probs]
                
                fig_probs, ax_probs = plt.subplots(figsize=(6, 2.5))
                bars = ax_probs.barh(names, values, color='#4facfe')
                ax_probs.set_xlim(0, 1.05)
                ax_probs.grid(True, axis='x', linestyle=':', alpha=0.5)
                ax_probs.tick_params(labelsize=8)
                
                # Highlight predicted class bar
                for idx, name in enumerate(names):
                    if name == pred_name:
                        bars[idx].set_color('#00f2fe')
                        
                st.pyplot(fig_probs)
                plt.close(fig_probs)
