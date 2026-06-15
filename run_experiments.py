import os
import numpy as np
import matplotlib.pyplot as plt
from pca_ann import load_dataset, partition_dataset, FaceClassifier

def main():
    print("=" * 60)
    print("Running PCA + ANN Face Recognition Experiments")
    print("=" * 60)

    # 1. Setup paths and parameters
    dataset_dir = "data/dataset"
    if not os.path.exists(dataset_dir):
        print(f"Error: Dataset directory {dataset_dir} does not exist.")
        return

    # Define enrolled and imposter identities
    # Enrolled: 7 identities, Imposters: 2 identities
    all_identities = ['Aamir', 'Ajay', 'Akshay', 'Alia', 'Amitabh', 'Deepika', 'Disha', 'Farhan', 'Ileana']
    enrolled_identities = ['Aamir', 'Ajay', 'Akshay', 'Alia', 'Amitabh', 'Deepika', 'Disha']
    imposter_identities = ['Farhan', 'Ileana']

    print(f"Loading dataset from: {dataset_dir}")
    image_data = load_dataset(dataset_dir, target_size=(100, 100))
    print(f"Successfully loaded {len(image_data)} identities.")
    
    # 2. Partition dataset
    print("\nPartitioning dataset (60% training, 40% testing for enrolled; 100% testing for imposters)...")
    X_train, y_train, X_test, y_test, X_imposter, y_imposter, label_to_name, name_to_label = partition_dataset(
        image_data, enrolled_identities, imposter_identities, train_ratio=0.6
    )
    
    print(f"Training samples (Enrolled): {X_train.shape[1]}")
    print(f"Test samples (Enrolled): {X_test.shape[1]}")
    print(f"Imposter samples (Unenrolled): {X_imposter.shape[1]}")
    print(f"Enrolled Identities: {enrolled_identities}")
    print(f"Imposter Identities: {imposter_identities}")
    print("-" * 60)

    # ----------------------------------------------------
    # Experiment A: Change value of k and see classification accuracy
    # ----------------------------------------------------
    print("\nExperiment A: Sweeping k values to measure classification accuracy...")
    k_values = [2, 5, 10, 15, 20, 30, 40, 50, 60, 80, 100]
    accuracies = []

    # Fix ANN parameters for comparison
    epochs = 800
    lr = 0.15
    hidden_dim = 64
    activation = 'sigmoid'

    for k in k_values:
        print(f"Training PCA + ANN with k = {k:3d}...", end="", flush=True)
        classifier = FaceClassifier(k=k, hidden_dim=hidden_dim, activation=activation)
        classifier.fit(X_train, y_train, label_to_name, name_to_label, epochs=epochs, lr=lr, verbose=False)
        
        # Test accuracy on enrolled test set (without imposter thresholding)
        correct = 0
        total = X_test.shape[1]
        for i in range(total):
            I = X_test[:, i:i+1]
            true_label = y_test[i]
            # No imposter detection during pure accuracy check (use softmax with threshold 0)
            pred_name, _, _, _, _ = classifier.predict(I, threshold_method='softmax', threshold_val=0.0)
            if pred_name == name_to_label[true_label]:
                correct += 1
        
        accuracy = (correct / total) * 100
        accuracies.append(accuracy)
        print(f" Accuracy: {accuracy:.2f}%")

    # Plot Accuracy vs k
    plt.figure(figsize=(10, 6))
    plt.plot(k_values, accuracies, marker='o', linestyle='-', color='#1f77b4', linewidth=2, markersize=8)
    plt.title('Face Recognition Accuracy vs. Number of Principal Components ($k$)', fontsize=14, pad=15)
    plt.xlabel('Number of Principal Components ($k$)', fontsize=12)
    plt.ylabel('Classification Accuracy (%)', fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.xticks(k_values)
    plt.ylim(0, 105)
    
    # Add accuracy labels on points
    for k, acc in zip(k_values, accuracies):
        plt.text(k, acc + 2, f"{acc:.1f}%", ha='center', va='bottom', fontsize=9, fontweight='semibold')
        
    plot_path_k = "accuracy_vs_k.png"
    plt.savefig(plot_path_k, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"\nSaved Accuracy vs. k plot to: {plot_path_k}")

    # ----------------------------------------------------
    # Experiment B: Evaluate Imposter Detection Metrics
    # ----------------------------------------------------
    print("\n" + "=" * 60)
    print("Experiment B: Evaluating Imposter Detection")
    print("=" * 60)
    
    # Choose optimal k from search
    optimal_k = k_values[np.argmax(accuracies)]
    print(f"Selected optimal k = {optimal_k} based on training accuracy.")
    
    classifier = FaceClassifier(k=optimal_k, hidden_dim=hidden_dim, activation=activation)
    classifier.fit(X_train, y_train, label_to_name, name_to_label, epochs=epochs, lr=lr, verbose=False)
    
    # Sweep Softmax confidence threshold
    thresholds = np.linspace(0.1, 0.95, 18)
    far_list = []
    frr_list = []
    enrolled_acc_list = []
    
    n_enrolled_test = X_test.shape[1]
    n_imposters = X_imposter.shape[1]
    
    print("\nSweeping softmax confidence threshold:")
    print(f"{'Threshold':10s} | {'Enrolled Acc':12s} | {'FAR (False Accept)':18s} | {'FRR (False Reject)':18s}")
    print("-" * 68)
    
    for th in thresholds:
        false_acceptances = 0
        false_rejections = 0
        correct_classifications = 0
        
        # Test on Enrolled Test Set
        for i in range(n_enrolled_test):
            I = X_test[:, i:i+1]
            true_label = y_test[i]
            true_name = name_to_label[true_label]
            
            pred_name, _, confidence, _, _ = classifier.predict(I, threshold_method='softmax', threshold_val=th)
            
            if pred_name == "Not Enrolled":
                # False rejection: enrolled user rejected as imposter
                false_rejections += 1
            elif pred_name == true_name:
                correct_classifications += 1
                
        # Test on Imposters
        for i in range(n_imposters):
            I = X_imposter[:, i:i+1]
            pred_name, _, _, _, _ = classifier.predict(I, threshold_method='softmax', threshold_val=th)
            
            if pred_name != "Not Enrolled":
                # False acceptance: imposter accepted as enrolled user
                false_acceptances += 1
                
        far = (false_acceptances / n_imposters) * 100
        frr = (false_rejections / n_enrolled_test) * 100
        enrolled_acc = (correct_classifications / n_enrolled_test) * 100
        
        far_list.append(far)
        frr_list.append(frr)
        enrolled_acc_list.append(enrolled_acc)
        
        print(f"{th:10.2f} | {enrolled_acc:11.1f}% | {far:16.1f}% | {frr:16.1f}%")

    # Plot FAR vs FRR
    plt.figure(figsize=(10, 6))
    plt.plot(thresholds, far_list, marker='s', linestyle='-', color='#d62728', linewidth=2, label='False Acceptance Rate (FAR)')
    plt.plot(thresholds, frr_list, marker='^', linestyle='-', color='#2ca02c', linewidth=2, label='False Rejection Rate (FRR)')
    plt.plot(thresholds, enrolled_acc_list, marker='o', linestyle='--', color='#7f7f7f', linewidth=1.5, label='Enrolled Recognition Accuracy')
    
    # Find Equal Error Rate (EER) index approximately
    diffs = np.abs(np.array(far_list) - np.array(frr_list))
    eer_idx = np.argmin(diffs)
    plt.axvline(x=thresholds[eer_idx], color='#9467bd', linestyle=':', label=f'Approx. EER Threshold ({thresholds[eer_idx]:.2f})')
    
    plt.title('Imposter Detection Trade-off: FAR, FRR, and Accuracy vs. Confidence Threshold', fontsize=12, pad=15)
    plt.xlabel('Confidence Threshold (Softmax Probability)', fontsize=12)
    plt.ylabel('Rate (%)', fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.xticks(np.arange(0.1, 1.0, 0.1))
    plt.ylim(-5, 105)
    plt.legend(loc='best', frameon=True, facecolor='white', framealpha=0.9)
    
    plot_path_imposter = "imposter_metrics.png"
    plt.savefig(plot_path_imposter, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"\nSaved Imposter Metrics plot to: {plot_path_imposter}")
    print("=" * 60)
    print("Experiments Finished Successfully!")
    print("=" * 60)

if __name__ == "__main__":
    main()
