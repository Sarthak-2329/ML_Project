import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

def plot_confusion_matrix(cm, class_names, title, save_path):
    plt.figure(figsize=(10,8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names)
    plt.title(title)
    plt.ylabel('True')
    plt.xlabel('Predicted')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()

def plot_loss_curves(train_losses, val_losses, save_path):
    plt.figure(figsize=(12,4))
    plt.subplot(1,2,1)
    plt.plot(train_losses, label='Train Loss')
    plt.plot(val_losses, label='Val Loss')
    plt.legend()
    plt.title('Loss Curves')
    plt.savefig(save_path, dpi=150)
    plt.close()

def plot_pca_tsne(features, labels, class_names, save_path, max_points=2000):
    # features: numpy array (n_samples, feature_dim)
    if features.shape[0] > max_points:
        idx = np.random.choice(features.shape[0], max_points, replace=False)
        features = features[idx]
        labels = labels[idx]
    pca = PCA(n_components=2)
    pca_result = pca.fit_transform(features)
    tsne = TSNE(n_components=2, random_state=42, perplexity=30)
    tsne_result = tsne.fit_transform(features)
    fig, (ax1, ax2) = plt.subplots(1,2, figsize=(12,5))
    scatter1 = ax1.scatter(pca_result[:,0], pca_result[:,1], c=labels, cmap='tab10', alpha=0.7)
    ax1.set_title('PCA')
    scatter2 = ax2.scatter(tsne_result[:,0], tsne_result[:,1], c=labels, cmap='tab10', alpha=0.7)
    ax2.set_title('t-SNE')
    fig.colorbar(scatter1, ax=[ax1, ax2], ticks=range(len(class_names)), label='Emotion')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()