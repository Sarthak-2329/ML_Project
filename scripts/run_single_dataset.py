import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import random
import numpy as np
import torch
from torch.utils.data import DataLoader
from config import cfg
from data.loaders import scan_ravdess, scan_tess, scan_cremad, scan_iemocap
from data.dataset import SERDataset
from models.cnn_cbam import SER_CNN_CBAM
from training.trainer import train_model
from evaluation.evaluator import compute_metrics
from visualization.plotter import plot_confusion_matrix, plot_loss_curves

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=str, required=True, choices=['ravdess','tess','crema-d','iemocap'])
    parser.add_argument('--output_dir', type=str, default=None)
    args = parser.parse_args()

    set_seed(42)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Load dataset
    scan_funcs = {
        'ravdess': scan_ravdess,
        'tess': scan_tess,
        'crema-d': scan_cremad,
        'iemocap': scan_iemocap
    }
    paths = {
        'ravdess': cfg.ravdess_path,
        'tess': cfg.tess_path,
        'crema-d': cfg.crema_d_path,
        'iemocap': cfg.iemocap_path
    }
    emotion_lists = {
        'ravdess': ['neutral','calm','happiness','sadness','anger','fear','disgust','surprise'],
        'tess': ['anger','disgust','fear','happiness','neutral','surprise','sadness'],
        'crema-d': ['anger','disgust','fear','happiness','neutral','sadness'],
        'iemocap': ['anger','happiness','sadness','neutral']
    }
    samples = scan_funcs[args.dataset](paths[args.dataset])
    print(f"Loaded {len(samples)} samples")
    label_to_id = {emo: i for i, emo in enumerate(emotion_lists[args.dataset])}

    # Split
    indices = list(range(len(samples)))
    random.shuffle(indices)
    n = len(indices)
    n_train = int(cfg.train_ratio * n)
    n_val = int(cfg.val_ratio * n)
    train_idx = indices[:n_train]
    val_idx = indices[n_train:n_train+n_val]
    test_idx = indices[n_train+n_val:]

    train_ds = SERDataset([samples[i] for i in train_idx], label_to_id, augment=True)
    val_ds   = SERDataset([samples[i] for i in val_idx],   label_to_id, augment=False)
    test_ds  = SERDataset([samples[i] for i in test_idx],  label_to_id, augment=False)

    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True, num_workers=0)
    val_loader   = DataLoader(val_ds,   batch_size=cfg.batch_size, shuffle=False, num_workers=0)
    test_loader  = DataLoader(test_ds,  batch_size=cfg.batch_size, shuffle=False, num_workers=0)

    model = SER_CNN_CBAM(num_classes=len(label_to_id)).to(device)
    out_dir = args.output_dir if args.output_dir else os.path.join(cfg.output_root, args.dataset)
    os.makedirs(out_dir, exist_ok=True)
    save_path = os.path.join(out_dir, 'best_model.pth')

    test_acc, true_labels, pred_labels, best_val_acc = train_model(
        model, train_loader, val_loader, test_loader, cfg, device, save_path
    )
    wa, ua, cm = compute_metrics(true_labels, pred_labels)
    print(f"Test WA: {wa:.4f}, UA: {ua:.4f}")

    # Save results
    with open(os.path.join(out_dir, 'metrics.txt'), 'w') as f:
        f.write(f"Test WA: {wa:.4f}\nTest UA: {ua:.4f}\nBest val acc: {best_val_acc:.4f}\n")
    class_names = emotion_lists[args.dataset]
    plot_confusion_matrix(cm, class_names, f'{args.dataset} Confusion Matrix',
                          os.path.join(out_dir, 'confusion_matrix.png'))

if __name__ == '__main__':
    main()