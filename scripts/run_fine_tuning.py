import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import random
import numpy as np
import torch
from config import cfg
from data.loaders import scan_ravdess, scan_tess, scan_cremad, scan_iemocap
from fine_tuning.fine_tuner import fine_tune_model
from evaluation.evaluator import compute_metrics
from visualization.plotter import plot_confusion_matrix

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def get_train_val_test_split(samples):
    indices = list(range(len(samples)))
    random.shuffle(indices)
    n = len(indices)
    n_train = int(cfg.train_ratio * n)
    n_val = int(cfg.val_ratio * n)
    train_idx = indices[:n_train]
    val_idx = indices[n_train:n_train+n_val]
    test_idx = indices[n_train+n_val:]
    return [samples[i] for i in train_idx], [samples[i] for i in val_idx], [samples[i] for i in test_idx]

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', type=str, required=True, choices=['ravdess','tess','crema-d','iemocap'])
    parser.add_argument('--target', type=str, required=True, choices=['ravdess','tess','crema-d','iemocap'])
    parser.add_argument('--output_dir', type=str, default=None)
    args = parser.parse_args()

    set_seed(42)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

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

    source_samples = scan_funcs[args.source](paths[args.source])
    target_samples = scan_funcs[args.target](paths[args.target])

    train_t, val_t, test_t = get_train_val_test_split(target_samples)
    target_label_to_id = {emo: i for i, emo in enumerate(emotion_lists[args.target])}

    pretrained_path = os.path.join(cfg.output_root, args.source, 'best_model.pth')
    if not os.path.exists(pretrained_path):
        print(f"Pretrained model not found: {pretrained_path}")
        return

    out_dir = args.output_dir if args.output_dir else f'./results_fine_tuning/{args.source}_to_{args.target}'
    wa, ua, cm, true_labels, pred_labels = fine_tune_model(
        pretrained_path, train_t, val_t, test_t, target_label_to_id, device, out_dir
    )
    print(f"Fine-tune {args.source} -> {args.target}: WA={wa:.4f}, UA={ua:.4f}")

    with open(os.path.join(out_dir, 'metrics.txt'), 'w') as f:
        f.write(f"WA: {wa:.4f}\nUA: {ua:.4f}\n")
    class_names = emotion_lists[args.target]
    plot_confusion_matrix(cm, class_names, f'{args.source}->{args.target}',
                          os.path.join(out_dir, 'confusion_matrix.png'))

if __name__ == '__main__':
    main()