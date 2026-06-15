import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from training.trainer import train_one_epoch, evaluate
from models.cnn_cbam import SER_CNN_CBAM
from config import cfg
import os

def fine_tune_model(pretrained_path, train_samples, val_samples, test_samples,
                    target_label_to_id, device, output_dir, fine_tune_lr=1e-4,
                    epochs=100, patience=10):
    os.makedirs(output_dir, exist_ok=True)
    num_classes = len(target_label_to_id)
    model = SER_CNN_CBAM(num_classes).to(device)
    # Load pretrained weights (ignore fc2)
    pretrained = torch.load(pretrained_path, map_location=device)
    model_dict = model.state_dict()
    pretrained = {k: v for k, v in pretrained.items() if k in model_dict and v.shape == model_dict[k].shape}
    model_dict.update(pretrained)
    model.load_state_dict(model_dict)

    from data.dataset import SERDataset
    train_ds = SERDataset(train_samples, target_label_to_id, augment=True)
    val_ds   = SERDataset(val_samples,   target_label_to_id, augment=False)
    test_ds  = SERDataset(test_samples,  target_label_to_id, augment=False)

    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True, num_workers=0)
    val_loader   = DataLoader(val_ds,   batch_size=cfg.batch_size, shuffle=False, num_workers=0)
    test_loader  = DataLoader(test_ds,  batch_size=cfg.batch_size, shuffle=False, num_workers=0)

    optimizer = optim.Adam(model.parameters(), lr=fine_tune_lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min',
                                                     factor=cfg.lr_scheduler_factor,
                                                     patience=cfg.lr_scheduler_patience,
                                                     min_lr=cfg.min_lr)
    criterion = nn.CrossEntropyLoss()

    best_val_acc = 0
    no_improve = 0
    best_path = os.path.join(output_dir, 'best_finetuned.pth')
    for epoch in range(1, epochs+1):
        train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, criterion, device)
        val_loss, val_acc, _, _ = evaluate(model, val_loader, criterion, device)
        scheduler.step(val_loss)
        print(f"Epoch {epoch:3d} | Train Acc {train_acc:.4f} | Val Acc {val_acc:.4f}")
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), best_path)
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break
    model.load_state_dict(torch.load(best_path))
    _, test_acc, true_labels, pred_labels = evaluate(model, test_loader, criterion, device)
    from evaluation.evaluator import compute_metrics
    wa, ua, cm = compute_metrics(true_labels, pred_labels)
    return wa, ua, cm, true_labels, pred_labels