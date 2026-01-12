import argparse
import yaml
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm
import numpy as np

from data.dataset import MicroDopplerDataset
from models.decomposed_net import SpatioTemporalDecomposedNet
from utils.misc import set_seed, get_logger, AverageMeter


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    losses = AverageMeter()
    correct = 0
    total = 0

    pbar = tqdm(loader, desc="Training", leave=False)
    for inputs, labels in pbar:
        inputs, labels = inputs.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()

        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        losses.update(loss.item(), inputs.size(0))
        _, predicted = torch.max(outputs, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

        pbar.set_postfix({'loss': losses.avg})

    acc = 100 * correct / total
    return losses.avg, acc


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    losses = AverageMeter()
    correct = 0
    total = 0

    for inputs, labels in loader:
        inputs, labels = inputs.to(device), labels.to(device)
        outputs = model(inputs)
        loss = criterion(outputs, labels)  # 这里会自动使用传入的 CrossEntropyLoss

        losses.update(loss.item(), inputs.size(0))
        _, predicted = torch.max(outputs, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

    acc = 100 * correct / total
    return losses.avg, acc


def main(config_path):
    # 1. Load Config
    with open(config_path, 'r') as f:
        cfg = yaml.safe_load(f)

    # 2. Setup
    save_dir = os.path.join(cfg['save_dir'], cfg['experiment_name'])
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)

    logger = get_logger(save_dir, cfg['experiment_name'])
    set_seed(cfg['seed'])
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Using device: {device}")

    # 3. Prepare Data
    logger.info("Initializing Dataset...")
    train_dataset = MicroDopplerDataset(cfg['data']['root_dir'], split="train", transform=None)

    stats_path = os.path.join(save_dir, 'norm_stats.npz')
    if os.path.exists(stats_path):
        logger.info("Loading existing normalization stats...")
        loaded = np.load(stats_path)
        norm_stats = {'mean': loaded['mean'], 'std': loaded['std']}
        train_dataset.norm_stats = norm_stats
    else:
        norm_stats = train_dataset.calculate_norm_stats()
        np.savez(stats_path, mean=norm_stats['mean'], std=norm_stats['std'])
        logger.info(f"Saved stats to {stats_path}")

    test_dataset = MicroDopplerDataset(cfg['data']['root_dir'], split="test", transform=None, norm_stats=norm_stats)

    train_loader = DataLoader(train_dataset, batch_size=cfg['data']['batch_size'], shuffle=True,
                              num_workers=cfg['data']['num_workers'], pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=cfg['data']['batch_size'], shuffle=False,
                             num_workers=cfg['data']['num_workers'], pin_memory=True)

    # 4. Model & Optimizer
    model = SpatioTemporalDecomposedNet(
        num_classes=cfg['data']['num_classes'],
        in_channels=cfg['data']['input_channels'],
        dropout=cfg['model']['dropout']
    ).to(device)

    optimizer = optim.AdamW(model.parameters(), lr=cfg['train']['learning_rate'],
                            weight_decay=cfg['train']['weight_decay'])

    # [修改]: 使用标准的 CrossEntropyLoss
    criterion = nn.CrossEntropyLoss()
    logger.info("Using Cross Entropy Loss")

    # 5. Training Loop
    logger.info("Start Training...")
    best_acc = 0.0

    for epoch in range(cfg['train']['num_epochs']):
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        test_loss, test_acc = evaluate(model, test_loader, criterion, device)

        log_msg = (f"Epoch [{epoch + 1}/{cfg['train']['num_epochs']}] "
                   f"Train Loss: {train_loss:.4f} Acc: {train_acc:.2f}% | "
                   f"Test Loss: {test_loss:.4f} Acc: {test_acc:.2f}%")
        logger.info(log_msg)

        if test_acc > best_acc:
            best_acc = test_acc
            save_path = os.path.join(save_dir, "best_model.pth")
            torch.save(model.state_dict(), save_path)
            logger.info(f"*** Best Model Saved (Acc: {best_acc:.2f}%) ***")

    logger.info(f"Training Complete. Best Accuracy: {best_acc:.2f}%")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Radar HAR Model")
    parser.add_argument('--config', type=str, default='configs/default_config.yaml', help='Path to config file')
    args = parser.parse_args()

    main(args.config)
