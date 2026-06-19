import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from data.cifar import CifarArrayDataset, load_cifar10, load_cifar100, load_dtd, load_svhn
from method.cifar_resnet import CifarResNet
from method.kpca_detector import fit_nystrom_kpca, fit_rff_kpca


def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def train_model(args, device):
    ckpt_path = Path(args.checkpoint_path) if args.checkpoint_path else Path(args.output_dir) / "cifar_resnet.pt"
    blocks = tuple(int(item) for item in args.blocks.split(","))
    model = CifarResNet(width=args.width, blocks=blocks, feature_dim=args.feature_dim).to(device)
    if ckpt_path.exists() and not args.force_train:
        model.load_state_dict(torch.load(ckpt_path, map_location=device)["model"])
        return model

    train_images, train_labels = load_cifar10(args.cifar10_dir, train=True)
    train_set = CifarArrayDataset(train_images, train_labels, train=True, max_samples=args.train_samples, seed=args.seed)
    loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, num_workers=args.workers, pin_memory=True)
    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, weight_decay=5e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    criterion = torch.nn.CrossEntropyLoss()
    model.train()
    for epoch in range(args.epochs):
        total_loss = 0.0
        correct = 0
        seen = 0
        for x, y in loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * x.size(0)
            correct += int((logits.argmax(1) == y).sum().item())
            seen += x.size(0)
        scheduler.step()
        print(f"epoch={epoch + 1} loss={total_loss / seen:.4f} train_acc={100.0 * correct / seen:.2f}")
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "args": vars(args)}, ckpt_path)
    return model


@torch.no_grad()
def extract(model, images, labels, args, device, train=False, max_samples=None, seed=0):
    dataset = CifarArrayDataset(images, labels, train=train, max_samples=max_samples, seed=seed)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.workers, pin_memory=True)
    model.eval()
    logits_all, features_all, labels_all = [], [], []
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        logits, features = model(x, return_features=True)
        logits_all.append(logits.cpu().numpy())
        features_all.append(features.cpu().numpy())
        labels_all.append(y.numpy())
    return np.concatenate(features_all), np.concatenate(logits_all), np.concatenate(labels_all)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cifar10-dir", default="data/downloads/cifar-10-batches-py")
    parser.add_argument("--cifar100-dir", default="data/downloads/cifar-100-python")
    parser.add_argument("--svhn-dir", default="data/downloads/svhn")
    parser.add_argument("--dtd-dir", default="data/downloads/dtd/dtd")
    parser.add_argument("--ood-dataset", choices=["cifar100", "svhn", "dtd"], default="cifar100")
    parser.add_argument("--output-dir", default="outputs/cifar10_cifar100")
    parser.add_argument("--checkpoint-path", default=None)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--train-samples", type=int, default=50000)
    parser.add_argument("--fit-samples", type=int, default=20000)
    parser.add_argument("--test-samples", type=int, default=10000)
    parser.add_argument("--ood-samples", type=int, default=10000)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--lr", type=float, default=0.08)
    parser.add_argument("--width", type=int, default=32)
    parser.add_argument("--blocks", default="2,2,2")
    parser.add_argument("--feature-dim", type=int, default=128)
    parser.add_argument("--rff-m", type=int, default=512)
    parser.add_argument("--nys-m", type=int, default=512)
    parser.add_argument("--rff-gamma", type=float, default=2.0)
    parser.add_argument("--nys-gamma", type=float, default=0.5)
    parser.add_argument("--rff-var", type=float, default=0.55)
    parser.add_argument("--nys-var", type=float, default=0.995)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--force-train", action="store_true")
    args = parser.parse_args()

    set_seed(args.seed)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device={device}")

    model = train_model(args, device)
    train_images, train_labels = load_cifar10(args.cifar10_dir, train=True)
    test_images, test_labels = load_cifar10(args.cifar10_dir, train=False)
    if args.ood_dataset == "cifar100":
        ood_images, ood_labels = load_cifar100(args.cifar100_dir, train=False)
    elif args.ood_dataset == "svhn":
        ood_images, ood_labels = load_svhn(args.svhn_dir)
    else:
        ood_images, ood_labels = load_dtd(args.dtd_dir)

    fit_features, fit_logits, _ = extract(
        model, train_images, train_labels, args, device, max_samples=args.fit_samples, seed=args.seed + 1
    )
    in_features, in_logits, in_labels = extract(
        model, test_images, test_labels, args, device, max_samples=args.test_samples, seed=args.seed + 2
    )
    ood_features, ood_logits, _ = extract(
        model, ood_images, ood_labels, args, device, max_samples=args.ood_samples, seed=args.seed + 3
    )
    in_acc = float((in_logits.argmax(axis=1) == in_labels).mean() * 100.0)
    np.savez_compressed(
        output_dir / "feature_cache.npz",
        fit_features=fit_features,
        fit_logits=fit_logits,
        in_features=in_features,
        in_logits=in_logits,
        in_labels=in_labels,
        ood_features=ood_features,
        ood_logits=ood_logits,
    )

    rff = fit_rff_kpca(fit_features, gamma=args.rff_gamma, num_features=args.rff_m, exp_var_ratio=args.rff_var, seed=args.seed)
    nys = fit_nystrom_kpca(fit_features, fit_logits, gamma=args.nys_gamma, num_landmarks=args.nys_m, exp_var_ratio=args.nys_var)

    np.savez_compressed(
        output_dir / "kpca_scores.npz",
        kpca_rff_in=rff.score(in_features),
        kpca_rff_ood=rff.score(ood_features),
        kpca_nys_in=nys.score(in_features),
        kpca_nys_ood=nys.score(ood_features),
        kpca_rff_storage_mib=np.array(rff.storage_mib),
        kpca_nys_storage_mib=np.array(nys.storage_mib),
        in_accuracy=np.array(in_acc),
    )
    with (output_dir / "method_config.json").open("w") as handle:
        json.dump(vars(args), handle, indent=2, sort_keys=True)
    print(f"wrote {output_dir / 'kpca_scores.npz'} in_acc={in_acc:.2f}")


if __name__ == "__main__":
    main()
