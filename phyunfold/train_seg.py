"""
Train SeamNet segmentation model on cleaned GarmentCodeData.

Dual-head architecture:
  - Cut head:  per-edge binary (stitch/cut) prediction
  - Panel head: per-vertex multi-class panel classification

Usage:
  python train_seg.py --epochs 30
  python train_seg.py --resume ./models/seg_net.pth --epochs 50
"""

import os, argparse
import numpy as np
import torch
import torch.nn.functional as F
import trimesh
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

from seg_net import SeamNet
from curvature_utils import mesh_faces_to_edges, compute_2hop_edge_index, compute_curvature


# ====================== Label normalization ======================

def normalize_label(raw):
    """Normalize panel names for consistency.

    Merges instance variants into semantic classes:
      skirt_back_0 → skirt_back, skirt_front_3 → skirt_front
    """
    raw = raw.strip()
    if raw.startswith('ins_'):
        raw = raw[4:]
    raw = __import__('re').sub(r'_\d+$', '', raw)
    mapping = {
        'right sleeve': 'right_sleeve_f',
        'left sleeve': 'left_sleeve_f',
        'pant left': 'pant_f_l',
        'pant right': 'pant_f_r',
    }
    return mapping.get(raw, raw)


# ====================== Dataset ======================

class CleanedMeshDataset(Dataset):
    """Load cleaned garment meshes with semantic labels from data_clean.py output.

    Uses _gt_clean.ply for mesh + _gt_clean_labels.txt for per-vertex labels.
    """

    def __init__(self, data_root, garment_folder='garments_5000_0',
                 body_type='default_body', split='train', max_garments=500,
                 part_to_id=None, num_classes=None):

        data_dir = os.path.join(data_root, garment_folder, body_type)
        entries = sorted([d for d in os.listdir(data_dir)
                          if d.startswith('rand_') and os.path.isdir(os.path.join(data_dir, d))])

        self.samples = []
        for name in entries[:max_garments]:
            cleaned = os.path.join(data_dir, name, f'{name}_gt_clean.ply')
            seg = os.path.join(data_dir, name, f'{name}_gt_clean_labels.txt')
            if os.path.exists(cleaned) and os.path.exists(seg):
                self.samples.append((cleaned, seg))

        n_train = int(len(self.samples) * 0.9)
        if split == 'train':
            self.samples = self.samples[:n_train]
        elif split == 'val':
            self.samples = self.samples[n_train:]

        self.part_to_id = part_to_id
        self.num_classes = num_classes
        if part_to_id is None:
            self._build_label_mapping(data_dir, entries, max_garments)
            self.num_classes = len(self.part_to_id)
        print(f"CleanedMeshDataset ({split}): {len(self.samples)} garments, {self.num_classes} classes")

    def _build_label_mapping(self, data_dir, entries, max_garments):
        all_parts = set()
        for name in entries[:max_garments]:
            seg = os.path.join(data_dir, name, f'{name}_gt_clean_labels.txt')
            if not os.path.exists(seg):
                continue
            with open(seg, 'r') as f:
                for line in f:
                    raw = line.strip().split(',')[0]
                    if raw:
                        name_norm = normalize_label(raw)
                        if name_norm == 'unlabeled' or name_norm == 'seam':
                            continue
                        if name_norm.startswith('stitch'):
                            all_parts.add('__stitch__')
                            continue
                        all_parts.add(name_norm)
        self.part_to_id = {part: i for i, part in enumerate(sorted(all_parts))}
        print(f"Collected {len(self.part_to_id)} semantic panel classes")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        cleaned_path, seg_path = self.samples[idx]

        mesh = trimesh.load(cleaned_path, process=False)
        verts = np.array(mesh.vertices, dtype=np.float32)
        faces = np.array(mesh.faces, dtype=np.int64)
        norms = np.array(mesh.vertex_normals, dtype=np.float32)
        N = len(verts)

        labels_np = np.full(N, -1, dtype=np.int64)
        with open(seg_path, 'r') as f:
            for i, line in enumerate(f):
                if i >= N:
                    break
                raw = line.strip().split(',')[0]
                if raw:
                    name = normalize_label(raw)
                    if name.startswith('stitch'):
                        labels_np[i] = self.part_to_id.get('__stitch__', -1)
                    else:
                        labels_np[i] = self.part_to_id.get(name, -1)

        centroid = verts.mean(axis=0)
        verts = verts - centroid
        scale = np.sqrt((verts ** 2).sum(axis=1)).max()
        verts = verts / max(scale, 1e-6)

        x = np.concatenate([verts, norms], axis=1).astype(np.float32)

        faces_t = torch.from_numpy(faces)
        edge_index = mesh_faces_to_edges(faces_t)
        edge_index_2hop = compute_2hop_edge_index(edge_index, N)

        v_t = torch.from_numpy(verts).float()
        curv = compute_curvature(v_t, faces_t)
        gauss_max = curv[:, 0].abs().quantile(0.99).clamp(min=1e-6)
        mean_max = curv[:, 1].abs().quantile(0.99).clamp(min=1e-6)
        curv_norm = torch.stack([
            (curv[:, 0] / gauss_max).clamp(-5.0, 5.0),
            (curv[:, 1] / mean_max).clamp(-5.0, 5.0),
        ], dim=-1)
        curv_np = curv_norm.numpy()
        pos_feat = np.concatenate([verts[:, 0:1], verts[:, 2:3]], axis=1).astype(np.float32)
        x = np.concatenate([x, curv_np, pos_feat], axis=1).astype(np.float32)

        return (torch.from_numpy(x), torch.from_numpy(labels_np),
                edge_index, edge_index_2hop, curv_norm)


# ====================== Training utilities ======================

def collate_seg(batch):
    """Return single garment per batch (variable size)."""
    return batch[0]


def compute_class_weights(dataset, num_panels, max_samples=200):
    """Compute inverse-frequency class weights for panel classes (no stitch)."""
    counts = np.ones(num_panels, dtype=np.float64)
    n = min(max_samples, len(dataset))
    for i in range(n):
        _, labels, _, _, _ = dataset[i]
        labs = labels.numpy()
        labs = labs[labs > 0] - 1
        for c in range(num_panels):
            counts[c] += (labs == c).sum()
    weights = 1.0 / np.sqrt(counts)
    weights = weights / weights.mean()
    weights = np.clip(weights, 0.1, 5.0)
    return torch.from_numpy(weights).float()


def dice_loss(logits, labels, num_classes, smooth=1.0, class_weights=None):
    """Per-class Dice loss — class_weights boosts small panels (cuff/collar)."""
    mask = labels >= 0
    probs = F.softmax(logits[mask], dim=-1)
    labels_one_hot = F.one_hot(labels[mask].clamp(min=0), num_classes).float()
    intersection = (probs * labels_one_hot).sum(dim=0)
    union = probs.sum(dim=0) + labels_one_hot.sum(dim=0)
    dice_per_class = (2.0 * intersection + smooth) / (union + smooth)
    loss_per_class = 1.0 - dice_per_class
    if class_weights is not None:
        loss_per_class = loss_per_class * class_weights.to(loss_per_class.device)
    return loss_per_class.mean()


def train_epoch(model, loader, opt, device, num_panels, panel_weights=None):
    """Dual-head: edge-level cut (Dice) + panel (focal + dice)."""
    model.train()
    total_cut_loss = 0.0
    total_panel_loss = 0.0
    total_cut_correct, total_cut_edges = 0, 0
    total_cut_intersection, total_cut_union = 0, 0
    total_panel_correct, total_panel_verts = 0, 0
    n = 0
    use_amp = device.type == 'cuda'
    scaler = torch.amp.GradScaler('cuda') if use_amp else None
    pbar = tqdm(loader, desc="Train")
    for x, labels, edge_index, edge_index_2hop, curv in pbar:
        x, labels = x.to(device), labels.to(device)
        edge_index = edge_index.to(device)
        edge_index_2hop = edge_index_2hop.to(device)
        curv = curv.to(device)

        opt.zero_grad()
        with torch.amp.autocast('cuda', enabled=use_amp):
            cut_logits, panel_logits = model(x, edge_index, edge_index_2hop, curv=curv)

            # --- Cut loss: edge-level Dice ---
            src, dst = edge_index[0], edge_index[1]
            edge_valid = (labels[src] >= 0) & (labels[dst] >= 0)
            edge_cut_target = (labels[src] != labels[dst]).long()
            if edge_valid.any() and edge_cut_target[edge_valid].sum() > 0:
                valid_logits = cut_logits[edge_valid]
                valid_target = edge_cut_target[edge_valid]
                probs = F.softmax(valid_logits, dim=-1)
                prob_cut = probs[:, 1]
                target_cut = valid_target.float()
                inter = (prob_cut * target_cut).sum()
                union = prob_cut.sum() + target_cut.sum()
                dsc = (2.0 * inter + 1.0) / (union + 1.0)
                cut_loss = 1.0 - dsc

                cut_pred = valid_logits.argmax(dim=-1)
                total_cut_correct += (cut_pred == valid_target).sum().item()
                total_cut_edges += edge_valid.sum().item()
                pred_cut = cut_pred == 1
                true_cut = valid_target == 1
                total_cut_intersection += (pred_cut & true_cut).sum().item()
                total_cut_union += (pred_cut | true_cut).sum().item()
            else:
                cut_loss = torch.tensor(0.0, device=device)

            # --- Panel loss: focal + dice on non-stitch vertices ---
            stitch_id = 0
            panel_mask = (labels >= 0) & (labels != stitch_id)
            if panel_mask.any():
                panel_lbl = labels[panel_mask] - 1
                ce = F.cross_entropy(panel_logits[panel_mask], panel_lbl, reduction='none')
                pt = torch.exp(-ce)
                panel_focal = (0.25 * (1 - pt) ** 2 * ce).mean()
                dice_panel = dice_loss(panel_logits[panel_mask], panel_lbl, num_panels,
                                       class_weights=panel_weights)
                panel_loss = panel_focal + dice_panel

                panel_pred = panel_logits[panel_mask].argmax(dim=-1)
                total_panel_correct += (panel_pred == panel_lbl).sum().item()
                total_panel_verts += panel_mask.sum().item()
            else:
                panel_loss = torch.tensor(0.0, device=device)

            loss = cut_loss * 3.0 + panel_loss

        if use_amp:
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        else:
            loss.backward()
            opt.step()

        n += 1
        total_cut_loss += cut_loss.item()
        total_panel_loss += panel_loss.item()
        avg_n = max(n, 1)
        cut_iou = total_cut_intersection / max(total_cut_union, 1)
        pbar.set_postfix({
            'c_loss': f'{total_cut_loss/avg_n:.3f}',
            'p_loss': f'{total_panel_loss/avg_n:.3f}',
            'c_iou': f'{cut_iou:.3f}',
            'p_acc': f'{total_panel_correct/max(total_panel_verts,1):.3f}',
        })

    avg_loss = (total_cut_loss + total_panel_loss) / max(n, 1)
    return avg_loss


@torch.no_grad()
def val_epoch(model, loader, device, stitch_id=0):
    """Validation: edge-level cut IoU + panel accuracy."""
    model.eval()
    total_cut_correct, total_cut_edges = 0, 0
    cut_intersection, cut_union = 0, 0
    total_panel_correct, total_panel_verts = 0, 0

    for x, labels, edge_index, edge_index_2hop, curv in tqdm(loader, desc="Val"):
        x, labels = x.to(device), labels.to(device)
        edge_index = edge_index.to(device)
        edge_index_2hop = edge_index_2hop.to(device)
        curv = curv.to(device)
        cut_logits, panel_logits = model(x, edge_index, edge_index_2hop, curv=curv)

        src, dst = edge_index[0], edge_index[1]
        edge_valid = (labels[src] >= 0) & (labels[dst] >= 0)
        if edge_valid.any():
            edge_cut_target = (labels[src] != labels[dst]).long()
            cut_pred = cut_logits[edge_valid].argmax(dim=-1)
            total_cut_correct += (cut_pred == edge_cut_target).sum().item()
            total_cut_edges += edge_valid.sum().item()

            pred_cut = cut_pred == 1
            true_cut = edge_cut_target == 1
            cut_intersection += (pred_cut & true_cut).sum().item()
            cut_union += (pred_cut | true_cut).sum().item()

        panel_mask = (labels >= 0) & (labels != stitch_id)
        if panel_mask.any():
            panel_pred = panel_logits[panel_mask].argmax(dim=-1)
            panel_lbl = labels[panel_mask] - 1
            total_panel_correct += (panel_pred == panel_lbl).sum().item()
            total_panel_verts += panel_mask.sum().item()

    cut_acc = total_cut_correct / max(total_cut_edges, 1)
    cut_iou = cut_intersection / max(cut_union, 1)
    panel_acc = total_panel_correct / max(total_panel_verts, 1)

    return {'cut_acc': cut_acc, 'cut_iou': cut_iou, 'panel_acc': panel_acc}


# ====================== Main ======================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_root', default='/home/ddd/zkl/GarmentCodeData/GarmentCodeData_v2')
    parser.add_argument('--max_garments', type=int, default=5000)
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--save_dir', default='./models')
    parser.add_argument('--save_every', type=int, default=10)
    parser.add_argument('--resume', default=None)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()

    os.makedirs(args.save_dir, exist_ok=True)
    device = torch.device(args.device)

    start_epoch = 0; best_acc = 0.0
    part_to_id = None; num_classes = None
    if args.resume:
        ckpt = torch.load(args.resume, map_location='cpu')
        part_to_id = ckpt.get('part_to_id', None)
        num_classes = ckpt.get('num_classes', None)
        if part_to_id is None or num_classes is None:
            raise RuntimeError("Checkpoint missing part_to_id/num_classes")
        start_epoch = ckpt.get('epoch', 0)
        best_acc = ckpt.get('val_score', ckpt.get('val_acc', 0.0))
        print(f"Resumed (epoch {start_epoch}, {num_classes} classes, best={best_acc:.4f})")

    full_ds = CleanedMeshDataset(args.data_root, max_garments=args.max_garments, split='all')
    if part_to_id is not None:
        full_ds.part_to_id = part_to_id
        full_ds.num_classes = num_classes
    part_to_id = full_ds.part_to_id
    num_classes = full_ds.num_classes

    num_panels = num_classes - 1
    stitch_id = part_to_id.get('__stitch__', 0)
    print(f"num_classes={num_classes}, num_panels={num_panels}, stitch_id={stitch_id}")

    train_ds = CleanedMeshDataset(args.data_root, max_garments=args.max_garments, split='train',
                                   part_to_id=part_to_id, num_classes=num_classes)
    val_ds = CleanedMeshDataset(args.data_root, max_garments=args.max_garments, split='val',
                                 part_to_id=part_to_id, num_classes=num_classes)

    train_loader = DataLoader(train_ds, batch_size=1, shuffle=True, collate_fn=collate_seg)
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, collate_fn=collate_seg)

    model = SeamNet(in_dim=10, num_panels=num_panels).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs)

    if args.resume:
        model.load_state_dict(ckpt['model_state'])
        if 'optimizer_state' in ckpt:
            opt.load_state_dict(ckpt['optimizer_state'])
        if 'scheduler_state' in ckpt:
            sched.load_state_dict(ckpt['scheduler_state'])

    panel_weights = compute_class_weights(train_ds, num_panels)
    print(f'Panel weights range: [{panel_weights.min():.2f}, {panel_weights.max():.2f}]')
    id_to_part = {v: k for k, v in part_to_id.items()}
    heavy = [(id_to_part.get(i+1, '?'), f'{panel_weights[i]:.2f}')
             for i in range(num_panels) if panel_weights[i] > 2.0]
    if heavy:
        print(f'Heavy-weighted panels: {heavy}')

    for epoch in range(start_epoch, args.epochs):
        train_loss = train_epoch(model, train_loader, opt, device, num_panels,
                                 panel_weights=panel_weights)
        metrics = val_epoch(model, val_loader, device, stitch_id)
        sched.step()
        print(f"Epoch {epoch+1:3d}/{args.epochs}: train_loss={train_loss:.4f} "
              f"c_iou={metrics['cut_iou']:.4f} p_acc={metrics['panel_acc']:.4f}")

        score = metrics['cut_iou'] * 0.6 + metrics['panel_acc'] * 0.4
        if score > best_acc:
            best_acc = score
            torch.save({
                'model_state': model.state_dict(),
                'optimizer_state': opt.state_dict(),
                'scheduler_state': sched.state_dict(),
                'part_to_id': part_to_id,
                'num_classes': num_classes,
                'val_score': score,
                'val_cut_iou': metrics['cut_iou'],
                'val_panel_acc': metrics['panel_acc'],
                'epoch': epoch + 1,
            }, os.path.join(args.save_dir, 'seg_net.pth'))
            print(f"  Checkpoint saved (best, c_iou={metrics['cut_iou']:.4f}, p_acc={metrics['panel_acc']:.4f})")

        if (epoch + 1) % args.save_every == 0:
            torch.save({
                'model_state': model.state_dict(),
                'optimizer_state': opt.state_dict(),
                'scheduler_state': sched.state_dict(),
                'part_to_id': part_to_id,
                'num_classes': num_classes,
                'val_score': score,
                'val_cut_iou': metrics['cut_iou'],
                'val_panel_acc': metrics['panel_acc'],
                'epoch': epoch + 1,
            }, os.path.join(args.save_dir, f'seg_net_epoch_{epoch+1}.pth'))
            print(f"  Checkpoint saved (periodic, epoch={epoch+1})")

    print(f"\nDone! Best score={best_acc:.4f}")


if __name__ == '__main__':
    main()
