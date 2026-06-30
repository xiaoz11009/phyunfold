"""
Train PhysUnfolder with physics-guided unsupervised losses.

NO 2D GT required. The model learns to unfold by minimizing:
  - L_mem:      membrane energy (edge-length preservation)
  - L_bound:    boundary Chamfer to designer spec (shape guidance)
  - L_smooth:   Laplacian surface smoothness
  - L_bdry_smooth: boundary chain anti-jagged
  - L_area:     triangle flip penalty

Usage:
  python train_unfold.py --data_dir ./training_data --epochs 100
  python train_unfold.py --epochs 150 --resume ./models/unfold_checkpoint.pth
"""

import os, argparse, glob
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

from unfold_net import PhysUnfolder
from curvature_utils import mesh_faces_to_edges


# ====================== Dataset ======================

class PanelDataset(Dataset):
    """Loads pre-extracted panel data. No 2D GT — unsupervised training."""

    def __init__(self, data_dir, max_vertices=3000):
        self.files = sorted(glob.glob(os.path.join(data_dir, 'panel_data_*.pt')))
        self.max_v = max_vertices
        print(f"PanelDataset: {len(self.files)} panels")

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        d = torch.load(self.files[idx], map_location='cpu')
        v = d['vertices_3d'].float()
        f = d['faces'].long()
        ei = d.get('edge_index', torch.zeros(2, 0, dtype=torch.long))
        curv = d.get('curvature', torch.zeros(v.shape[0], 2))
        spec = d.get('spec_boundary', torch.zeros(0, 2))
        mat = d.get('material_type', 0)

        # Horizontal flip augmentation (50%)
        if torch.rand(1).item() < 0.5:
            v = v.clone()
            v[:, 0] = -v[:, 0]
            curv = curv.clone()
            curv[:, 1] = -curv[:, 1]
            if spec.numel() >= 6:
                spec = spec.clone()
                spec[:, 0] = -spec[:, 0]

        # Downsample large panels
        if v.shape[0] > self.max_v:
            idx_r = torch.randperm(v.shape[0])[:self.max_v]
            idx_r = idx_r.sort().values
            v = v[idx_r]
            curv = curv[idx_r]
            old_set = set(idx_r.tolist())
            old2new = {o: n for n, o in enumerate(idx_r.tolist())}
            f_new = []
            for fi in range(f.shape[0]):
                a, b, c = int(f[fi, 0]), int(f[fi, 1]), int(f[fi, 2])
                if a in old_set and b in old_set and c in old_set:
                    f_new.append([old2new[a], old2new[b], old2new[c]])
            f = torch.tensor(f_new, dtype=torch.long) if f_new else torch.zeros(1, 3, dtype=torch.long)
            ei = mesh_faces_to_edges(f) if f.shape[0] > 0 else torch.zeros(2, 0, dtype=torch.long)

        if spec.numel() < 6:
            spec = torch.zeros(0, 2)
        mat_t = torch.tensor(int(mat) if not isinstance(mat, torch.Tensor) else mat.item(), dtype=torch.long)

        return v, f, ei, curv, spec, mat_t


def collate_panels(batch):
    verts = [b[0] for b in batch]
    faces = [b[1] for b in batch]
    eis = [b[2] for b in batch]
    curvs = [b[3] for b in batch]
    specs = [b[4] for b in batch]
    mats = [b[5] for b in batch]
    return verts, faces, eis, curvs, specs, mats


# ====================== Loss helpers ======================

def find_boundary_vertices(f, device):
    """Return indices of boundary vertices from faces."""
    f_arr = f.cpu().numpy() if f.is_cuda else f.numpy()
    edge_counts = {}
    for i in range(f_arr.shape[0]):
        a, b, c = int(f_arr[i, 0]), int(f_arr[i, 1]), int(f_arr[i, 2])
        for p, q in [(a, b), (b, c), (c, a)]:
            key = (min(p, q), max(p, q))
            edge_counts[key] = edge_counts.get(key, 0) + 1
    bdry_verts = set()
    for (a, b), cnt in edge_counts.items():
        if cnt == 1:
            bdry_verts.add(a); bdry_verts.add(b)
    if len(bdry_verts) < 4:
        return None
    return torch.tensor(sorted(bdry_verts), dtype=torch.long, device=device)


def compute_panel_loss(v, f, edge_index, curv, spec, mat, model, device):
    """Compute physics-guided loss for one panel.

    Returns (loss, strain, chamfer).

    L_mem:      edge-length preservation (membrane energy)
    L_spec:     boundary Chamfer to designer spec (shape guidance only)
    L_smooth:   Laplacian surface smoothness
    L_bdry:     boundary-chain midpoint constraint
    L_area:     triangle flip penalty
    L_gate:     curvature-gate alignment (gate must follow K_norm)
    """
    if v.shape[0] < 3 or edge_index.shape[1] < 3:
        return torch.tensor(0.0, device=device), 0.0, 0.0

    v, curv, mat = (x.to(device) if isinstance(x, torch.Tensor) else x
                     for x in [v, curv, mat])
    if isinstance(spec, torch.Tensor):
        spec = spec.to(device)

    # Normalize input
    v_center = v.mean(dim=0, keepdim=True)
    v_norm = v - v_center
    scale = v_norm.norm(dim=-1).max().clamp(min=1e-6)
    v_input = v_norm / (scale + 1e-8)

    # Forward pass
    pred, delta, gate = model(v_input, edge_index.to(device), curv, material_type=mat)

    src, tgt = edge_index[0].to(device), edge_index[1].to(device)

    # ---- L_mem: curvature-gated membrane energy ----
    L_pred = (pred[src] - pred[tgt]).norm(dim=-1)
    L_3d = (v_norm[src] - v_norm[tgt]).norm(dim=-1) / (scale + 1e-8)
    strain = (L_pred - L_3d) / L_3d.clamp(min=1e-6)
    strain = strain.clamp(-5.0, 5.0)

    gate_per_v = gate.squeeze(-1)
    gate_edge = (gate_per_v[src] + gate_per_v[tgt]) / 2
    edge_weight = 1.0 - 0.9 * gate_edge
    L_mem = (edge_weight * strain ** 2).mean()

    # ---- L_spec: boundary Chamfer to designer spec ----
    L_spec = torch.tensor(0.0, device=device)
    chamfer_val = 0.0
    bdry_idx = find_boundary_vertices(f, device)
    if bdry_idx is not None and len(bdry_idx) >= 4 and spec.numel() >= 6:
        MAX_BDRY = 200
        if len(bdry_idx) > MAX_BDRY:
            idx_sample = torch.randperm(len(bdry_idx), device=device)[:MAX_BDRY]
            bdry_sample = bdry_idx[idx_sample]
        else:
            bdry_sample = bdry_idx
        pred_b = pred[bdry_sample]

        pred_span = pred_b.norm(dim=-1).max().clamp(min=1e-4)
        spec_span = spec.norm(dim=-1).max().clamp(min=1e-4)
        spec_scaled = spec * (pred_span / spec_span)

        pred_b_c = pred_b - pred_b.mean(dim=0, keepdim=True)
        spec_c = spec_scaled - spec_scaled.mean(dim=0, keepdim=True)

        d_p2s = torch.cdist(pred_b_c, spec_c).min(dim=1)[0]
        d_s2p = torch.cdist(spec_c, pred_b_c).min(dim=1)[0]
        L_spec = (d_p2s.mean() + d_s2p.mean()) / 2
        chamfer_val = L_spec.item()
        if torch.isnan(L_spec) or torch.isinf(L_spec):
            L_spec = torch.tensor(0.0, device=device)
            chamfer_val = 0.0

    # ---- L_smooth: Laplacian surface smoothness ----
    N_v = pred.shape[0]
    neighbor_sum = torch.zeros(N_v, 2, device=device)
    neighbor_cnt = torch.zeros(N_v, device=device)
    neighbor_sum.index_add_(0, src, pred[tgt])
    neighbor_cnt.index_add_(0, src, torch.ones(len(src), device=device))
    neighbor_sum.index_add_(0, tgt, pred[src])
    neighbor_cnt.index_add_(0, tgt, torch.ones(len(tgt), device=device))
    neighbor_mean = neighbor_sum / neighbor_cnt.clamp(min=1).unsqueeze(1)
    L_smooth = ((pred - neighbor_mean) ** 2).mean()

    # ---- L_bdry: boundary-chain smoothness (anti-jagged) ----
    L_bdry = torch.tensor(0.0, device=device)
    if bdry_idx is not None and len(bdry_idx) >= 8:
        bdry_set = set(bdry_idx.tolist())
        bdry_adj = {int(v): [] for v in bdry_idx}
        src_list, tgt_list = edge_index[0].tolist(), edge_index[1].tolist()
        for s, t in zip(src_list, tgt_list):
            if s in bdry_set and t in bdry_set:
                bdry_adj[s].append(t)
                bdry_adj[t].append(s)
        bdry_with_2 = [(v, nbs[0], nbs[1]) for v, nbs in bdry_adj.items() if len(nbs) == 2]
        if len(bdry_with_2) >= 4:
            v_idx = torch.tensor([v for v, _, _ in bdry_with_2], device=device)
            nb1 = torch.tensor([a for _, a, _ in bdry_with_2], device=device)
            nb2 = torch.tensor([b for _, _, b in bdry_with_2], device=device)
            midpoint = (pred[nb1] + pred[nb2]) / 2
            L_bdry = ((pred[v_idx] - midpoint) ** 2).mean()

    # ---- L_area: triangle flip penalty ----
    L_area = torch.tensor(0.0, device=device)
    if f.shape[0] > 0:
        v0 = pred[f[:, 0].long()]; v1 = pred[f[:, 1].long()]; v2 = pred[f[:, 2].long()]
        e01 = v1 - v0; e02 = v2 - v0
        signed_area = 0.5 * (e01[:, 0] * e02[:, 1] - e01[:, 1] * e02[:, 0])
        L_area = F.relu(-signed_area + 1e-6).mean()

    # ---- L_gate: curvature-gate alignment ----
    K_abs = curv[:, 0:1].abs()
    K_min, K_max = K_abs.min(), K_abs.max()
    K_norm = (K_abs - K_min) / (K_max - K_min).clamp(min=1e-6)
    gate_target = K_norm.squeeze(-1)
    L_gate = ((gate.squeeze(-1) - gate_target.detach()) ** 2).mean()

    # ---- L_param: gate parameter regularization ----
    L_param = 1e-4 * (model.curv_gamma ** 2 + model.curv_beta ** 2)

    # Total physics loss
    loss = 1.0 * L_mem + 0.8 * L_spec + 0.3 * L_smooth + 0.15 * L_bdry + 1.0 * L_area + 0.5 * L_gate + L_param
    if torch.isnan(loss) or torch.isinf(loss):
        loss = L_mem + L_smooth

    return loss, strain.abs().mean().item(), chamfer_val


# ====================== Validation ======================

@torch.no_grad()
def validate(model, loader, device):
    model.eval()
    total_loss, total_strain, total_chamfer, n = 0.0, 0.0, 0.0, 0
    for verts_list, faces_list, eis_list, curvs_list, specs_list, mats_list in loader:
        for v, f, ei, curv, spec, mat in zip(verts_list, faces_list, eis_list, curvs_list, specs_list, mats_list):
            loss, strain, chamfer = compute_panel_loss(v, f, ei, curv, spec, mat, model, device)
            total_loss += loss.item()
            total_strain += strain
            total_chamfer += chamfer
            n += 1
    model.train()
    return total_loss / max(n, 1), total_strain / max(n, 1), total_chamfer / max(n, 1)


# ====================== Training loop ======================

def train_phys_unfolder(model, train_loader, val_loader, device, epochs=50, lr=1e-3,
                        epoch_offset=0, save_dir=None, opt_state=None, sched_state=None,
                        patience=20):
    model = model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)

    if opt_state is not None:
        opt.load_state_dict(opt_state)
    if sched_state is not None:
        sched.load_state_dict(sched_state)

    best_val_chamfer = float('inf')
    best_epoch = 0
    no_improve = 0
    ckpt_path = os.path.join(save_dir, 'unfold_checkpoint.pth') if save_dir else None

    for epoch in range(epochs):
        model.train()
        total_loss, total_strain, n_panels = 0.0, 0.0, 0
        real_epoch = epoch + 1 + epoch_offset
        total_epochs = epochs + epoch_offset
        pbar = tqdm(train_loader, desc=f"PhysUnfold {real_epoch:3d}/{total_epochs}")

        for verts_list, faces_list, eis_list, curvs_list, specs_list, mats_list in pbar:
            opt.zero_grad()
            batch_loss = torch.tensor(0.0, device=device)
            batch_strain, n_valid = 0.0, 0

            for v, f, ei, curv, spec, mat in zip(verts_list, faces_list, eis_list, curvs_list, specs_list, mats_list):
                loss, strain, _chamfer = compute_panel_loss(v, f, ei, curv, spec, mat, model, device)
                if loss.item() == 0:
                    continue
                batch_loss = batch_loss + loss
                batch_strain += strain
                n_valid += 1

            if n_valid > 0:
                (batch_loss / n_valid).backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                total_loss += batch_loss.item()
                total_strain += batch_strain
                n_panels += n_valid

            avg_n = max(n_panels, 1)
            pbar.set_postfix({'loss': f'{total_loss/avg_n:.4f}',
                             'strain': f'{100*total_strain/avg_n:.1f}%'})

        sched.step()

        val_loss, val_strain, val_chamfer = validate(model, val_loader, device)
        is_best = val_chamfer < best_val_chamfer
        if is_best:
            best_val_chamfer = val_chamfer
            best_epoch = real_epoch
            no_improve = 0
            if ckpt_path:
                torch.save({
                    'model_state': model.state_dict(),
                    'optimizer_state': opt.state_dict(),
                    'scheduler_state': sched.state_dict(),
                    'epoch': real_epoch,
                    'val_chamfer': val_chamfer,
                    'val_loss': val_loss,
                    'val_strain': val_strain,
                }, ckpt_path)
        else:
            no_improve += 1

        pbar.write(f"  Val loss={val_loss:.4f} strain={100*val_strain:.1f}% "
                   f"chamfer={val_chamfer:.5f}"
                   f" {'[BEST]' if is_best else ''}"
                   f"  (no_improve={no_improve}/{patience})")

        if no_improve >= patience:
            pbar.write(f"\n  Early stopping at epoch {real_epoch} (best epoch={best_epoch}, "
                       f"best chamfer={best_val_chamfer:.5f})")
            break

    return model


# ====================== Main ======================

def main():
    parser = argparse.ArgumentParser(description='PhysUnfolder: Physics-guided unsupervised training')
    parser.add_argument('--data_dir', default='./training_data')
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--save_dir', default='./models')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--resume', default=None)
    parser.add_argument('--patience', type=int, default=20)
    parser.add_argument('--val_split', type=float, default=0.1)
    args = parser.parse_args()

    os.makedirs(args.save_dir, exist_ok=True)
    device = torch.device(args.device)

    print("\n" + "=" * 55)
    print("PhysUnfolder — Physics-Guided Unsupervised Training")
    print("  GCN + FiLM + Curvature-Gated Relaxation")
    print("  NO 2D GT required")
    print("=" * 55)

    ds = PanelDataset(args.data_dir)
    n_val = max(8, int(len(ds) * args.val_split))
    n_train = len(ds) - n_val
    train_ds, val_ds = torch.utils.data.random_split(ds, [n_train, n_val])
    train_loader = DataLoader(train_ds, batch_size=8, shuffle=True, collate_fn=collate_panels)
    val_loader = DataLoader(val_ds, batch_size=8, shuffle=False, collate_fn=collate_panels)
    print(f"Train: {n_train} panels, Val: {n_val} panels")

    start_epoch = 0
    opt_state, sched_state = None, None

    if args.resume:
        model_u = PhysUnfolder()
        ckpt = torch.load(args.resume, map_location='cpu')
        if isinstance(ckpt, dict) and 'model_state' in ckpt:
            model_u.load_state_dict(ckpt['model_state'])
            start_epoch = ckpt.get('epoch', 0)
            opt_state = ckpt.get('optimizer_state', None)
            sched_state = ckpt.get('scheduler_state', None)
            print(f"Resumed from epoch {start_epoch} (chamfer={ckpt.get('val_chamfer', '?'):.5f})")
        else:
            model_u.load_state_dict(ckpt)
            print("Resumed from legacy checkpoint")
    else:
        model_u = PhysUnfolder()

    remaining = args.epochs - start_epoch
    model_u = train_phys_unfolder(model_u, train_loader, val_loader, device,
                                  epochs=remaining, lr=args.lr,
                                  epoch_offset=start_epoch, save_dir=args.save_dir,
                                  opt_state=opt_state, sched_state=sched_state,
                                  patience=args.patience)
    print("\nTraining complete! Best model saved to models/unfold_checkpoint.pth")


if __name__ == '__main__':
    main()
