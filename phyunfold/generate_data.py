"""
Extract training data from cleaned GarmentCodeData meshes.

For each garment panel, saves:
  - vertices_3d:  (N, 3)  mesh vertex positions
  - faces:         (F, 3)  triangle faces (local indices)
  - edge_index:    (2, E)  undirected edges (precomputed)
  - curvature:     (N, 2)  gaussian + mean curvature (precomputed)
  - spec_boundary: (M, 2)  designer specification boundary (soft constraint)
  - material_type: int      material category (0=cotton default)

NO 2D GT is generated — PhysUnfolder trains with physics energy losses only.

Usage:
  python generate_data.py --data_root /path/to/GarmentCodeData_v2
  python generate_data.py --max_garments 100 --out_dir ./training_data
"""

import os, sys, json, argparse, time
import numpy as np
import torch
import trimesh

from curvature_utils import compute_curvature, mesh_faces_to_edges


# ====================== Spec boundary rendering ======================

def render_curved_boundary(panel_spec):
    """Render spec panel boundary to dense 2D points, handling curved edges."""
    verts = np.array(panel_spec['vertices'])[:, :2]
    edges = panel_spec.get('edges', [])
    n_v = len(verts)
    if n_v < 3:
        return None

    n_pts = max(300, n_v * 30)
    pts_per_edge = max(15, n_pts // n_v)
    samples = []
    for i in range(n_v):
        v1, v2 = verts[i], verts[(i + 1) % n_v]
        curv = edges[i].get('curvature', None) if i < len(edges) else None
        if curv and isinstance(curv, dict):
            ctype, params = curv.get('type'), curv.get('params', [])
            if ctype == 'circle' and len(params) >= 3:
                R, direction = params[0], params[2]
                chord = v2 - v1; L = np.linalg.norm(chord)
                if L < 1e-8 or L >= 2 * abs(R):
                    t = np.linspace(v1, v2, pts_per_edge)
                else:
                    mid = (v1 + v2) / 2
                    perp = np.array([-chord[1], chord[0]]) / max(L, 1e-8)
                    d = np.sqrt(max(R * R - (L / 2) ** 2, 0))
                    sign = 1 if direction == 1 else -1
                    center = mid + perp * sign * d
                    ang1 = np.arctan2(v1[1] - center[1], v1[0] - center[0])
                    ang2 = np.arctan2(v2[1] - center[1], v2[0] - center[0])
                    diff = ang2 - ang1
                    while diff > np.pi: diff -= 2 * np.pi
                    while diff < -np.pi: diff += 2 * np.pi
                    theta = np.linspace(ang1, ang1 + diff, pts_per_edge)
                    t = np.column_stack([center[0] + R * np.cos(theta),
                                         center[1] + R * np.sin(theta)])
            elif ctype == 'cubic' and len(params) >= 2:
                chord = v2 - v1; perp = np.array([-chord[1], chord[0]])
                cp1 = v1 + params[0][0] * chord + params[0][1] * perp
                cp2 = v1 + params[1][0] * chord + params[1][1] * perp
                t_vals = np.linspace(0, 1, pts_per_edge)[:, None]
                t = (1 - t_vals) ** 3 * v1 + 3 * (1 - t_vals) ** 2 * t_vals * cp1 + \
                    3 * (1 - t_vals) * t_vals ** 2 * cp2 + t_vals ** 3 * v2
            elif ctype == 'quadratic' and len(params) >= 1:
                chord = v2 - v1; perp = np.array([-chord[1], chord[0]])
                cp = v1 + params[0][0] * chord + params[0][1] * perp
                t_vals = np.linspace(0, 1, pts_per_edge)[:, None]
                t = (1 - t_vals) ** 2 * v1 + 2 * (1 - t_vals) * t_vals * cp + t_vals ** 2 * v2
            else:
                t = np.linspace(v1, v2, pts_per_edge)
        else:
            t = np.linspace(v1, v2, pts_per_edge)
        samples.append(t[:-1] if i < n_v - 1 else t)
    return np.vstack(samples)


# ====================== Panel extraction ======================

def extract_pure_panel(vertices, faces, labels, target_label, min_vertices=30):
    """Extract panel from cleaned mesh: faces where ALL 3 vertices have target_label.

    Returns (panel_verts, panel_faces) or None.
    """
    labels_arr = np.asarray(labels)
    face_mask = np.array([
        labels_arr[int(f[0])] == target_label and
        labels_arr[int(f[1])] == target_label and
        labels_arr[int(f[2])] == target_label
        for f in faces
    ])
    if face_mask.sum() < 1:
        return None

    panel_faces_idx = faces[face_mask]
    panel_vidx = np.unique(panel_faces_idx.ravel())
    if len(panel_vidx) < min_vertices:
        return None

    idx_sorted = np.sort(panel_vidx)
    old2new = {int(old): new for new, old in enumerate(idx_sorted)}
    remapped_faces = np.array([
        [old2new[int(fa)], old2new[int(fb)], old2new[int(fc)]]
        for fa, fb, fc in panel_faces_idx
    ], dtype=np.int64)

    panel_verts = vertices[idx_sorted]
    return panel_verts, remapped_faces


# ====================== Material inference ======================

def infer_material_type(garment_name, spec):
    """Infer material type from garment metadata. Default: 0 (cotton)."""
    return 0


# ====================== Main generation ======================

def generate(data_root, garment_folder, body_type, max_garments, out_dir, start_idx=0):
    os.makedirs(out_dir, exist_ok=True)
    data_dir = os.path.join(data_root, garment_folder, body_type)
    entries = sorted([d for d in os.listdir(data_dir)
                      if d.startswith('rand_') and os.path.isdir(os.path.join(data_dir, d))])
    entries = entries[:max_garments]

    panel_idx = start_idx
    n_generated, n_skipped = 0, 0

    for gi, name in enumerate(entries):
        clean_ply = os.path.join(data_dir, name, f'{name}_gt_clean.ply')
        clean_label = os.path.join(data_dir, name, f'{name}_gt_clean_labels.txt')
        spec_path = os.path.join(data_dir, name, f'{name}_specification.json')

        if not os.path.exists(clean_ply) or not os.path.exists(clean_label):
            continue
        if not os.path.exists(spec_path):
            continue

        try:
            t0 = time.time()

            mesh = trimesh.load(clean_ply, process=False)
            vertices = np.array(mesh.vertices, dtype=np.float32)
            faces = np.array(mesh.faces, dtype=np.int64)

            with open(clean_label, 'r') as f:
                labels = [l.strip() for l in f.readlines()]

            with open(spec_path, 'r') as f:
                spec = json.load(f)

            mat_type = infer_material_type(name, spec)

            spec_boundaries = {}
            for pname, pdata in spec['pattern']['panels'].items():
                bdry = render_curved_boundary(pdata)
                if bdry is not None:
                    spec_boundaries[pname] = bdry

            garment_panels = 0
            for pname in spec_boundaries:
                if pname not in labels:
                    continue

                extracted = extract_pure_panel(vertices, faces, labels, pname, min_vertices=30)
                if extracted is None:
                    continue

                v_panel, f_panel = extracted
                spec_bdry = spec_boundaries[pname]

                max_v = 3000
                v_out, f_out = v_panel, f_panel
                if len(v_out) > max_v:
                    idx_r = np.random.choice(len(v_out), max_v, replace=False)
                    idx_r = sorted(idx_r)
                    old2new = {o: n for n, o in enumerate(idx_r)}
                    sub_f = [[old2new[fa], old2new[fb], old2new[fc]]
                             for fa, fb, fc in f_out
                             if fa in old2new and fb in old2new and fc in old2new]
                    v_out = v_out[idx_r]
                    f_out = np.array(sub_f, dtype=np.int64) if sub_f else np.zeros((0, 3), dtype=np.int64)

                v_t = torch.from_numpy(v_out).float()
                f_t = torch.from_numpy(f_out).long()
                if torch.cuda.is_available():
                    v_t, f_t = v_t.cuda(), f_t.cuda()

                edge_index = mesh_faces_to_edges(f_t) if f_t.shape[0] > 0 else torch.zeros(2, 0, dtype=torch.long)
                curv = compute_curvature(v_t, f_t) if f_t.shape[0] > 0 else torch.zeros(len(v_out), 2)

                torch.save({
                    'vertices_3d': v_t.cpu().float(),
                    'faces': f_t.cpu().long(),
                    'edge_index': edge_index.cpu().long(),
                    'curvature': curv.cpu().float(),
                    'spec_boundary': torch.from_numpy(spec_bdry.astype(np.float32)).float(),
                    'material_type': mat_type,
                }, os.path.join(out_dir, f'panel_data_{panel_idx:06d}.pt'))
                panel_idx += 1
                garment_panels += 1
                n_generated += 1

            if gi % 50 == 0:
                elapsed = time.time() - t0
                print(f"  [{gi}/{len(entries)}] {name}: {garment_panels} panels, {elapsed:.1f}s")

        except Exception as e:
            import traceback
            print(f"  Error on {name}: {e}")
            traceback.print_exc()
            continue

    print(f"\nDone! {panel_idx} panels saved, {n_generated} generated, {n_skipped} skipped")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_root', default='/home/ddd/zkl/GarmentCodeData/GarmentCodeData_v2')
    parser.add_argument('--garment_folder', default='garments_5000_0')
    parser.add_argument('--body_type', default='default_body')
    parser.add_argument('--max_garments', type=int, default=5000)
    parser.add_argument('--out_dir', default='./training_data')
    parser.add_argument('--start_idx', type=int, default=0)
    args = parser.parse_args()

    print(f"Extracting training data from cleaned meshes + spec boundaries")
    print(f"Source: {args.data_root}/{args.garment_folder}/{args.body_type}")
    print(f"Output: {args.out_dir}")
    print(f"Max garments: {args.max_garments}")
    print(f"Note: NO 2D GT is generated — training uses physics energy losses only")

    generate(args.data_root, args.garment_folder, args.body_type,
             args.max_garments, args.out_dir, args.start_idx)


if __name__ == '__main__':
    main()
