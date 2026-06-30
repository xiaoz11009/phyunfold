"""
GarmentCodeData 数据清洗

从 sim.ply + sim_segmentation.txt 生成清洗后的网格和标签文件。

流程:
  1. 读取 sim.ply → 顶点 + 面 (含UV)
  2. 读取 sim_segmentation.txt → 顶点标签
  3. 处理身体顶点 (sim.ply可能包含无标签的身体顶点，标记为 __body__)
  4. 顶点标签 → majority vote → 面标签 (忽略 stitch_ 和 __body__)
  5. 生成 gt.ply (合并同位置顶点后导出)
  6. 邻域投票填充 stitch 区域的未分配面
  7. 连通分量过滤散点噪声
  8. 输出: _gt_clean.ply + _gt_clean_labels.txt + _gt_clean_label_viz.ply

用法:
  python data_clean.py                          # 批量处理全部服装
  python data_clean.py --max 10                 # 只处理前10件
  python data_clean.py --samples rand_00YONAPXZE rand_023FMIGQK0  # 指定样本
"""

import os, re, sys, json, argparse, time
import numpy as np
from collections import Counter, defaultdict
from scipy.spatial import cKDTree

# ===================== 配置 =====================
DATA_ROOT = "/home/ddd/zkl/GarmentCodeData/GarmentCodeData_v2/garments_5000_0/default_body"

_BASE_COLORS = [
    (255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0),
    (255, 0, 255), (0, 255, 255), (128, 0, 0), (0, 128, 0),
    (0, 0, 128), (128, 128, 0), (128, 0, 128), (0, 128, 128),
    (255, 128, 0), (128, 255, 0), (0, 255, 128), (255, 0, 128),
    (128, 0, 255), (64, 64, 255), (255, 192, 0), (192, 0, 255),
]


# ===================== 工具函数 =====================

def generate_distinct_colors(n):
    if n <= len(_BASE_COLORS):
        return _BASE_COLORS[:n]
    import colorsys
    colors = list(_BASE_COLORS)
    for i in range(len(_BASE_COLORS), n):
        r, g, b = colorsys.hsv_to_rgb(i / n, 0.8, 1.0)
        colors.append((int(r * 255), int(g * 255), int(b * 255)))
    return colors


def normalize_label(raw):
    """标准化面板名称: 合并实例变体 → 语义类"""
    raw = raw.strip()
    if raw.startswith('ins_'):
        raw = raw[4:]
    raw = re.sub(r'_\d+$', '', raw)
    mapping = {
        'right sleeve': 'right_sleeve_f',
        'left sleeve': 'left_sleeve_f',
        'pant left': 'pant_f_l',
        'pant right': 'pant_f_r',
    }
    return mapping.get(raw, raw)


def is_panel_label(lbl):
    return lbl != 'unlabeled' and not lbl.startswith('stitch')


def build_face_adjacency(fm):
    """从面矩阵构建面邻接表"""
    nf = fm.shape[0]
    ef = defaultdict(list)
    for fi, (v0, v1, v2) in enumerate(fm):
        for a, b in [(v0, v1), (v1, v2), (v2, v0)]:
            ef[(min(a, b), max(a, b))].append(fi)
    adj = [[] for _ in range(nf)]
    for fl in ef.values():
        for i in range(len(fl)):
            for j in range(i + 1, len(fl)):
                adj[fl[i]].append(fl[j])
                adj[fl[j]].append(fl[i])
    return adj


def find_connected_components(face_mask, adj):
    """在 face_mask 为 True 的面中找连通分量"""
    nf = len(face_mask)
    visited = np.zeros(nf, dtype=bool)
    comps = []
    for fi in range(nf):
        if face_mask[fi] and not visited[fi]:
            stack = [fi]; visited[fi] = True
            comp = []
            while stack:
                v = stack.pop(); comp.append(v)
                for nb in adj[v]:
                    if face_mask[nb] and not visited[nb]:
                        visited[nb] = True; stack.append(nb)
            comps.append(np.array(comp, dtype=int))
    return comps


# ===================== PLY 读取 =====================

def read_sim_ply(ply_path):
    """读取 sim.ply → vertices(N,3), faces(N,3), nv, nf"""
    with open(ply_path, 'rb') as f:
        raw = f.read()
    hdr_end = raw.index(b'end_header\n') + len(b'end_header\n')
    hdr = raw[:hdr_end].decode()
    body = raw[hdr_end:]
    nv = int(re.search(r'element vertex (\d+)', hdr).group(1))
    nf = int(re.search(r'element face (\d+)', hdr).group(1))
    vert_dt = np.dtype([('x', '<f4'), ('y', '<f4'), ('z', '<f4'),
                         ('s', '<f8'), ('t', '<f8')])
    verts = np.frombuffer(body[:nv * 28], dtype=vert_dt)
    vm = np.column_stack([verts['x'], verts['y'], verts['z']])
    face_start = nv * 28
    face_body = body[face_start:]
    faces = np.zeros((nf, 3), dtype=np.int32)
    off = 0
    for i in range(nf):
        cnt = face_body[off]; off += 1
        faces[i] = np.frombuffer(face_body[off:off + cnt * 4], dtype='<i4', count=3)
        off += cnt * 4
    return vm, faces, nv, nf


def read_segmentation_labels(seg_path):
    """读取 sim_segmentation.txt → List[str]"""
    labels = []
    with open(seg_path, 'r') as f:
        for line in f:
            labels.append(line.strip())
    return labels


# ===================== 核心清洗逻辑 =====================

def generate_gt_ply(sim_vm, sim_fm, sim_nv, sim_nf, seg_labels, out_path):
    """生成 gt.ply: 合并同位置顶点 + 按标签配色"""
    # 合并同位置顶点
    tree = cKDTree(sim_vm)
    pairs = tree.query_pairs(r=1e-4)
    parent = list(range(sim_nv))
    for a, b in pairs:
        while parent[a] != a: a = parent[a]
        while parent[b] != b: b = parent[b]
        if a != b: parent[max(a, b)] = min(a, b)
    for i in range(sim_nv):
        while parent[i] != parent[parent[i]]: parent[i] = parent[parent[i]]
    roots = sorted(set(parent))
    r2n = {r: i for i, r in enumerate(roots)}
    o2n = np.array([r2n[parent[i]] for i in range(sim_nv)], dtype=np.int32)
    nv = len(roots)

    gt_fm = o2n[sim_fm]
    degen = np.array([gt_fm[fi, 0] == gt_fm[fi, 1] or
                       gt_fm[fi, 1] == gt_fm[fi, 2] or
                       gt_fm[fi, 0] == gt_fm[fi, 2] for fi in range(sim_nf)])
    gt_fm = gt_fm[~degen]; nf = gt_fm.shape[0]

    gt_vm = np.zeros((nv, 3), dtype=np.float64)
    for oi in range(sim_nv):
        gt_vm[o2n[oi]] = sim_vm[oi]

    # 配色
    nl = [normalize_label(l) for l in seg_labels]
    gtl_tmp = ['unlabeled'] * nv
    for oi in range(sim_nv):
        ni = o2n[oi]
        if oi < len(seg_labels) and seg_labels[oi] != 'unlabeled':
            gtl_tmp[ni] = nl[oi]

    pns = sorted(set(l for l in gtl_tmp if is_panel_label(l)))
    np.random.seed(42)
    n2c = {}
    GY = np.array([128, 128, 128], dtype=np.uint8)
    for nm in pns:
        n2c[nm] = np.random.randint(50, 255, 3, dtype=np.uint8)
    gc = np.zeros((nv, 3), dtype=np.uint8)
    for i in range(nv):
        gc[i] = n2c.get(gtl_tmp[i], GY) if is_panel_label(gtl_tmp[i]) else GY

    with open(out_path, 'w') as f:
        f.write('ply\nformat ascii 1.0\n')
        f.write(f'element vertex {nv}\nproperty float x\nproperty float y\nproperty float z\n')
        f.write('property uchar red\nproperty uchar green\nproperty uchar blue\n')
        f.write(f'element face {nf}\nproperty list uchar int vertex_indices\nend_header\n')
        for i in range(nv):
            f.write(f'{gt_vm[i, 0]:.6f} {gt_vm[i, 1]:.6f} {gt_vm[i, 2]:.6f} {gc[i, 0]} {gc[i, 1]} {gc[i, 2]}\n')
        for fi in gt_fm:
            f.write(f'3 {int(fi[0])} {int(fi[1])} {int(fi[2])}\n')

    return gt_vm, gt_fm, nv, nf, nl


def clean_garment_mesh(gt_vm, gt_fm, nv, nf, labels_nl):
    """核心清洗: 顶点标签→面标签→邻域投票→CC过滤→合并导出

    Returns: (merged_verts, merged_faces, merged_labels, export_rate)
    """
    # 1. 顶点标签 → 面标签 (majority vote, 忽略 stitch_)
    face_panel_idx = np.full(nf, -1, dtype=int)
    label_counter = Counter()

    for fi in range(nf):
        v0, v1, v2 = gt_fm[fi]
        ns = [labels_nl[v] for v in (v0, v1, v2) if not labels_nl[v].startswith('stitch')]
        if ns:
            best = Counter(ns).most_common(1)[0][0]
            label_counter[best] += 1
        else:
            best = '__unassigned__'
            label_counter['__unassigned__'] += 1
        face_panel_idx[fi] = -1 if best == '__unassigned__' else 0  # 临时

    unique_labels = sorted([l for l in label_counter if l != '__unassigned__'])
    label_to_idx = {l: i for i, l in enumerate(unique_labels)}
    idx_to_label = unique_labels

    for fi in range(nf):
        v0, v1, v2 = gt_fm[fi]
        ns = [labels_nl[v] for v in (v0, v1, v2) if not labels_nl[v].startswith('stitch')]
        if ns:
            best = Counter(ns).most_common(1)[0][0]
            face_panel_idx[fi] = label_to_idx[best]

    assigned = np.sum(face_panel_idx >= 0)
    print(f"  初次分配: {assigned}/{nf} ({100*assigned/nf:.1f}%), 未分配: {nf-assigned}")

    # 2. 邻域投票填充
    adj = build_face_adjacency(gt_fm)
    for _ in range(20):
        updated = 0
        for fi in range(nf):
            if face_panel_idx[fi] >= 0: continue
            nbs = [face_panel_idx[nb] for nb in adj[fi] if face_panel_idx[nb] >= 0]
            if len(nbs) < 2: continue
            cnt = Counter(nbs); majority, count = cnt.most_common(1)[0]
            if count >= 2:
                face_panel_idx[fi] = majority; updated += 1
        if updated == 0: break

    unassigned = np.sum(face_panel_idx < 0)
    print(f"  邻域填充后未分配: {unassigned}")

    # 3. 连通分量过滤 + 合并
    n_panels = len(idx_to_label)
    colors = generate_distinct_colors(n_panels)
    all_vm, all_fm, all_vcm = [], [], []
    v_off = 0
    merged_labels = []
    total_exported = 0
    total_noise = 0

    for idx in range(n_panels):
        face_mask = (face_panel_idx == idx)
        if np.sum(face_mask) < 50: continue
        comps = find_connected_components(face_mask, adj)
        comps.sort(key=len, reverse=True)
        max_sz = len(comps[0])
        for comp in comps:
            if len(comp) >= 50 and len(comp) >= max_sz * 0.10:
                pf = gt_fm[comp].astype(int)
                uv = np.unique(pf.flatten())
                o2n = {o: n for n, o in enumerate(uv)}
                rm = np.array([[o2n[v] for v in f] for f in pf], dtype=np.int32)
                all_vm.append(gt_vm[uv].astype(np.float64))
                all_fm.append(rm + v_off)
                pc = np.array(colors[idx]) / 255.0
                vcm = np.full((len(uv), 4), 1.0, dtype=np.float64); vcm[:, :3] = pc
                all_vcm.append(vcm)
                v_off += len(uv)
                merged_labels.extend([labels_nl[o] for o in uv])
                total_exported += len(comp)
            else:
                total_noise += len(comp)

    rate = total_exported / nf * 100
    print(f"  导出率: {total_exported}/{nf} ({rate:.1f}%), 噪声: {total_noise}, 未分配: {unassigned}")

    merged_vm = np.vstack(all_vm) if all_vm else np.zeros((0, 3))
    merged_fm = np.vstack(all_fm).astype(np.int32) if all_fm else np.zeros((0, 3), dtype=np.int32)
    all_vcm_stacked = np.vstack(all_vcm) if all_vcm else np.zeros((0, 4))

    return merged_vm, merged_fm, merged_labels, all_vcm_stacked, rate


def save_clean_output(out_dir, sample_name, merged_vm, merged_fm, merged_labels, all_vcm):
    """保存清洗结果: _gt_clean.ply + _gt_clean_labels.txt + _gt_clean_label_viz.ply"""
    import pymeshlab

    # clean.ply (带顶点色)
    ms = pymeshlab.MeshSet()
    ms.add_mesh(pymeshlab.Mesh(
        vertex_matrix=merged_vm.astype(np.float64),
        face_matrix=merged_fm,
        v_color_matrix=all_vcm))
    clean_path = os.path.join(out_dir, f'{sample_name}_gt_clean.ply')
    ms.save_current_mesh(clean_path, save_vertex_color=True, binary=False)

    # clean_labels.txt
    label_path = os.path.join(out_dir, f'{sample_name}_gt_clean_labels.txt')
    with open(label_path, 'w') as lf:
        for lbl in merged_labels:
            lf.write(f"{lbl}\n")

    # label_viz.ply (可视化用)
    cms = pymeshlab.MeshSet(); cms.load_new_mesh(clean_path)
    cv = cms.current_mesh().vertex_matrix()
    cf = cms.current_mesh().face_matrix()

    panel_names = sorted(set(l for l in merged_labels if is_panel_label(l)))
    np.random.seed(42)
    name_to_color = {}
    for name in panel_names:
        name_to_color[name] = np.random.randint(50, 255, 3, dtype=np.uint8)
    GRAY = np.array([128, 128, 128], dtype=np.uint8)

    viz_colors = np.zeros((len(merged_labels), 3), dtype=np.uint8)
    for i, lbl in enumerate(merged_labels):
        viz_colors[i] = name_to_color.get(lbl, GRAY) if is_panel_label(lbl) else GRAY

    viz_path = os.path.join(out_dir, f'{sample_name}_gt_clean_label_viz.ply')
    with open(viz_path, 'w') as f:
        f.write('ply\nformat ascii 1.0\n')
        f.write(f'element vertex {len(merged_labels)}\n')
        f.write('property float x\nproperty float y\nproperty float z\n')
        f.write('property uchar red\nproperty uchar green\nproperty uchar blue\n')
        f.write(f'element face {cf.shape[0]}\n')
        f.write('property list uchar int vertex_indices\nend_header\n')
        for i in range(len(merged_labels)):
            x, y, z = cv[i]
            r, g, b = viz_colors[i]
            f.write(f'{x:.6f} {y:.6f} {z:.6f} {r} {g} {b}\n')
        for fi in cf:
            f.write(f'3 {int(fi[0])} {int(fi[1])} {int(fi[2])}\n')


# ===================== 单件处理 =====================

def process_one(sample_name, data_root=DATA_ROOT):
    """处理单件服装: 完整清洗流程"""
    sample_dir = os.path.join(data_root, sample_name)
    sim_ply = os.path.join(sample_dir, f'{sample_name}_sim.ply')
    seg_path = os.path.join(sample_dir, f'{sample_name}_sim_segmentation.txt')

    if not os.path.exists(sim_ply):
        print(f"  [跳过] 缺少 sim.ply: {sample_name}")
        return None
    if not os.path.exists(seg_path):
        print(f"  [跳过] 缺少 segmentation.txt: {sample_name}")
        return None

    # Step 1: 读取原始数据
    sim_vm, sim_fm, sim_nv, sim_nf = read_sim_ply(sim_ply)
    seg_labels = read_segmentation_labels(seg_path)
    print(f"  原始: {sim_nv}顶点, {sim_nf}面, {len(seg_labels)}标签")

    # 处理身体顶点 (标签不足时补 __body__)
    if len(seg_labels) < sim_nv:
        seg_labels = list(seg_labels) + ['__body__'] * (sim_nv - len(seg_labels))
        print(f"  身体顶点: {sim_nv - len(seg_labels)} (补 __body__)")

    # Step 2: 生成 gt.ply (合并同位置顶点)
    gt_path = os.path.join(sample_dir, f'{sample_name}_gt.ply')
    gt_vm, gt_fm, nv, nf, labels_nl = generate_gt_ply(sim_vm, sim_fm, sim_nv, sim_nf, seg_labels, gt_path)

    # Step 3: 核心清洗
    merged_vm, merged_fm, merged_labels, all_vcm, rate = clean_garment_mesh(gt_vm, gt_fm, nv, nf, labels_nl)

    if len(merged_vm) == 0:
        print(f"  [失败] 无有效面板")
        return None

    # Step 4: 保存输出
    save_clean_output(sample_dir, sample_name, merged_vm, merged_fm, merged_labels, all_vcm)

    return rate


# ===================== 批量处理 =====================

def find_all_samples(data_root=DATA_ROOT):
    """扫描所有服装样本"""
    samples = sorted([d for d in os.listdir(data_root)
                      if d.startswith('rand_') and os.path.isdir(os.path.join(data_root, d))])
    return samples


def main():
    parser = argparse.ArgumentParser(description='GarmentCodeData 数据清洗')
    parser.add_argument('--data_root', default=DATA_ROOT)
    parser.add_argument('--max', type=int, default=None, dest='max_samples',
                        help='最大处理数量')
    parser.add_argument('--samples', nargs='*', default=None,
                        help='指定样本名列表')
    args = parser.parse_args()

    if args.samples:
        samples = args.samples
    else:
        samples = find_all_samples(args.data_root)
        if args.max_samples:
            samples = samples[:args.max_samples]

    total = len(samples)
    print(f"共 {total} 件服装, 开始批量清洗...")
    print("=" * 60)

    ok = fail = 0
    t0 = time.time()
    for i, sn in enumerate(samples):
        print(f"\n[{i+1}/{total}] {sn}")
        try:
            rate = process_one(sn, args.data_root)
            if rate is not None:
                ok += 1
        except Exception as e:
            fail += 1
            print(f"  [ERROR] {e}")
            import traceback; traceback.print_exc()

        elapsed = time.time() - t0
        if (i + 1) % 50 == 0 or i == 0:
            eta = elapsed / (i + 1) * (total - i - 1) if i > 0 else 0
            print(f"  --- 进度: {ok}成功/{fail}失败, 已{elapsed:.0f}s, 预计余{eta:.0f}s")

    elapsed = time.time() - t0
    print(f"\n{'='*60}")
    print(f"完成! {ok}成功/{fail}失败/{total}总计, 耗时{elapsed:.0f}s")


if __name__ == "__main__":
    main()
