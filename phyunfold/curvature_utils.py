"""
Curvature computation utilities for triangle meshes.

Gaussian curvature: angle deficit method (Meyer et al., 2003)
Mean curvature:      cotangent Laplacian method

Pure PyTorch, no external dependencies (no libigl).
"""

import torch
import torch.nn.functional as F


# ====================== Mesh Utility ======================

def mesh_faces_to_edges(faces):
    """Convert mesh faces (F, 3) to undirected edge_index (2, E)."""
    device = faces.device
    edges = torch.cat([
        faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]],
        faces[:, [1, 0]], faces[:, [2, 1]], faces[:, [0, 2]],
    ], dim=0).t()
    edges = torch.unique(edges, dim=1)
    return edges


def compute_2hop_edge_index(edge_index, N):
    """Compute dilated (2-hop) undirected edge_index from 1-hop.

    For each vertex i, its 2-hop neighbors are all k such that
    there exists j with edge(i,j) and edge(j,k), k != i.

    2-hop edge_index used in dilated graph conv layers expands
    the receptive field from 4-hop to 6-hop.

    Returns: (2, E_2hop) tensor, same device as input.
    """
    src = edge_index[0].cpu().numpy()
    dst = edge_index[1].cpu().numpy()

    adj = [[] for _ in range(N)]
    for s, d in zip(src, dst):
        adj[s].append(d)

    edges_2hop = set()
    for i in range(N):
        direct = set(adj[i])
        for j in adj[i]:
            for k in adj[j]:
                if k != i and k not in direct:
                    edges_2hop.add((min(i, k), max(i, k)))

    if edges_2hop:
        s2, d2 = zip(*edges_2hop)
        edge_index_2hop = torch.tensor([s2, d2], device=edge_index.device, dtype=torch.long)
    else:
        edge_index_2hop = torch.zeros((2, 0), device=edge_index.device, dtype=torch.long)

    return edge_index_2hop


# ====================== Boundary Detection ======================

def _detect_boundary_vertices(vertices, faces, N, device):
    """Detect boundary vertices using edge occurrence counting."""
    num_f = faces.shape[0]

    e0 = faces[:, [0, 1]]
    e1 = faces[:, [1, 2]]
    e2 = faces[:, [2, 0]]

    e0_sorted = torch.stack([e0.min(dim=1).values, e0.max(dim=1).values], dim=1)
    e1_sorted = torch.stack([e1.min(dim=1).values, e1.max(dim=1).values], dim=1)
    e2_sorted = torch.stack([e2.min(dim=1).values, e2.max(dim=1).values], dim=1)

    all_hashes = torch.cat([
        e0_sorted[:, 0].long() * N + e0_sorted[:, 1].long(),
        e1_sorted[:, 0].long() * N + e1_sorted[:, 1].long(),
        e2_sorted[:, 0].long() * N + e2_sorted[:, 1].long(),
    ], dim=0)

    unique, counts = torch.unique(all_hashes, return_counts=True)
    boundary_hashes = unique[counts == 1]

    if boundary_hashes.numel() == 0:
        return torch.zeros(N, dtype=torch.bool, device=device)

    v1 = boundary_hashes // N
    v2 = boundary_hashes % N
    boundary_verts = torch.cat([v1, v2]).unique()

    is_boundary = torch.zeros(N, dtype=torch.bool, device=device)
    is_boundary[boundary_verts] = True
    return is_boundary


# ====================== Vertex Normals ======================

def compute_vertex_normals(vertices, faces):
    """Area-weighted average of face normals around each vertex.

    Returns: (N, 3) unit vertex normals
    """
    N = vertices.shape[0]
    device = vertices.device

    v0 = vertices[faces[:, 0]]
    v1 = vertices[faces[:, 1]]
    v2 = vertices[faces[:, 2]]

    e01 = v1 - v0
    e02 = v2 - v0
    cross = torch.cross(e01, e02, dim=-1)
    areas = 0.5 * cross.norm(dim=-1).clamp(min=1e-10)

    weighted = cross / (2.0 * areas.unsqueeze(-1) + 1e-10)
    weighted = weighted * areas.unsqueeze(-1)

    norm = torch.zeros(N, 3, device=device, dtype=vertices.dtype)
    for j in range(3):
        norm.scatter_add_(0, faces[:, j].unsqueeze(-1).expand(-1, 3), weighted)

    return torch.nn.functional.normalize(norm, dim=-1)


# ====================== Combined API ======================

def compute_curvature(vertices, faces):
    """Compute Gaussian and mean curvature for all mesh vertices.

    Args:
        vertices: (N, 3) mesh vertex positions
        faces:    (F, 3) triangle faces as vertex indices

    Returns:
        curvature: (N, 2) tensor with columns [gaussian_curvature, mean_curvature]
    """
    N = vertices.shape[0]
    num_faces = faces.shape[0]
    device = vertices.device

    # --- Shared geometry ---
    v0 = vertices[faces[:, 0]]
    v1 = vertices[faces[:, 1]]
    v2 = vertices[faces[:, 2]]

    e01 = v1 - v0
    e12 = v2 - v1
    e20 = v0 - v2

    l01 = e01.norm(dim=-1).clamp(min=1e-10)
    l12 = e12.norm(dim=-1).clamp(min=1e-10)
    l20 = e20.norm(dim=-1).clamp(min=1e-10)

    e01_n = e01 / l01.unsqueeze(-1)
    e12_n = e12 / l12.unsqueeze(-1)
    e20_n = e20 / l20.unsqueeze(-1)

    # Interior angles
    cos0 = (-e20_n * e01_n).sum(dim=-1).clamp(-1.0, 1.0)
    cos1 = (-e01_n * e12_n).sum(dim=-1).clamp(-1.0, 1.0)
    cos2 = (-e12_n * e20_n).sum(dim=-1).clamp(-1.0, 1.0)

    angle0 = torch.acos(cos0)
    angle1 = torch.acos(cos1)
    angle2 = torch.acos(cos2)

    # Face areas
    e02 = -e20
    cross = torch.cross(e01, e02, dim=-1)
    cross_norm = cross.norm(dim=-1).clamp(min=1e-10)
    face_areas = 0.5 * cross_norm
    bary_area = face_areas / 3.0

    # Face normals
    face_normals = cross / cross_norm.unsqueeze(-1)

    # --- Vertex normals (area-weighted) ---
    vn_weighted = face_normals * face_areas.unsqueeze(-1)
    vert_normals = torch.zeros(N, 3, device=device)
    vert_normals.scatter_add_(0, faces[:, 0].unsqueeze(-1).expand(-1, 3), vn_weighted)
    vert_normals.scatter_add_(0, faces[:, 1].unsqueeze(-1).expand(-1, 3), vn_weighted)
    vert_normals.scatter_add_(0, faces[:, 2].unsqueeze(-1).expand(-1, 3), vn_weighted)
    vert_normals = F.normalize(vert_normals, dim=-1)

    # --- Vertex areas ---
    vertex_areas = torch.zeros(N, device=device)
    vertex_areas.scatter_add_(0, faces[:, 0], bary_area)
    vertex_areas.scatter_add_(0, faces[:, 1], bary_area)
    vertex_areas.scatter_add_(0, faces[:, 2], bary_area)

    # --- Gaussian curvature (angle deficit) ---
    angle_sum = torch.zeros(N, device=device)
    angle_sum.scatter_add_(0, faces[:, 0], angle0)
    angle_sum.scatter_add_(0, faces[:, 1], angle1)
    angle_sum.scatter_add_(0, faces[:, 2], angle2)

    is_boundary = _detect_boundary_vertices(vertices, faces, N, device)
    expected_sum = torch.where(is_boundary, torch.pi, 2.0 * torch.pi)
    gaussian_curv = (expected_sum - angle_sum) / (vertex_areas + 1e-10)

    # --- Mean curvature (cotangent Laplacian) ---
    sin0 = (1.0 - cos0 * cos0).sqrt().clamp(min=1e-10)
    sin1 = (1.0 - cos1 * cos1).sqrt().clamp(min=1e-10)
    sin2 = (1.0 - cos2 * cos2).sqrt().clamp(min=1e-10)

    cot0 = cos0 / sin0
    cot1 = cos1 / sin1
    cot2 = cos2 / sin2

    lap = torch.zeros(N, 3, device=device)
    half = 0.5
    lap.scatter_add_(0, faces[:, 0].unsqueeze(-1).expand(-1, 3),
                     half * (cot2.unsqueeze(-1) * e01 + cot1.unsqueeze(-1) * (-e20)))
    lap.scatter_add_(0, faces[:, 1].unsqueeze(-1).expand(-1, 3),
                     half * (cot2.unsqueeze(-1) * (-e01) + cot0.unsqueeze(-1) * e12))
    lap.scatter_add_(0, faces[:, 2].unsqueeze(-1).expand(-1, 3),
                     half * (cot1.unsqueeze(-1) * e20 + cot0.unsqueeze(-1) * (-e12)))

    lap = lap / (vertex_areas.unsqueeze(-1) + 1e-10)
    mean_curv = -0.5 * (lap * vert_normals).sum(dim=-1)

    curvature = torch.stack([gaussian_curv, mean_curv], dim=-1)
    return curvature
