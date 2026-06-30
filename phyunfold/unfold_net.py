"""PhysUnfolder: GCN + FiLM + Curvature-Gated Relaxation.

Architecture (aligned with PhysUnfolder baseline design):
  1. GCN encoder (3 layers) — local geometry encoding
  2. FiLM modulation — material-conditioned feature affine transform
  3. Geo Head — regress base 2D coordinates U_geo
  4. Relax Head + Curvature Gate — curvature-gated compensation delta
  5. U = U_geo + delta * gate

Input:  (N,3) vertices + (N,2) curvature, (2,E) edge_index, material_type: int
Output: (N,2) 2D coordinates, (N,2) delta, (N,1) gate
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv


class FiLM(nn.Module):
    """Feature-wise Linear Modulation: γ * x + β.

    Generates channel-wise scale γ and shift β from a conditioning signal.
    Used to inject material type information into GCN features.
    """

    def __init__(self, cond_dim, feature_dim):
        super().__init__()
        self.gamma_head = nn.Linear(cond_dim, feature_dim)
        self.beta_head = nn.Linear(cond_dim, feature_dim)

    def forward(self, x, cond):
        gamma = self.gamma_head(cond)
        beta = self.beta_head(cond)
        return gamma * x + beta


class PhysUnfolder(nn.Module):
    """GCN + FiLM physics-constrained panel unfolding network.

    Input:  (N,3) vertices, (2,E) edge_index, (N,2) curvature, material_type: int
    Output: (N,2) 2D coordinates, (N,2) delta, (N,1) gate
    """

    def __init__(self, dim=256, num_materials=3):
        super().__init__()
        self.material_embed = nn.Embedding(num_materials, dim)
        in_dim = 5  # XYZ(3) + curvature(2)

        self.conv1 = GCNConv(in_dim, 128)
        self.conv2 = GCNConv(128, dim)
        self.conv3 = GCNConv(dim, dim)

        self.proj_1 = nn.Linear(in_dim, 128)
        self.proj_2 = nn.Linear(128, dim)
        self.skip_proj = nn.Linear(in_dim, dim)

        self.film = FiLM(cond_dim=dim, feature_dim=dim)

        self.geo_head = nn.Sequential(
            nn.Linear(dim, 64), nn.ReLU(),
            nn.Linear(64, 2),
        )

        self.relax_head = nn.Sequential(
            nn.Linear(dim, 64), nn.ReLU(),
            nn.Linear(64, 2),
        )

        self.curv_gamma = nn.Parameter(torch.tensor(5.0))
        self.curv_beta = nn.Parameter(torch.tensor(-2.5))

    def forward(self, verts, edge_index, curv, material_type=None):
        """verts: (N,3), edge_index: (2,E), curv: (N,2), material_type: () int.

        Returns: U (N,2), delta (N,2), gate (N,1)
        """
        N = verts.shape[0]

        x = torch.cat([verts, curv.clamp(-10.0, 10.0)], dim=-1)

        x_proj_1 = self.proj_1(x)
        h1 = F.relu(self.conv1(x, edge_index))
        h1 = h1 + x_proj_1

        h2 = F.relu(self.conv2(h1, edge_index))
        h2 = h2 + self.proj_2(h1)

        x_skip = self.skip_proj(x)
        h_gcn = self.conv3(h2, edge_index) + x_skip + h2

        if material_type is not None:
            mat_cond = self.material_embed(material_type)
            h = self.film(h_gcn, mat_cond)
        else:
            h = h_gcn

        U_geo = self.geo_head(h)

        delta = self.relax_head(h)
        K_abs = curv[:, 0:1].abs()
        K_min, K_max = K_abs.min(), K_abs.max()
        K_norm = (K_abs - K_min) / (K_max - K_min).clamp(min=1e-6)
        gate = torch.sigmoid(self.curv_gamma * K_norm + self.curv_beta)

        U = U_geo + delta
        return U, delta, gate

    def encode(self, verts, edge_index, curv, material_type=None):
        """Extract per-vertex GCN features h_gcn WITHOUT running geo/relax heads.

        Exposed for external plug-in branches (e.g. DartTopologyBranch) that need
        intermediate geometric features.

        Returns: h_gcn (N, dim) — FiLM-modulated GCN features
        """
        N = verts.shape[0]
        x = torch.cat([verts, curv.clamp(-10.0, 10.0)], dim=-1)

        x_proj_1 = self.proj_1(x)
        h1 = F.relu(self.conv1(x, edge_index)) + x_proj_1
        h2 = F.relu(self.conv2(h1, edge_index)) + self.proj_2(h1)
        x_skip = self.skip_proj(x)
        h_gcn = self.conv3(h2, edge_index) + x_skip + h2

        if material_type is not None:
            mat_cond = self.material_embed(material_type)
            h_gcn = self.film(h_gcn, mat_cond)

        return h_gcn
