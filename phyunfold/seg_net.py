"""Multi-hop MeshConv + dual heads for per-vertex segmentation.

No FPS downsampling — all vertices stay at full resolution.
Stacked MeshConv layers with residuals provide 1-4 hop receptive field
covering the 1-3 vertex wide seam regions.

Heads:
  Seam head:  binary (stitch / not)  — independent 2-class
  Panel head: multi-class (panels)   — panel identity after cutting

Input:  (N, 10) XYZ + normals + curvature + positional encoding + edge_index (2, E)
Output: seam_logits (N, 2), panel_logits (N, C)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ====================== Mesh Graph Convolution ======================

class MeshConv(nn.Module):
    """Graph convolution on mesh edges: h_i' = LeakyReLU(MLP([h_i, mean_{j∈N(i)} h_j]))."""

    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(in_dim * 2, out_dim, bias=False),
            nn.LeakyReLU(0.2),
        )

    def forward(self, x, edge_index):
        """x: (N, D), edge_index: (2, E)."""
        src, dst = edge_index[0], edge_index[1]
        N, D = x.shape

        aggr = torch.zeros(N, D, device=x.device, dtype=x.dtype)
        aggr.scatter_add_(0, src.unsqueeze(-1).expand(-1, D), x[dst])
        deg = torch.zeros(N, device=x.device, dtype=x.dtype)
        deg.scatter_add_(0, src, torch.ones(edge_index.size(1), device=x.device, dtype=x.dtype))
        aggr = aggr / deg.clamp(min=1).unsqueeze(-1)

        return self.mlp(torch.cat([x, aggr], dim=-1))


class MeshConvBlock(nn.Module):
    """MeshConv + LayerNorm + LeakyReLU + residual connection."""

    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.conv = MeshConv(in_dim, out_dim)
        self.norm = nn.LayerNorm(out_dim)
        self.proj = nn.Linear(in_dim, out_dim, bias=False) if in_dim != out_dim else nn.Identity()

    def forward(self, x, edge_index):
        residual = self.proj(x)
        out = self.conv(x, edge_index)
        out = self.norm(out)
        out = F.leaky_relu(out, 0.2)
        return out + residual


# ====================== Learned Query Transformer ======================

class QueryTransformer(nn.Module):
    """Lightweight transformer: 32 learned queries attend to all N vertices.

    Queries → cross-attn(vertices) → self-attn(queries) → FFN → repeat(2x)
    Final: vertices attend to processed queries → broadcast back.

    Cost: O(N × 32) instead of O(N²), adds ~35K params.
    """

    def __init__(self, dim=128, num_queries=32, num_heads=4, num_layers=2):
        super().__init__()
        self.queries = nn.Parameter(torch.randn(1, num_queries, dim) * 0.02)

        self.cross_attn = nn.ModuleList([
            nn.MultiheadAttention(dim, num_heads, batch_first=True, bias=False)
            for _ in range(num_layers)
        ])
        self.self_attn = nn.ModuleList([
            nn.MultiheadAttention(dim, num_heads, batch_first=True, bias=False)
            for _ in range(num_layers)
        ])
        self.ffn = nn.ModuleList([
            nn.Sequential(
                nn.Linear(dim, dim * 2, bias=False),
                nn.GELU(),
                nn.Linear(dim * 2, dim, bias=False),
            )
            for _ in range(num_layers)
        ])
        self.norm_cross = nn.ModuleList([nn.LayerNorm(dim) for _ in range(num_layers)])
        self.norm_self = nn.ModuleList([nn.LayerNorm(dim) for _ in range(num_layers)])
        self.norm_ffn = nn.ModuleList([nn.LayerNorm(dim) for _ in range(num_layers)])

        # Final: vertices attend to processed queries
        self.final_cross = nn.MultiheadAttention(dim, num_heads, batch_first=True, bias=False)
        self.final_norm = nn.LayerNorm(dim)

    def forward(self, h):
        """h: (N, D) vertex features. Returns: h_global (N, D)."""
        N, D = h.shape
        q = self.queries.expand(1, -1, -1)  # (1, Q, D)
        h_batch = h.unsqueeze(0)  # (1, N, D)

        for i in range(len(self.cross_attn)):
            # Cross-attn: queries look at all vertices
            q2, _ = self.cross_attn[i](q, h_batch, h_batch)
            q = self.norm_cross[i](q + q2)
            # Self-attn: queries talk to each other
            q2, _ = self.self_attn[i](q, q, q)
            q = self.norm_self[i](q + q2)
            # FFN
            q = self.norm_ffn[i](q + self.ffn[i](q))

        # Final: each vertex attends to queries → broadcast global context
        h2, _ = self.final_cross(h_batch, q, q)  # (1, N, D)
        h2 = self.final_norm(h_batch + h2)  # residual

        return h2.squeeze(0)  # (N, D)


# ====================== Full model ======================

class SeamNet(nn.Module):
    """Multi-hop MeshConv + global pooling with edge-level cut head.

    Backbone: 4 MeshConvBlock layers (1→2→3→4 hop receptive field)
      - conv1: 10 → 64   (1-hop)
      - conv2: 64 → 64  (2-hop)
      ─ global pool: max+mean → broadcast
      ─ fuse: concat(local, global) → 64
      - conv3: 64 → 128 (3-hop, dilated 2-hop)
      - conv4: 128 → 128 (4-hop, dilated 2-hop)

    Cut head:  Per-edge binary classifier (edge features = [diff, sum])
               Predicts "cut this edge?" for each 1-hop mesh edge.
               Label: cut if endpoint vertex labels differ.

    Panel head: Per-vertex multi-class (+ global context skip).
    """

    def __init__(self, in_dim=10, num_panels=65):
        super().__init__()

        # --- Local backbone ---
        self.conv1 = MeshConvBlock(in_dim, 64)
        self.conv2 = MeshConvBlock(64, 64)

        # --- Global pooling: max+mean → project to 64 ---
        self.global_proj = nn.Sequential(
            nn.Linear(128, 64, bias=False),
            nn.LayerNorm(64),
            nn.LeakyReLU(0.2),
        )

        # --- Fuse local + global: 64+64=128 → 64 ---
        self.fuse = nn.Sequential(
            nn.Linear(128, 64, bias=False),
            nn.LayerNorm(64),
            nn.LeakyReLU(0.2),
        )

        # --- Dilated backbone ---
        self.conv3 = MeshConvBlock(64, 128)
        self.conv4 = MeshConvBlock(128, 128)

        # --- Global transformer: learned queries attend to all vertices ---
        self.transformer = QueryTransformer(dim=128, num_queries=32, num_heads=4, num_layers=2)

        # --- Cut head: per-edge binary (cut / keep) ---
        self.cut_head = nn.Sequential(
            nn.Linear(257, 128, bias=False),
            nn.LayerNorm(128),
            nn.LeakyReLU(0.2),
            nn.Linear(128, 128),
            nn.LayerNorm(128),
            nn.LeakyReLU(0.2),
            nn.Linear(128, 64),
            nn.LayerNorm(64),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.3),
            nn.Linear(64, 2),
        )

        # --- Panel head: local + global + boundary score ---
        self.panel_head = nn.Sequential(
            nn.Linear(128 + 64 + 1, 128, bias=False),
            nn.LayerNorm(128),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.5),
            nn.Linear(128, num_panels),
        )

    def forward(self, x, edge_index=None, edge_index_2hop=None, curv=None):
        """x: (N, in_dim), edge_index: (2, E), edge_index_2hop: (2, E2).
           curv: (N, 2) optional [gaussian, mean] curvature.

        Returns:
          cut_logits:  (E, 2) per-edge cut/keep prediction
          panel_logits: (N, C) per-vertex panel prediction
        """
        if edge_index is None:
            raise ValueError("edge_index is required for MeshConv")
        if edge_index_2hop is None:
            edge_index_2hop = edge_index

        N = x.size(0)

        # --- Local encoding (1-hop) ---
        h = self.conv1(x, edge_index)       # (N, 64), field=1
        h = self.conv2(h, edge_index)       # (N, 64), field=2

        # --- Global context ---
        g = torch.cat([h.max(dim=0)[0], h.mean(dim=0)], dim=-1)  # (128,)
        g = self.global_proj(g)  # (64,)
        g_expand = g.unsqueeze(0).expand(N, -1)  # (N, 64)

        # --- Fuse local + global ---
        h = self.fuse(torch.cat([h, g_expand], dim=-1))  # (N, 64)

        # --- Dilated encoding (2-hop) ---
        h = self.conv3(h, edge_index_2hop)   # (N, 128), field=4
        h = self.conv4(h, edge_index_2hop)   # (N, 128), field=6

        # --- Global transformer: learned queries aggregate long-range context ---
        h = self.transformer(h)  # (N, 128)

        # --- Cut head: per-edge prediction on 1-hop edges ---
        src, dst = edge_index[0], edge_index[1]
        edge_feat = torch.cat([h[src] - h[dst], h[src] + h[dst]], dim=-1)  # (E, 256)
        if curv is not None:
            gauss_diff = (curv[src, 0:1] - curv[dst, 0:1]).abs()  # (E, 1)
        else:
            gauss_diff = torch.zeros(edge_feat.shape[0], 1, device=edge_feat.device)
        edge_feat = torch.cat([edge_feat, gauss_diff], dim=-1)  # (E, 257)
        cut_logits = self.cut_head(edge_feat)  # (E, 2)

        # --- Per-vertex boundary score ---
        cut_prob = F.softmax(cut_logits, dim=-1)[:, 1]  # (E,)
        boundary = torch.zeros(N, device=x.device, dtype=cut_prob.dtype)
        boundary.scatter_add_(0, src, cut_prob)
        boundary.scatter_add_(0, dst, cut_prob)
        deg = torch.zeros(N, device=x.device)
        deg.scatter_add_(0, src, torch.ones_like(cut_prob))
        deg.scatter_add_(0, dst, torch.ones_like(cut_prob))
        boundary = boundary / deg.clamp(min=1)

        # --- Panel head: transformer-enhanced + global + boundary ---
        panel_input = torch.cat([h, g_expand, boundary.unsqueeze(-1)], dim=-1)  # (N, 193)
        panel_logits = self.panel_head(panel_input)  # (N, C)

        return cut_logits, panel_logits
