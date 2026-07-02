"""
Dual-View Conflict-Aware Evidential RUL  —  implementation scaffold (v0).

Design (as agreed):
  * Two node-aligned graph views over the same N sensors:
      - time view     : windowed-signal node features + correlation adjacency
      - spectral view : band-energy node features    + band-coherence adjacency
    (Band-enriched node features keep frequency info without exploding to N*B nodes.)
  * Each view ends in a Normal-Inverse-Gamma (NIG) evidential regression head
    (Amini et al., 2020), giving per-view point estimate + calibrated uncertainty
    + evidence (reliability proxy).
  * Conflict-aware fusion: keeps the estimate on the reliable view under conflict,
    inflates uncertainty honestly, and reduces to inverse-variance fusion under
    agreement. Two baselines included for the built-in comparison:
      - InverseVarianceFusion (overconfident under conflict)
      - MixtureFusion         (MoNIG-style; lands in the valley under conflict)

NOTE ON NOVELTY POSITIONING: the fusion math sits in the MoNIG / dynamic-fusion
family (NeurIPS'21 / ICML'23-24). The contribution must be carried by the
prognostics framing, not the fusion operator. MixtureFusion below is the
MoNIG-proxy baseline; swap in the canonical MoNIG NIG-summation for the paper.

The GraphEncoder is a deliberately minimal GCN so the file runs end-to-end.
Replace it with your LCGC / RGC encoder via the same (x, A) -> (B, d) interface.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

EPS = 1e-8


# ----------------------------------------------------------------------------- #
# Evidential (NIG) head, predictive statistics, and losses
# ----------------------------------------------------------------------------- #
class EvidentialHead(nn.Module):
    """Maps a graph-level embedding to NIG parameters (gamma, nu, alpha, beta)."""

    def __init__(self, in_dim: int):
        super().__init__()
        self.fc = nn.Linear(in_dim, 4)

    def forward(self, h):                       # h: (B, in_dim)
        gamma, log_nu, log_alpha, log_beta = self.fc(h).split(1, dim=-1)
        nu = F.softplus(log_nu)                 # nu > 0
        alpha = F.softplus(log_alpha) + 1.0     # alpha > 1  (finite mean/var)
        beta = F.softplus(log_beta)             # beta > 0
        return (gamma.squeeze(-1), nu.squeeze(-1),
                alpha.squeeze(-1), beta.squeeze(-1))


def nig_predictive(gamma, nu, alpha, beta):
    """Return (total_var, evidence, aleatoric, epistemic)."""
    aleatoric = beta / (alpha - 1.0)
    epistemic = beta / (nu * (alpha - 1.0))
    total_var = aleatoric + epistemic           # = beta(1+nu)/(nu(alpha-1))
    evidence = 2.0 * nu + alpha                  # Phi: reliability proxy
    return total_var, evidence, aleatoric, epistemic


def der_loss(y, gamma, nu, alpha, beta, lam_reg: float = 1.0):
    """Deep Evidential Regression loss (Amini et al., 2020): NLL + evidence reg."""
    omega = 2.0 * beta * (1.0 + nu)
    nll = (0.5 * torch.log(math.pi / (nu + EPS))
           - alpha * torch.log(omega + EPS)
           + (alpha + 0.5) * torch.log((y - gamma) ** 2 * nu + omega + EPS)
           + torch.lgamma(alpha) - torch.lgamma(alpha + 0.5))
    reg = torch.abs(y - gamma) * (2.0 * nu + alpha)
    return (nll + lam_reg * reg).mean()


def gaussian_nll(y, mean, var):
    return (0.5 * torch.log(2.0 * math.pi * var + EPS)
            + 0.5 * (y - mean) ** 2 / (var + EPS)).mean()


# ----------------------------------------------------------------------------- #
# Fusion rules
# ----------------------------------------------------------------------------- #
class ConflictAwareEvidentialFusion(nn.Module):
    """Our rule. Mean: evidence/conflict-aware discounted-precision weights.
       Var:  conflict-controlled precision interpolation + between-view spread.
       lam_conflict is the single discount hyperparameter."""

    def __init__(self, lam_conflict: float = 0.1):
        super().__init__()
        self.lam = lam_conflict

    def forward(self, p_t, p_f):
        gt, nut, at, bt = p_t
        gf, nuf, af, bf = p_f
        s2t, phit, _, _ = nig_predictive(gt, nut, at, bt)
        s2f, phif, _, _ = nig_predictive(gf, nuf, af, bf)

        taut, tauf = 1.0 / (s2t + EPS), 1.0 / (s2f + EPS)
        kappa = (gt - gf) ** 2 / (s2t + s2f + EPS)      # disagreement / pooled unc.
        c = kappa / (1.0 + kappa)                       # bounded in [0,1)
        wt = phit / (phit + phif + EPS)                 # evidence share
        wf = phif / (phit + phif + EPS)

        # --- fused mean: shift toward the higher-evidence view under conflict ---
        gdt = torch.exp(-self.lam * kappa * (1.0 - wt))
        gdf = torch.exp(-self.lam * kappa * (1.0 - wf))
        rt, rf = taut * gdt, tauf * gdf
        Z = rt + rf + EPS
        rho_t, rho_f = rt / Z, rf / Z
        yhat = rho_t * gt + rho_f * gf

        # --- fused variance: sharpen on agreement, fall back + inflate on conflict
        tau_fused = (1.0 - c) * (taut + tauf) + c * torch.maximum(taut, tauf)
        spread = rho_t * (gt - yhat) ** 2 + rho_f * (gf - yhat) ** 2
        var = 1.0 / (tau_fused + EPS) + spread
        return {"mean": yhat, "var": var, "kappa": kappa}


class InverseVarianceFusion(nn.Module):
    """Baseline: precision-weighted evidential fusion, conflict-blind."""

    def forward(self, p_t, p_f):
        gt, nut, at, bt = p_t
        gf, nuf, af, bf = p_f
        s2t, _, _, _ = nig_predictive(gt, nut, at, bt)
        s2f, _, _, _ = nig_predictive(gf, nuf, af, bf)
        taut, tauf = 1.0 / (s2t + EPS), 1.0 / (s2f + EPS)
        yhat = (taut * gt + tauf * gf) / (taut + tauf)
        var = 1.0 / (taut + tauf)
        return {"mean": yhat, "var": var, "kappa": (gt - gf) ** 2 / (s2t + s2f + EPS)}


class MixtureFusion(nn.Module):
    """MoNIG-proxy baseline: evidence-weighted mixture (law of total variance).
       Replace with the canonical MoNIG NIG-summation operator for the paper."""

    def forward(self, p_t, p_f):
        gt, nut, at, bt = p_t
        gf, nuf, af, bf = p_f
        s2t, phit, _, _ = nig_predictive(gt, nut, at, bt)
        s2f, phif, _, _ = nig_predictive(gf, nuf, af, bf)
        wt = phit / (phit + phif + EPS)
        wf = phif / (phit + phif + EPS)
        yhat = wt * gt + wf * gf
        var = wt * s2t + wf * s2f + wt * (gt - yhat) ** 2 + wf * (gf - yhat) ** 2
        return {"mean": yhat, "var": var, "kappa": (gt - gf) ** 2 / (s2t + s2f + EPS)}


# ----------------------------------------------------------------------------- #
# View construction (node-aligned: both views live on the same N sensor nodes)
# ----------------------------------------------------------------------------- #
def _norm_adj(A):
    """Symmetric-normalized adjacency with self-loops: D^-1/2 (A+I) D^-1/2."""
    B, N, _ = A.shape
    A = A + torch.eye(N, device=A.device).unsqueeze(0)
    deg = A.sum(-1).clamp(min=EPS)
    dinv = deg.pow(-0.5)
    return dinv.unsqueeze(-1) * A * dinv.unsqueeze(-2)


def _corr_adj(X):
    """Abs Pearson correlation across sensors, computed over the feature axis."""
    Xc = X - X.mean(-1, keepdim=True)
    cov = torch.bmm(Xc, Xc.transpose(1, 2))
    d = torch.sqrt(torch.diagonal(cov, dim1=1, dim2=2).clamp(min=EPS))
    corr = cov / (d.unsqueeze(-1) * d.unsqueeze(-2) + EPS)
    return _norm_adj(corr.abs())


def build_time_view(X):
    """X: (B, N, L) raw window. Returns (node_feats, normalized_adjacency)."""
    return X, _corr_adj(X)


def build_spectral_view(X, n_bands: int = 4):
    """Per-sensor band energies as node features; band-profile coherence as edges."""
    mag = torch.fft.rfft(X, dim=-1).abs()       # (B, N, F)
    Fbins = mag.shape[-1]
    edges = torch.linspace(0, Fbins, n_bands + 1).long()
    bands = torch.stack([mag[..., edges[i]:edges[i + 1]].sum(-1)
                         for i in range(n_bands)], dim=-1)   # (B, N, n_bands)
    bands = torch.log1p(bands)
    return bands, _corr_adj(bands)


# ----------------------------------------------------------------------------- #
# Minimal swappable graph encoder  (replace with your LCGC / RGC)
# ----------------------------------------------------------------------------- #
class GCNLayer(nn.Module):
    def __init__(self, i, o):
        super().__init__()
        self.lin = nn.Linear(i, o)

    def forward(self, x, A):                    # x:(B,N,Fi)  A:(B,N,N)
        return F.relu(self.lin(torch.bmm(A, x)))


class GraphEncoder(nn.Module):
    def __init__(self, in_f, hid, out):
        super().__init__()
        self.g1 = GCNLayer(in_f, hid)
        self.g2 = GCNLayer(hid, out)

    def forward(self, x, A):
        h = self.g2(self.g1(x, A), A)
        return h.mean(dim=1)                     # graph-level embedding (B, out)


# ----------------------------------------------------------------------------- #
# Full model
# ----------------------------------------------------------------------------- #
class DualViewEvidentialRUL(nn.Module):
    def __init__(self, n_sensors, win_len, n_bands=4, hid=32, emb=32,lam_conflict=0.1, fusion="conflict"):
        super().__init__()
        self.n_bands = n_bands
        self.enc_t = GraphEncoder(win_len, hid, emb)
        self.enc_f = GraphEncoder(n_bands, hid, emb)
        self.head_t = EvidentialHead(emb)
        self.head_f = EvidentialHead(emb)
        self.fusion = {"conflict": ConflictAwareEvidentialFusion(lam_conflict),
                       "invvar": InverseVarianceFusion(),
                       "mixture": MixtureFusion()}[fusion]

    def forward(self, X):                        # X: (B, N, L)
        ft, At = build_time_view(X)
        fs, As = build_spectral_view(X, self.n_bands)
        p_t = self.head_t(self.enc_t(ft, At))
        p_f = self.head_f(self.enc_f(fs, As))
        fused = self.fusion(p_t, p_f)
        return {"p_t": p_t, "p_f": p_f, **fused}

    def loss(self, out, y, w_view=1.0, lam_reg=1.0):
        l_t = der_loss(y, *out["p_t"], lam_reg=lam_reg)
        l_f = der_loss(y, *out["p_f"], lam_reg=lam_reg)
        l_fused = gaussian_nll(y, out["mean"], out["var"])
        return l_fused + w_view * (l_t + l_f), {"t": l_t.item(),
                                                "f": l_f.item(),
                                                "fused": l_fused.item()}


# ----------------------------------------------------------------------------- #
# Self-test
# ----------------------------------------------------------------------------- #
if __name__ == "__main__":
    torch.manual_seed(0)

    print("=" * 64)
    print("1) END-TO-END: forward / loss / backward on a synthetic batch")
    print("=" * 64)
    B, N, L = 16, 14, 48
    X = torch.randn(B, N, L)
    y = torch.rand(B) * 125.0                    # C-MAPSS-style capped RUL
    model = DualViewEvidentialRUL(N, L, fusion="conflict")
    out = model(X)
    loss, parts = model.loss(out, y)
    loss.backward()
    gnorm = sum(p.grad.norm().item() for p in model.parameters() if p.grad is not None)
    allfin = all(torch.isfinite(p.grad).all() for p in model.parameters()
                 if p.grad is not None)
    print(f"  fused mean/var shapes : {tuple(out['mean'].shape)}, {tuple(out['var'].shape)}")
    print(f"  loss = {loss.item():.3f}   parts = {parts}")
    print(f"  grad norm = {gnorm:.3f}   all grads finite = {allfin}")

    print("\n" + "=" * 64)
    print("2) BEHAVIOURAL CHECK: fusion rule on the two hand-set cases")
    print("   (reproduces the numerical sanity check we verified earlier)")
    print("=" * 64)

    def case(name, p_t, p_f):
        t = tuple(torch.tensor([v], dtype=torch.float32) for v in p_t)
        f = tuple(torch.tensor([v], dtype=torch.float32) for v in p_f)
        for label, fz in [("conflict-discount", ConflictAwareEvidentialFusion(0.1)),
                          ("inverse-variance ", InverseVarianceFusion()),
                          ("mixture (MoNIG~) ", MixtureFusion())]:
            r = fz(t, f)
            print(f"    {label}: yhat={r['mean'].item():6.2f}  "
                  f"sigma={r['var'].item()**0.5:6.2f}  kappa={r['kappa'].item():6.2f}")
        print()

    # (gamma, nu, alpha, beta)
    print("  AGREEMENT  (both views close & moderately confident):")
    case("agree", (22.0, 8.0, 6.0, 30.0), (21.5, 7.0, 5.0, 28.0))
    print("  CONFLICT   (time view confounded->55, unreliable; spectral->18, reliable; truth~18):")
    case("conflict", (55.0, 2.0, 3.0, 60.0), (18.0, 9.0, 7.0, 25.0))