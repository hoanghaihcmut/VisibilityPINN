import time
import csv
import warnings
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
import torch.optim as optim

# =====================
# Config & Hyperparameters
# =====================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DOMAIN_LOW, DOMAIN_HIGH = 0.0, 1.0
X_STAR = torch.tensor([0.1, 0.1], dtype=torch.float32, device=DEVICE)

HIDDEN_SIZE = 256
NUM_LAYERS = 8
act_FUNCTION = nn.GELU()

LR_INIT = 1e-3
LR_MIN = 1e-7
EPOCHS = 100000
BATCH_SIZE = 4096
EPS_INIT, EPS_FINAL = 5e-1, 1e-3
PATIENCE = 20000
TOL = 1e-5
MODEL_DIR = Path("export_data"); MODEL_DIR.mkdir(exist_ok=True)
LOG_CSV = MODEL_DIR / "train_log.csv"

# -----------------------------------------------------------------------------
# Obstacle Function
# -----------------------------------------------------------------------------
def sdf_circles(xy: torch.Tensor, centers: torch.Tensor, radii: torch.Tensor) -> torch.Tensor:
    if centers.numel() == 0 or radii.numel() == 0:
        return torch.full((xy.shape[0],), float('-inf'), device=xy.device)
    diff = xy.unsqueeze(1) - centers.unsqueeze(0)
    dist = diff.norm(dim=2)
    sdf = radii.unsqueeze(0) - dist
    return sdf.max(dim=1).values


def sdf_circles(xy: torch.Tensor, centers: torch.Tensor, radii: torch.Tensor) -> torch.Tensor:
    if centers.numel() == 0 or radii.numel() == 0:
        return torch.full((xy.shape[0],), float("-inf"), device=xy.device)
    diff = xy.unsqueeze(1) - centers.unsqueeze(0)
    dist = diff.norm(dim=2)
    sdf = radii.unsqueeze(0) - dist
    return sdf.max(dim=1).values


def sdf_rounded_squares(
    xy: torch.Tensor,
    centers: torch.Tensor,
    half_sizes: torch.Tensor,
    corner_r: torch.Tensor,
) -> torch.Tensor:
    if centers.numel() == 0 or half_sizes.numel() == 0:
        return torch.full((xy.shape[0],), float('-inf'), device=xy.device)
    p = (xy.unsqueeze(1) - centers.unsqueeze(0)).abs()
    k = half_sizes.unsqueeze(0) - corner_r
    q = p - k
    dist_out = torch.clamp(q, min=0.0).norm(dim=2)
    dist_in = torch.clamp(q.max(dim=2).values, max=0.0)
    sdf = corner_r - dist_out - dist_in
    return sdf.max(dim=1).values


def varphi(
    xy: torch.Tensor,
    circ_centers: torch.Tensor,
    circ_radii: torch.Tensor,
    sq_centers: torch.Tensor,
    sq_half: torch.Tensor,
    sq_r: torch.Tensor,
) -> torch.Tensor:
    phi_c = sdf_circles(xy, circ_centers, circ_radii)
    phi_s = sdf_rounded_squares(xy, sq_centers, sq_half, sq_r)
    return torch.maximum(phi_c, phi_s)

# -----------------------------------------------------------------------------
# VisibilityNet2D Model
# -----------------------------------------------------------------------------
class VisibilityNet2D(nn.Module):
    def __init__(
        self,
        circ_centers: torch.Tensor,
        circ_radii: torch.Tensor,
        sq_centers: torch.Tensor,
        sq_half: torch.Tensor,
        sq_r: float,
        x_star: torch.Tensor = X_STAR,
        hidden: int = HIDDEN_SIZE,
        layers: int = NUM_LAYERS,
    ):
        super().__init__()
        circ_centers = circ_centers.to(DEVICE)
        circ_radii = circ_radii.to(DEVICE)
        sq_centers = sq_centers.to(DEVICE)
        sq_half = sq_half.to(DEVICE)
        self.register_buffer("circ_centers", circ_centers)
        self.register_buffer("circ_radii", circ_radii)
        self.register_buffer("sq_centers", sq_centers)
        self.register_buffer("sq_half", sq_half)
        self.register_buffer("sq_r", torch.tensor(sq_r, dtype=torch.float32, device=DEVICE))
        self.register_buffer("x_star", x_star)
        with torch.no_grad():
            self.register_buffer(
                "varphi_xs",
                varphi(
                    x_star.unsqueeze(0),
                    circ_centers, circ_radii,
                    sq_centers, sq_half, self.sq_r
                )[0]
            )

        act = act_FUNCTION
        layers_list = [nn.Linear(2, hidden), act]
        for _ in range(layers - 2):
            layers_list += [nn.Linear(hidden, hidden), act]
        layers_list.append(nn.Linear(hidden, 1))
        self.net = nn.Sequential(*layers_list)

    def _varphi(self, xy: torch.Tensor) -> torch.Tensor:
        return varphi(
            xy,
            self.circ_centers, self.circ_radii,
            self.sq_centers, self.sq_half, self.sq_r
        )

    def _grad_varphi(self, xy: torch.Tensor) -> torch.Tensor:
        xy_ = xy.clone().detach().requires_grad_(True)
        phi = self._varphi(xy_)
        return torch.autograd.grad(phi.sum(), xy_, create_graph=True)[0]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        r2 = (x - self.x_star).pow(2).sum(dim=1)
        theta = self.net(x).squeeze(-1)
        return self.varphi_xs + r2 * theta

# -----------------------------------------------------------------------------
# Sampling & Loss computation
# -----------------------------------------------------------------------------
def sample_uniform(n: int) -> torch.Tensor:
    return torch.rand(n, 2, device=DEVICE) * (DOMAIN_HIGH - DOMAIN_LOW) + DOMAIN_LOW


def compute_losses(model: VisibilityNet2D, X1, X2, X3, eps):
    X1.requires_grad_(True)
    r1 = X1 - model.x_star
    u1 = model(X1)
    phi1 = model._varphi(X1)
    grad_u1 = torch.autograd.grad(u1.sum(), X1, create_graph=True)[0]
    grad_phi1 = model._grad_varphi(X1)
    cond1 = (u1 > phi1) | ((r1 * grad_phi1).sum(dim=1) <= 0)
    L1 = ((r1 * grad_u1).sum(dim=1)[cond1] ** 2).mean() if cond1.any() else torch.tensor(0.0, device=DEVICE)

    X2.requires_grad_(True)
    r2 = X2 - model.x_star
    u2 = model(X2)
    phi2 = model._varphi(X2)
    grad_u2 = torch.autograd.grad(u2.sum(), X2, create_graph=True)[0]
    grad_phi2 = model._grad_varphi(X2)
    cond2 = (r2 * grad_phi2).sum(dim=1) > 0
    diff2 = (r2 * grad_u2).sum(dim=1) - (r2 * grad_phi2).sum(dim=1)
    L2 = (diff2[cond2] ** 2).mean() if cond2.any() else torch.tensor(0.0, device=DEVICE)

    u3 = model(X3)
    phi3 = model._varphi(X3)
    cond3 = u3 < phi3
    L3 = ((phi3 - u3)[cond3] ** 2).mean() if cond3.any() else torch.tensor(0.0, device=DEVICE)

    return L1, L2, L3

# -----------------------------------------------------------------------------
# Training
# -----------------------------------------------------------------------------
def train_model(
    circ_centers: torch.Tensor,
    circ_radii: torch.Tensor,
    sq_centers: torch.Tensor,
    sq_half: torch.Tensor,
    sq_r: float,
    epochs: int = EPOCHS,
    batch_size: int = BATCH_SIZE,
    lr_init: float = LR_INIT,
    lr_min: float = LR_MIN,
    eps_init: float = EPS_INIT,
    eps_final: float = EPS_FINAL,
    patience: int = PATIENCE,
    tol: float = 0.0,
    compile_mode: Optional[str] = "reduce-overhead",
    model_dir: Path = MODEL_DIR,
) -> VisibilityNet2D:
    model = VisibilityNet2D(
        circ_centers,
        circ_radii,
        sq_centers,
        sq_half,
        sq_r
    ).to(DEVICE)
    try:
        model = torch.compile(model, mode=compile_mode)
        print("Model compiled with torch.compile")
    except Exception:
        warnings.warn("torch.compile not supported; using uncompiled model", RuntimeWarning)

    optimizer = optim.AdamW(model.parameters(), lr=lr_init, weight_decay=1e-4)

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=2000,
        min_lr=lr_min, verbose=True
    )
    scaler = torch.cuda.amp.GradScaler(enabled=DEVICE.type == "cuda")

    best_loss = float("inf")
    epochs_no_improve = 0
    start_time = time.time()

    with LOG_CSV.open("w", newline="") as f:
        csv.writer(f).writerow(["epoch","loss","L1","L2","L3","eps","lr"])

    for epoch in range(1, epochs + 1):
        eps = eps_init * ((eps_final / eps_init) ** (epoch / epochs))

        # G1 sampling
        X1 = sample_uniform(batch_size * 2)
        mask1 = (X1 - model.x_star).norm(dim=1) > 1e-3
        X1 = X1[mask1][:batch_size]

        # G2 sampling
        Xc = sample_uniform(int(batch_size * 1.5))
        with torch.no_grad():
            uc, phic = model(Xc), model._varphi(Xc)
        mask2 = (uc.sub(phic).abs() < eps) & ((Xc - model.x_star).norm(dim=1) > 1e-3)
        X2 = Xc[mask2]
        if X2.size(0) < batch_size:
            X2 = torch.cat([X2, sample_uniform(batch_size - X2.size(0))], dim=0)
        else:
            X2 = X2[:batch_size]

        # G3 sampling
        X3_cand = sample_uniform(batch_size * 2)
        with torch.no_grad():
            uc3, phic3 = model(X3_cand), model._varphi(X3_cand)
            mask3 = (uc3 < phic3) & ((X3_cand - model.x_star).norm(dim=1) > 1e-3)
        X3 = X3_cand[mask3]
        if X3.size(0) < batch_size:
            X3 = torch.cat([X3, sample_uniform(batch_size - X3.size(0))], dim=0)
        else:
            X3 = X3[:batch_size]

        optimizer.zero_grad(set_to_none=True)
        with torch.cuda.amp.autocast(enabled=DEVICE.type == "cuda"):
            L1, L2, L3 = compute_losses(model, X1, X2, X3, eps)
            loss = L1 + L2 + L3
        scaler.scale(loss).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()

        ####
        scheduler.step(loss.item())

        with LOG_CSV.open("a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([epoch, loss.item(), L1.item(), L2.item(), L3.item(), eps, optimizer.param_groups[0]['lr']])

        if epoch % 500 == 0 or epoch == 1:
            elapsed = time.time() - start_time
            current_lr = optimizer.param_groups[0]['lr']
            print(
                f"Epoch {epoch}/{epochs} | Loss: {loss.item():.4e} | L1: {L1.item():.4e} | L2: {L2.item():.4e} | L3: {L3.item():.4e} | eps={eps:.2e} | LR={current_lr:.2e} | {elapsed:.1f}s"
            )
            start_time = time.time()
            torch.save(model.state_dict(), model_dir / f"visibility2d_model_{epoch}.pt")

        if loss.item() < best_loss:
            best_loss = loss.item()
            epochs_no_improve = 0
            torch.save(model.state_dict(), model_dir / "visibility2d_model_best.pt")
        else:
            epochs_no_improve += 1
            # if epochs_no_improve >= patience:
            #     print(f"Early stopping at epoch {epoch}")
            #     break

    torch.save(model.state_dict(), model_dir / "visibility2d_model_final.pt")
    return model

# -----------------------------------------------------------------------------
if __name__ == "__main__":
    circle_triples = [(0.6, 0.4, 0.2),(0.4, 0.6, 0.15)]
    print("Using circles:", circle_triples)

    square_triples = [(0.25, 0.9, 0.15, 0.05, 0.02)] 
    print("Using squares:", square_triples)

    circ_centers = torch.tensor(
        [[x, y] for x, y, _ in circle_triples], dtype=torch.float32, device=DEVICE
    )
    circ_radii = torch.tensor(
        [r for _, _, r in circle_triples], dtype=torch.float32, device=DEVICE
    )

    sq_centers = torch.tensor(
        [t[:2] for t in square_triples], dtype=torch.float32, device=DEVICE
    )
    sq_half = torch.tensor(
        [t[2:4] for t in square_triples], dtype=torch.float32, device=DEVICE
    )
    sq_r = square_triples[0][4] if square_triples else 0.0

    _ = train_model(circ_centers, circ_radii, sq_centers, sq_half, sq_r, tol=TOL)
