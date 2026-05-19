import math
import copy
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset, random_split
from torchdiffeq import odeint
from tqdm.notebook import trange
from torch.func import vmap, jacrev
from scipy.stats import chi2
import matplotlib.pyplot as plt
import torch.nn.functional as F


class MPFourier(nn.Module):
    def __init__(self, num_channels: int, max_freq: float = 1000.0):
        super().__init__()
        assert num_channels % 2 == 0

        half_dim = num_channels // 2
        self.register_buffer(
            "frequencies",
            torch.exp(torch.linspace(0, math.log(max_freq), half_dim)),
        )

        self.mlp = nn.Linear(num_channels, num_channels)
        self.activation = nn.LeakyReLU()

    def forward(self, t):
        if t.dim() == 1:
            t = t[:, None]

        args = 2 * math.pi * t * self.frequencies
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        return self.activation(self.mlp(emb))


class ResidualMLP(nn.Module):
    def __init__(self, dim):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(dim, dim),
            nn.LeakyReLU(),
            nn.Linear(dim, dim),
        )

    def forward(self, x):
        return x + self.net(x)


class FlowNet(nn.Module):
    def __init__(self, params):
        super().__init__()

        self.dims_x = params["dims_x"]
        self.dims_c = params.get("dims_c", 0)
        self.dim_t = params.get("dim_t", 32)

        width = params.get("internal_size", 128)
        depth = params.get("hidden_layers", 4)

        self.time = MPFourier(
            self.dim_t,
            max_freq=params.get("max_freq", 1000.0),
        )

        dims_in = self.dims_x + self.dims_c + self.dim_t

        self.net = nn.Sequential(
            nn.Linear(dims_in, width),
            nn.LeakyReLU(),
            *[ResidualMLP(width) for _ in range(depth)],
            nn.Linear(width, self.dims_x),
        )

    def forward(self, x, t, c=None):
        t = self.time(t)

        if c is not None:
            x = torch.cat([x, c], dim=-1)

        return self.net(torch.cat([x, t], dim=-1))


class Trainer:
    def __init__(self, params):
        self.params = params
        self.dims_x = params["dims_x"]
        self.dims_c = params.get("dims_c", 0)

        self.device = params.get(
            "device",
            "cuda" if torch.cuda.is_available() else "cpu",
        )

        self.model = FlowNet(params).to(self.device)
        self.ema_model = copy.deepcopy(self.model).eval()

        for p in self.ema_model.parameters():
            p.requires_grad_(False)

        self.opt = torch.optim.AdamW(
            self.model.parameters(),
            lr=params.get("lr", 1e-3),
            weight_decay=params.get("weight_decay", 0.0),
        )

        self.history = {"train": [], "test": []}

    @torch.no_grad()
    def ema_update(self):
        decay = self.params.get("ema_decay", 0.999)

        for p_ema, p in zip(self.ema_model.parameters(), self.model.parameters()):
            p_ema.data.mul_(decay).add_(p.data, alpha=1.0 - decay)

    def loss(self, x, c=None):
        x0 = torch.randn_like(x)
        t = torch.rand(x.shape[0], 1, device=x.device, dtype=x.dtype)

        xt = (1.0 - t) * x0 + t * x
        target = x - x0

        pred = self.model(xt, t, c)

        return (pred - target).pow(2).mean()

    def loaders(self, x, c=None):
        x = torch.as_tensor(x, dtype=torch.float32)

        if c is None:
            c = torch.empty(len(x), 0)
        else:
            c = torch.as_tensor(c, dtype=torch.float32)

        data = TensorDataset(x, c)

        ntrain = int(self.params.get("train_fraction", 0.8) * len(data))
        ntest = len(data) - ntrain

        train, test = random_split(
            data,
            [ntrain, ntest],
            generator=torch.Generator().manual_seed(self.params.get("seed", 123)),
        )

        batch_size = self.params.get("batch_size", 512)

        return (
            DataLoader(train, batch_size=batch_size, shuffle=True),
            DataLoader(test, batch_size=batch_size, shuffle=False),
        )

    def step_epoch(self, loader, train=True):
        self.model.train(train)
        losses = []

        for x, c in loader:
            x = x.to(self.device)
            c = c.to(self.device)
            c = None if c.shape[-1] == 0 else c

            with torch.set_grad_enabled(train):
                loss = self.loss(x, c)

                if train:
                    self.opt.zero_grad()
                    loss.backward()
                    self.opt.step()
                    self.ema_update()

            losses.append(loss.item())

        return np.mean(losses)

    def train(self, x, c=None):
        train_loader, test_loader = self.loaders(x, c)
        
        epochs = self.params.get("epochs", 100)
        
        pbar = trange(epochs)
        
        for epoch in pbar:
            train_loss = self.step_epoch(train_loader, train=True)
            test_loss = self.step_epoch(test_loader, train=False)
            
            self.history["train"].append(train_loss)
            self.history["test"].append(test_loss)
            
            pbar.set_description(
                f"train={train_loss:.4e} test={test_loss:.4e}"
            )
            
        return self.history



    def log_prob(
            self,
            x,
            c=None,
            nsteps=256,
            method="rk4",
    ):
        model = self.ema_model.to(device=x.device, dtype=x.dtype).eval()

        x = torch.as_tensor(x, dtype=torch.float32, device=self.device)

        if c is not None:
            c = torch.as_tensor(c, dtype=torch.float32, device=self.device)

        batch_size = x.size(0)

        def divergence_fn(x_t, t):
            def single_forward(x_single, t_single, c_single):
                return model(
                    x_single.unsqueeze(0),
                    t_single.unsqueeze(0),
                    None if c is None else c_single.unsqueeze(0),
                ).squeeze(0)

            jac = vmap(jacrev(single_forward))(
                x_t,
                t,
                c if c is not None else torch.zeros(batch_size, 0, device=x.device),
            )

            return torch.einsum("bii->b", jac)

        def ode_wrapper(t, states):
            x_t, logp_t = states
            
            t_batch = t * torch.ones(
                batch_size,
                1,
                device=x_t.device,
                dtype=x_t.dtype,
            )
            
            v = model(x_t, t_batch, c)
            
            div = divergence_fn(x_t, t_batch)
            
            return (
                v,
                -div,
            )

        logp0 = torch.zeros(batch_size, device=x.device)

        t_eval = torch.linspace(
            1.0,
            0.0,
            nsteps,
            device=x.device,
            dtype=x.dtype,
        )
        
        x0, delta_logp = odeint(
            func=ode_wrapper,
            y0=(x, logp0),
            t=t_eval,
            method=method,
        )
        
        x0 = x0[-1]
        delta_logp = delta_logp[-1]
        
        log_base = (
            -0.5 * (x0**2).sum(dim=-1)
            -0.5 * self.dims_x * math.log(2 * math.pi)
        )
        
        return log_base - delta_logp
    
    @torch.no_grad()
    def sample(
        self,
        c=None,
        num_evts=0,
        device=None,
        dtype=None,
        nsteps=256,
        method="midpoint",
    ):
        model = self.ema_model.eval()

        if c is not None:
            c = torch.as_tensor(c)

            batch_size = c.size(0)
            device = device if device is not None else c.device
            dtype = dtype if dtype is not None else c.dtype

            c = c.to(device=device, dtype=dtype)
        else:
            batch_size = num_evts
            device = device if device is not None else self.device
            dtype = dtype if dtype is not None else torch.float32

        model = model.to(device=device, dtype=dtype)

        def net_wrapper(t, x_t):
            t = t * torch.ones_like(x_t[:, [0]], device=device, dtype=dtype)
            return model(x_t, t, c)

        x0 = torch.randn(
            batch_size,
            self.dims_x,
            device=device,
            dtype=dtype,
        )

        t_eval = torch.linspace(
            0.0,
            1.0,
            nsteps,
            device=device,
            dtype=dtype,
        )

        x_t = odeint(
            func=net_wrapper,
            y0=x0,
            t=t_eval,
            method=method,
        )

        return x_t[-1]

    def save(self, path):
        torch.save(
            {
                "params": self.params,
                "model": self.model.state_dict(),
                "ema": self.ema_model.state_dict(),
                "opt": self.opt.state_dict(),
                "history": self.history,
            },
            path,
        )

    def load(self, path):
        ckpt = torch.load(path, map_location=self.device)

        self.model.load_state_dict(ckpt["model"])
        self.ema_model.load_state_dict(ckpt["ema"])
        self.opt.load_state_dict(ckpt["opt"])
        self.history = ckpt["history"]




@torch.no_grad()
def profile_likelihood_grid_2d(
    flow,
    f_obs,
    u0_grid,
    u1_grid,
    cl=0.90,
    nsteps=128,
    batch_size=4096,
):
    """
    Assumes the flow was trained as:
        flow.train(f_u, c=u)

    so that:
        flow.log_prob(f_obs, c=u)
    estimates:
        log p(f_obs | u)
    """

    f_obs = torch.as_tensor(
        f_obs,
        dtype=torch.float32,
        device=flow.device,
    )

    if f_obs.dim() == 0:
        f_obs = f_obs.reshape(1, 1)
    elif f_obs.dim() == 1:
        f_obs = f_obs.reshape(-1, 1)

    U0, U1 = np.meshgrid(u0_grid, u1_grid, indexing="ij")

    u_points = np.stack(
        [U0.ravel(), U1.ravel()],
        axis=1,
    )

    logL_all = []

    for start in range(0, len(u_points), batch_size):
        stop = start + batch_size

        u_batch = torch.tensor(
            u_points[start:stop],
            dtype=torch.float32,
            device=flow.device,
        )

        f_batch = f_obs.repeat(len(u_batch), 1)

        logL = flow.log_prob(
            f_batch,
            c=u_batch,
            nsteps=nsteps,
        )

        logL_all.append(logL.detach().cpu())

    logL = torch.cat(logL_all).numpy()
    logL = logL.reshape(U0.shape)

    logL_max = np.max(logL)

    q = -2.0 * (logL - logL_max)

    ndof = 2
    delta = chi2.ppf(cl, df=ndof)

    accepted = q <= delta

    best_idx = np.unravel_index(np.argmin(q), q.shape)

    return {
        "U0": U0,
        "U1": U1,
        "logL": logL,
        "q": q,
        "accepted": accepted,
        "delta": delta,
        "cl": cl,
        "ndof": ndof,
        "best_u": (U0[best_idx], U1[best_idx]),
        "best_idx": best_idx,
    }


def plot_profile_likelihood_2d(result):
    U0 = result["U0"]
    U1 = result["U1"]
    q = result["q"]
    delta = result["delta"]
    cl = result["cl"]
    best_u = result["best_u"]

    plt.figure(figsize=(7, 6))

    plt.contourf(
        U0,
        U1,
        q,
        levels=40,
    )

    plt.colorbar(label=r"$-2\Delta\log\mathcal{L}$")

    cs = plt.contour(
        U0,
        U1,
        q,
        levels=[delta],
        colors="black",
        linewidths=2,
    )

    plt.clabel(
        cs,
        fmt={delta: f"{int(100 * cl)}% CL"},
    )

    plt.scatter(
        best_u[0],
        best_u[1],
        marker="x",
        s=80,
        color="black",
        label="Best fit",
    )

    plt.xlabel(r"$u_0$")
    plt.ylabel(r"$u_1$")
    plt.legend()
    plt.grid(True)
    plt.show()

class QuantileRegressor(nn.Module):
    def __init__(self, ndim_u, hidden=128, layers=4):
        super().__init__()

        net = [nn.Linear(ndim_u, hidden), nn.LeakyReLU()]

        for _ in range(layers):
            net += [
                nn.Linear(hidden, hidden),
                nn.LeakyReLU(),
            ]

        net += [nn.Linear(hidden, 1)]
        self.net = nn.Sequential(*net)

    def forward(self, u):
        return F.softplus(self.net(u)).squeeze(-1)


def quantile_loss(pred, target, tau):
    diff = target - pred
    return torch.mean(torch.maximum(tau * diff, (tau - 1.0) * diff))


@torch.no_grad()
def posterior_score(flow_post, f, u, nsteps=128, batch_size=2048):
    """
    Computes T(f,u) = - log p_hat(u | f).

    Assumes posterior flow was trained as:
        flow_post.train(u, c=f_u)

    so:
        flow_post.log_prob(u, c=f)
    estimates log p(u | f).
    """

    device = flow_post.device

    u = torch.as_tensor(u, dtype=torch.float32, device=device)
    f = torch.as_tensor(f, dtype=torch.float32, device=device)

    if f.dim() == 0:
        f = f.reshape(1, 1)

    if f.dim() == 1:
        f = f.reshape(-1, 1)

    if len(f) == 1 and len(u) > 1:
        f = f.repeat(len(u), 1)

    scores = []

    for start in range(0, len(u), batch_size):
        stop = start + batch_size

        logp = flow_post.log_prob(
            u[start:stop],
            c=f[start:stop],
            nsteps=nsteps,
        )

        scores.append((-logp).detach().cpu())

    return torch.cat(scores).numpy()


@torch.no_grad()
def make_quantile_training_data(
    flow_post,
    simulator,
    u_calib,
    nsteps_logp=128,
    batch_size=2048,
):
    """
    Calibration data for quantile regression.

    For each u:
        1. simulate f ~ p(f | u)
        2. compute T(f,u) = -log p_hat(u | f)
        3. train qreg(u) to predict the CL quantile of T

    simulator must be a function:
        f = simulator(u)

    where u is a numpy array or torch tensor of shape (B, ndim_u).
    """

    device = flow_post.device

    u_calib = torch.as_tensor(
        u_calib,
        dtype=torch.float32,
        device=device,
    )

    all_u = []
    all_T = []

    for start in trange(0, len(u_calib), batch_size):
        stop = start + batch_size
        u_batch = u_calib[start:stop]

        f_batch = simulator(u_batch)

        f_batch = torch.as_tensor(
            f_batch,
            dtype=torch.float32,
            device=device,
        )

        if f_batch.dim() == 1:
            f_batch = f_batch[:, None]

        T_batch = posterior_score(
            flow_post,
            f=f_batch,
            u=u_batch,
            nsteps=nsteps_logp,
            batch_size=batch_size,
        )

        all_u.append(u_batch.detach().cpu())
        all_T.append(torch.tensor(T_batch))

    return torch.cat(all_u), torch.cat(all_T)


def train_quantile_regressor(
    u_train,
    T_train,
    cl=0.90,
    hidden=128,
    layers=4,
    epochs=200,
    batch_size=512,
    lr=1e-3,
    device=None,
):
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    u_train = torch.as_tensor(u_train, dtype=torch.float32, device=device)
    T_train = torch.as_tensor(T_train, dtype=torch.float32, device=device)

    ndim_u = u_train.shape[1]

    qreg = QuantileRegressor(
        ndim_u=ndim_u,
        hidden=hidden,
        layers=layers,
    ).to(device)

    opt = torch.optim.AdamW(qreg.parameters(), lr=lr)

    n = len(u_train)

    epoch_losses = []

    pbar = trange(epochs)

    for _ in pbar:
        perm = torch.randperm(n, device=device)

        losses = []

        for start in range(0, n, batch_size):
            idx = perm[start:start + batch_size]

            pred = qreg(u_train[idx])

            loss = quantile_loss(
                pred,
                T_train[idx],
                tau=cl,
            )

            opt.zero_grad()
            loss.backward()
            opt.step()

            losses.append(loss.item())

        mean_loss = np.mean(losses)

        epoch_losses.append(mean_loss)

        pbar.set_description(
            f"quantile loss={mean_loss:.4e}"
        )

    return qreg, epoch_losses

@torch.no_grad()
def confidence_set_posterior_score(
    flow_post,
    qreg,
    f_obs,
    u_candidates,
    nsteps_logp=128,
    batch_size=2048,
):
    """
    Accepts u if:

        -log p_hat(u | f_obs) <= qreg(u)
    """

    device = flow_post.device

    u_candidates = torch.as_tensor(
        u_candidates,
        dtype=torch.float32,
        device=device,
    )

    T_obs = posterior_score(
        flow_post,
        f=f_obs,
        u=u_candidates,
        nsteps=nsteps_logp,
        batch_size=batch_size,
    )

    qreg = qreg.to(device).eval()

    Tcrit = qreg(u_candidates).detach().cpu().numpy()
    accepted = T_obs <= Tcrit

    return {
        "u": u_candidates.detach().cpu().numpy(),
        "T_obs": T_obs,
        "Tcrit": Tcrit,
        "accepted": accepted,
    }
