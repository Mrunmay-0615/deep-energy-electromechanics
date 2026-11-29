from __future__ import annotations

from collections.abc import Iterator

import torch
import torch.nn as nn

from dem_electromech.config import GeometryConfig, NetworkConfig


class SineActivation(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sin(x)


def _make_activation(name: str) -> nn.Module:
    if name == "tanh":
        return nn.Tanh()
    if name == "silu":
        return nn.SiLU()
    if name == "gelu":
        return nn.GELU()
    if name == "sin":
        return SineActivation()
    raise ValueError(f"Unknown activation: {name!r}")


class FourierFeatureEncoding(nn.Module):

    def __init__(self, in_dim: int, num_features: int, scale: float = 1.0) -> None:
        super().__init__()
        B = torch.randn(in_dim, num_features) * scale
        self.register_buffer("B", B)

    @property
    def out_dim(self) -> int:
        return 2 * int(self.B.shape[1])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        proj = 2.0 * torch.pi * (x @ self.B)
        return torch.cat([torch.cos(proj), torch.sin(proj)], dim=-1)


class MLP(nn.Module):

    def __init__(
        self,
        in_dim: int,
        hidden_dims: list[int],
        out_dim: int,
        activation: str = "tanh",
        init_std: float = 0.1,
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        prev = in_dim
        for h in hidden_dims:
            lin = nn.Linear(prev, h)
            nn.init.normal_(lin.weight, mean=0.0, std=init_std)
            nn.init.zeros_(lin.bias)
            layers.append(lin)
            layers.append(_make_activation(activation))
            prev = h
        out_layer = nn.Linear(prev, out_dim)
        nn.init.normal_(out_layer.weight, mean=0.0, std=init_std)
        nn.init.zeros_(out_layer.bias)
        layers.append(out_layer)
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class CoupledDEMNet(nn.Module):

    def __init__(
        self,
        net_cfg: NetworkConfig,
        geom_cfg: GeometryConfig,
    ) -> None:
        super().__init__()
        self.net_cfg = net_cfg
        self.architecture = net_cfg.architecture
        self.param_dim = net_cfg.param_dim

        # Coordinate normalization bounds -> map physical coords to [-1, 1]
        if geom_cfg.kind in ("cuboid", "plate_with_hole"):
            lo = [geom_cfg.xmin, geom_cfg.ymin, geom_cfg.zmin]
            hi = [geom_cfg.xmax, geom_cfg.ymax, geom_cfg.zmax]
        elif geom_cfg.kind == "sphere":
            lo = [0.0, 0.0, 0.0]
            hi = [geom_cfg.rmax, geom_cfg.rmax, geom_cfg.rmax]
        elif geom_cfg.kind == "semi_cylinder":
            lo = [0.0, 0.0, geom_cfg.zmin]
            hi = [geom_cfg.rmax, geom_cfg.rmax, geom_cfg.zmax]
        else:
            lo = [-geom_cfg.rmax, -geom_cfg.rmax, geom_cfg.zmin]
            hi = [geom_cfg.rmax, geom_cfg.rmax, geom_cfg.zmax]

        center = [0.5 * (a + b) for a, b in zip(lo, hi, strict=True)]
        half_span = [max(0.5 * (b - a), 1e-8) for a, b in zip(lo, hi, strict=True)]
        self.register_buffer("coord_center", torch.tensor(center, dtype=torch.float32))
        self.register_buffer("coord_half_span", torch.tensor(half_span, dtype=torch.float32))

        raw_in_dim = 3 + self.param_dim
        if net_cfg.use_fourier_features:
            self.encoder: nn.Module | None = FourierFeatureEncoding(
                raw_in_dim, net_cfg.fourier_dim, net_cfg.fourier_scale
            )
            in_dim = self.encoder.out_dim
        else:
            self.encoder = None
            in_dim = raw_in_dim

        if self.architecture == "dual":
            self.net_u = MLP(
                in_dim=in_dim,
                hidden_dims=net_cfg.u_hidden_dims,
                out_dim=3,
                activation=net_cfg.activation,
                init_std=net_cfg.init_std,
            )
            self.net_phi = MLP(
                in_dim=in_dim,
                hidden_dims=net_cfg.phi_hidden_dims,
                out_dim=1,
                activation=net_cfg.activation,
                init_std=net_cfg.init_std,
            )
            self.trunk = None
            self.head_u = None
            self.head_phi = None
        elif self.architecture == "shared":
            self.trunk = MLP(
                in_dim=in_dim,
                hidden_dims=net_cfg.u_hidden_dims[:-1],
                out_dim=net_cfg.u_hidden_dims[-1],
                activation=net_cfg.activation,
                init_std=net_cfg.init_std,
            )
            self.trunk_act = _make_activation(net_cfg.activation)
            h_last = net_cfg.u_hidden_dims[-1]
            self.head_u = nn.Linear(h_last, 3)
            self.head_phi = nn.Linear(h_last, 1)
            nn.init.normal_(self.head_u.weight, mean=0.0, std=net_cfg.init_std)
            nn.init.zeros_(self.head_u.bias)
            nn.init.normal_(self.head_phi.weight, mean=0.0, std=net_cfg.init_std)
            nn.init.zeros_(self.head_phi.bias)
            self.net_u = None
            self.net_phi = None
        else:
            raise ValueError(f"Unknown architecture: {self.architecture!r}")

    def _normalize_inputs(
        self, x: torch.Tensor, params: torch.Tensor | None = None
    ) -> torch.Tensor:
        x_norm = (x - self.coord_center) / self.coord_half_span
        if params is not None:
            if params.ndim == 1:
                params = params.unsqueeze(-1)
            x_norm = torch.cat([x_norm, params], dim=-1)
        if self.encoder is not None:
            return self.encoder(x_norm)
        return x_norm

    def _raw_forward(
        self, x: torch.Tensor, params: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        inp = self._normalize_inputs(x, params)
        if self.architecture == "dual":
            assert self.net_u is not None and self.net_phi is not None
            return self.net_u(inp), self.net_phi(inp)
        assert self.trunk is not None and self.head_u is not None and self.head_phi is not None
        h = self.trunk_act(self.trunk(inp))
        return self.head_u(h), self.head_phi(h)

    def forward(
        self, x: torch.Tensor, params: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        u1, p1 = self._raw_forward(x, params)
        if not self.net_cfg.enforce_y_symmetry:
            return u1, p1
        x_mir = x.clone()
        x_mir[:, 1] = -x_mir[:, 1]
        u2, p2 = self._raw_forward(x_mir, params)
        u_sym = torch.stack(
            [
                0.5 * (u1[:, 0] + u2[:, 0]),
                0.5 * (u1[:, 1] - u2[:, 1]),
                0.5 * (u1[:, 2] + u2[:, 2]),
            ],
            dim=-1,
        )
        return u_sym, 0.5 * (p1 + p2)

    def u_parameters(self) -> Iterator[nn.Parameter]:
        if self.architecture == "dual":
            assert self.net_u is not None
            return self.net_u.parameters()
        assert self.trunk is not None and self.head_u is not None
        return iter(list(self.trunk.parameters()) + list(self.head_u.parameters()))

    def phi_parameters(self) -> Iterator[nn.Parameter]:
        if self.architecture == "dual":
            assert self.net_phi is not None
            return self.net_phi.parameters()
        assert self.head_phi is not None
        return self.head_phi.parameters()


def build_network(
    net_cfg: NetworkConfig,
    geom_cfg: GeometryConfig,
    seed: int | None = None,
) -> CoupledDEMNet:
    if seed is not None:
        torch.manual_seed(seed)
    return CoupledDEMNet(net_cfg=net_cfg, geom_cfg=geom_cfg)
