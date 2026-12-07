"""Time-token, frequency-token and gated dual-branch motion predictors."""
import math

import torch
from torch import nn

from data import HISTORY, HORIZON, JOINTS


def dct_basis(length, count):
    """Rows are the first count orthonormal DCT-II basis vectors."""
    index = torch.arange(length, dtype=torch.float64) + .5
    frequency = torch.arange(count, dtype=torch.float64)[:, None]
    basis = (math.pi / length * frequency * index).cos() * math.sqrt(2 / length)
    basis[0] /= math.sqrt(2)
    return basis.float()


class TokenEncoder(nn.Module):
    """Projection and a learned token index, followed by self-attention."""

    def __init__(self, length, channels, width, convolution=False):
        super().__init__()
        self.project = nn.Linear(channels, width)
        self.local = nn.Conv1d(width, width, 3, padding=1) if convolution else None
        self.position = nn.Parameter(torch.randn(length, width) * .02)
        self.block = nn.TransformerEncoderLayer(
            width, 4, width * 2, dropout=.05, batch_first=True, activation="gelu")

    def forward(self, values):
        tokens = self.project(values)
        if self.local is not None:
            tokens = tokens + self.local(tokens.transpose(1, 2)).transpose(1, 2)
        return self.block(tokens + self.position)


class MotionModel(nn.Module):
    """Forecast all future joint positions in one pass, relative to last pose."""

    def __init__(self, kind, k=8, width=32):
        super().__init__()
        self.kind = kind
        self.k = k
        self.joints = len(JOINTS)
        self.is_fusion = kind in ("ATFML", "Fixed fusion")
        if kind != "DCT":
            self.temporal = TokenEncoder(HISTORY, 3 * self.joints, width, self.is_fusion)
        if kind != "Time":
            self.spectral = TokenEncoder(k, self.joints, width)
            self.register_buffer("history_basis", dct_basis(HISTORY, k))
            self.register_buffer("future_basis", dct_basis(HORIZON, k))
            self.coefficient_head = nn.Linear(width, k * self.joints)
        if kind != "DCT":
            self.time_head = nn.Linear(width, HORIZON * self.joints)
        if self.is_fusion:
            self.frequency_score = nn.Linear(width, 1, bias=False)
            self.frequency_query = nn.Linear(width, width)
            self.gate = nn.Sequential(nn.Linear(2 * width, width), nn.GELU(), nn.Linear(width, HORIZON))

    def forward(self, x, diagnostics=False):
        anchor = x[:, -1:]
        centered = x - anchor
        time_weight = spectral_weight = None
        if self.kind != "DCT":
            # Backward differences depend only on observed frames.
            velocity = torch.diff(x, dim=1, prepend=x[:, :1])
            acceleration = torch.diff(velocity, dim=1, prepend=velocity[:, :1])
            features = torch.cat((centered, velocity * 4, acceleration * 8), dim=-1)
            time_context = self.temporal(features)[:, -1]
        if self.kind != "Time":
            tokens = self.spectral(self.history_basis @ centered)
            if self.kind == "ATFML":
                query = self.frequency_query(time_context)[:, None]
                score = self.frequency_score(torch.tanh(tokens + query)).squeeze(-1)
                spectral_weight = score.softmax(dim=1)
                frequency_context = (tokens * spectral_weight[..., None]).sum(dim=1)
            else:
                frequency_context = tokens.mean(dim=1)
        if self.is_fusion:
            if self.kind == "ATFML":
                time_weight = self.gate(torch.cat((time_context, frequency_context), dim=-1)).sigmoid()
            else:
                time_weight = x.new_full((len(x), HORIZON), .5)
            # Blend a step-wise temporal forecast and a smooth IDCT forecast.
            temporal = self.time_head(time_context).reshape(-1, HORIZON, self.joints)
            coefficients = self.coefficient_head(frequency_context).reshape(-1, self.k, self.joints)
            spectral = self.future_basis.T @ coefficients
            delta = spectral + time_weight[..., None] * (temporal - spectral)
        elif self.kind == "DCT":
            coefficients = self.coefficient_head(frequency_context).reshape(-1, self.k, self.joints)
            delta = self.future_basis.T @ coefficients
        else:
            delta = self.time_head(time_context).reshape(-1, HORIZON, self.joints)
        prediction = anchor + delta
        if diagnostics:
            return prediction, time_weight, spectral_weight
        return prediction

