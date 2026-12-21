"""Compact forecast backbones for the ETTh1 SensorFault-Bench comparison."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from models.base_module import BaseLitModule
from models.components.attention import AttentionLayer, FullAttention
from models.components.embedding import PositionalEmbedding
from models.components.encoder_decoder import ConvLayer, DecoderLayer, Encoder, EncoderLayer


class _Forecaster(BaseLitModule):
    """Use the same input-window normalization and loss as benchmark PatchTST."""

    def __init__(self, loss="MSE", **kwargs):
        super().__init__(**kwargs)
        self.model_architecture = type(self).__name__
        self.loss_fn = self._build_loss_fn(loss)

    def _shared_step(self, x, y):
        mean = x.mean(dim=1, keepdim=True).detach()
        centered = x - mean
        scale = (centered.var(dim=1, keepdim=True, unbiased=False) + 1e-5).sqrt().detach()
        pred = self.project_targets(self.forecast(centered / scale) * scale + mean)
        return {"pred": pred, "target": y, "loss": None if y is None else self.loss_fn(pred, y).mean()}


class _ProbSparse(nn.Module):
    """Score sampled keys, then attend to all keys for the top queries."""

    def __init__(self, causal, factor, dropout):
        super().__init__()
        self.causal = causal
        self.factor = factor
        self.dropout = nn.Dropout(dropout)

    def forward(self, queries, keys, values, attn_mask, tau=None, delta=None, prev=None):
        q, k, v = (item.transpose(1, 2) for item in (queries, keys, values))
        length = q.size(2)
        count = min(length, max(1, self.factor * math.ceil(math.log(length))))
        # Fix the sampled positions across clean and faulty forwards to pair the scores.
        rng = torch.Generator(device="cpu").manual_seed(length)
        sampled = torch.randint(length, (length, count), generator=rng).to(q.device)
        sampled_scores = (q.unsqueeze(-2) * k[:, :, sampled, :]).sum(dim=-1)
        positions = (sampled_scores.amax(-1) - sampled_scores.mean(-1)).topk(count).indices
        index = positions.unsqueeze(-1).expand(-1, -1, -1, q.size(-1))
        scores = q.gather(2, index) @ k.transpose(-2, -1) / math.sqrt(q.size(-1))
        if self.causal:
            future = torch.arange(length, device=q.device) > positions.unsqueeze(-1)
            scores = scores.masked_fill(future, -torch.inf)
            context = v.cumsum(dim=2)
        else:
            context = v.mean(dim=2, keepdim=True).expand_as(v)
        attended = self.dropout(scores.softmax(dim=-1)) @ v
        context = context.scatter(2, index, attended)
        return context.transpose(1, 2).contiguous(), None


class Informer(_Forecaster):
    """ProbSparse encoder and decoder, convolutional distilling, and one-pass output."""

    def __init__(self, d_model, d_ff, n_heads, dropout, label_len, factor, level_skip=0, **kwargs):
        super().__init__(**kwargs)
        self.label_len = label_len
        self.level_skip = level_skip
        self.encoder_embed = nn.Linear(self.d_input_features, d_model)
        self.decoder_embed = nn.Linear(self.d_input_features, d_model)
        self.position = PositionalEmbedding(d_model)
        self.dropout = nn.Dropout(dropout)

        def sparse(causal):
            return AttentionLayer(_ProbSparse(causal, factor, dropout), d_model, n_heads)

        self.encoder = Encoder(
            [EncoderLayer(sparse(False), d_model, d_ff, dropout, "gelu") for _ in range(2)],
            conv_layers=[ConvLayer(d_model)], norm_layer=nn.LayerNorm(d_model),
        )
        cross = AttentionLayer(FullAttention(False, attention_dropout=dropout), d_model, n_heads)
        self.decoder = DecoderLayer(sparse(True), cross, d_model, d_ff, dropout, "gelu")
        self.output = nn.Linear(d_model, self.d_input_features)
        if self.level_skip:
            nn.init.zeros_(self.output.weight)
            nn.init.zeros_(self.output.bias)

    def forecast(self, x):
        enc = self.dropout(self.encoder_embed(x) + self.position(x))
        memory, _ = self.encoder(enc)
        padding = x.new_zeros(x.size(0), self.d_seq_out, x.size(-1))
        dec = torch.cat((x[:, -self.label_len :], padding), dim=1)
        dec = self.dropout(self.decoder_embed(dec) + self.position(dec))
        forecast = self.output(self.decoder(dec, memory))[:, -self.d_seq_out :]
        if self.level_skip:
            forecast = forecast + x[:, -self.level_skip :].mean(dim=1, keepdim=True)
        return forecast


class _AutoCorrelation(nn.Module):
    """Use cross-correlation to select and aggregate circular delays."""

    def __init__(self, factor, dropout):
        super().__init__()
        self.factor = factor
        self.dropout = nn.Dropout(dropout)

    def forward(self, queries, keys, values, attn_mask, tau=None, delta=None, prev=None):
        length = queries.size(1)
        if keys.size(1) < length:
            pad = (0, 0, 0, 0, 0, length - keys.size(1))
            keys, values = F.pad(keys, pad), F.pad(values, pad)
        keys, values = keys[:, :length], values[:, :length]
        # PyTorch 2.6 MPS does not reliably support the complex FFT operations.
        fft_device = torch.device("cpu") if queries.device.type == "mps" else queries.device
        q_fft = torch.fft.rfft(queries.to(fft_device), dim=1)
        k_fft = torch.fft.rfft(keys.to(fft_device), dim=1)
        correlation = torch.fft.irfft(q_fft * k_fft.conj(), n=length, dim=1)
        correlation = correlation.mean(dim=(2, 3)).to(queries.device)
        count = min(length, max(1, int(self.factor * math.log(length))))
        scores, delays = correlation.topk(count, dim=1)
        weights = self.dropout(scores.softmax(dim=1))
        positions = torch.arange(length, device=queries.device)
        index = (positions[None, None, :] + delays[:, :, None]) % length
        delayed = values.gather(
            1, index.flatten(1)[:, :, None, None].expand(-1, -1, values.size(2), values.size(3)),
        ).unflatten(1, (count, length))
        return (delayed * weights[:, :, None, None, None]).sum(dim=1).contiguous(), None


def _decompose(x, kernel_size):
    pad = kernel_size // 2
    padded = F.pad(x.transpose(1, 2), (pad, pad), mode="replicate")
    trend = F.avg_pool1d(padded, kernel_size, stride=1).transpose(1, 2)
    return x - trend, trend


def _feed_forward(width, hidden, dropout):
    return nn.Sequential(nn.Linear(width, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, width))


class _AutoformerBlock(nn.Module):
    def __init__(self, width, hidden, heads, factor, dropout, kernel_size, decoder=False):
        super().__init__()
        self.kernel_size = kernel_size
        self.self_correlation = AttentionLayer(_AutoCorrelation(factor, dropout), width, heads)
        self.cross_correlation = (
            AttentionLayer(_AutoCorrelation(factor, dropout), width, heads) if decoder else None
        )
        self.feed_forward = _feed_forward(width, hidden, dropout)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, memory=None):
        seasonal, trend = _decompose(
            x + self.dropout(self.self_correlation(x, x, x, None)[0]), self.kernel_size
        )
        if self.cross_correlation is not None:
            cross = self.cross_correlation(seasonal, memory, memory, None)[0]
            seasonal, cross_trend = _decompose(seasonal + self.dropout(cross), self.kernel_size)
            trend = trend + cross_trend
        seasonal, ff_trend = _decompose(
            seasonal + self.dropout(self.feed_forward(seasonal)), self.kernel_size
        )
        return seasonal, trend + ff_trend


class Autoformer(_Forecaster):
    """Progressive moving-average decomposition, delay aggregation, and trend decoder."""

    def __init__(self, d_model, d_ff, n_heads, dropout, label_len, factor, moving_avg, **kwargs):
        super().__init__(**kwargs)
        self.label_len = label_len
        self.moving_avg = moving_avg
        channels = self.d_input_features
        self.encoder_embed = nn.Linear(channels, d_model)
        self.decoder_embed = nn.Linear(channels, d_model)
        block_args = (d_model, d_ff, n_heads, factor, dropout, moving_avg)
        self.encoder = nn.ModuleList(_AutoformerBlock(*block_args) for _ in range(2))
        self.decoder = _AutoformerBlock(*block_args, decoder=True)
        self.encoder_norm = nn.LayerNorm(d_model)
        self.decoder_norm = nn.LayerNorm(d_model)
        self.seasonal_head = nn.Linear(d_model, channels)
        self.trend_head = nn.Conv1d(d_model, channels, kernel_size=3, padding=1, padding_mode="circular")

    def forecast(self, x):
        seasonal, trend = _decompose(x, self.moving_avg)
        enc = self.encoder_embed(x)
        for block in self.encoder:
            enc, _ = block(enc)
        enc = self.encoder_norm(enc)
        zeros = x.new_zeros(x.size(0), self.d_seq_out, x.size(-1))
        seasonal = torch.cat((seasonal[:, -self.label_len :], zeros), dim=1)
        trend_start = x.mean(dim=1, keepdim=True).expand(-1, self.d_seq_out, -1)
        trend = torch.cat((trend[:, -self.label_len :], trend_start), dim=1)
        season, residual_trend = self.decoder(self.decoder_embed(seasonal), enc)
        trend = trend + self.trend_head(residual_trend.transpose(1, 2)).transpose(1, 2)
        return (trend + self.seasonal_head(self.decoder_norm(season)))[:, -self.d_seq_out :]


class iTransformer(_Forecaster):
    """Each sensor history is one variate token; attention operates across sensors."""

    def __init__(self, d_model, d_ff, n_heads, dropout, **kwargs):
        super().__init__(**kwargs)
        self.embed = nn.Sequential(nn.Linear(self.d_seq_in, d_model), nn.Dropout(dropout))
        self.encoder = Encoder(
            [
                EncoderLayer(
                    AttentionLayer(FullAttention(False, attention_dropout=dropout), d_model, n_heads),
                    d_model, d_ff, dropout, "gelu",
                )
                for _ in range(2)
            ],
            norm_layer=nn.LayerNorm(d_model),
        )
        self.head = nn.Linear(d_model, self.d_seq_out)

    def forecast(self, x):
        tokens, _ = self.encoder(self.embed(x.transpose(1, 2)))
        return self.head(tokens).transpose(1, 2)


class _GATBlock(nn.Module):
    def __init__(self, width, hidden, heads, dropout):
        super().__init__()
        self.heads = heads
        self.project = nn.Linear(width, width, bias=False)
        self.source = nn.Parameter(torch.empty(heads, width // heads))
        self.dest = nn.Parameter(torch.empty_like(self.source))
        nn.init.xavier_uniform_(self.source)
        nn.init.xavier_uniform_(self.dest)
        self.attention_norm = nn.LayerNorm(width)
        self.ff_norm = nn.LayerNorm(width)
        self.ff = _feed_forward(width, hidden, dropout)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, adjacency):
        values = self.project(x).unflatten(-1, (self.heads, -1)).transpose(1, 2)
        source = (values * self.source[None, :, None]).sum(dim=-1)
        dest = (values * self.dest[None, :, None]).sum(dim=-1)
        logits = F.leaky_relu(source.unsqueeze(-1) + dest.unsqueeze(-2), negative_slope=0.2)
        attention = self.dropout(logits.masked_fill(~adjacency, -torch.inf).softmax(dim=-1))
        messages = (attention @ values).transpose(1, 2).flatten(start_dim=-2)
        x = self.attention_norm(x + self.dropout(F.elu(messages)))
        return self.ff_norm(x + self.dropout(self.ff(x)))


class GAT(_Forecaster):
    """Forecast from a fully connected sensor graph with additive graph attention."""

    def __init__(self, d_model, d_ff, n_heads, dropout, **kwargs):
        super().__init__(**kwargs)
        self.embed = nn.Linear(self.d_seq_in, d_model)
        self.blocks = nn.ModuleList(_GATBlock(d_model, d_ff, n_heads, dropout) for _ in range(2))
        self.head = nn.Linear(d_model, self.d_seq_out)
        self.register_buffer(
            "adjacency", torch.ones(self.d_input_features, self.d_input_features, dtype=torch.bool),
            persistent=False,
        )

    def forecast(self, x):
        nodes = self.embed(x.transpose(1, 2))
        for block in self.blocks:
            nodes = block(nodes, self.adjacency)
        return self.head(nodes).transpose(1, 2)
