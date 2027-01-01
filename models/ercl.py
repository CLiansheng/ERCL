import torch.nn as nn

from models.encoder import MultiViewEncoder
from models.decoder import MultiViewDecoder
from models.fusion import RAPF
from models.evidence import DDEL


class ERCL(nn.Module):
    """通用不完整多视图半监督分类模型。"""

    def __init__(self, cfg):

        super().__init__()

        self.num_views = cfg.num_views
        self.num_classes = cfg.num_classes
        self.latent_dim = cfg.latent_dim

        # 多视图变分编码器
        self.encoder = MultiViewEncoder(
            input_dims=cfg.input_dims,
            hidden_dim=cfg.encoder_hidden_dim or cfg.hidden_dim,
            latent_dim=cfg.latent_dim,
            dropout=cfg.dropout if cfg.encoder_dropout is None else cfg.encoder_dropout,
            activation=cfg.encoder_activation,
            output_dropout=cfg.output_dropout,
            logvar_bounds=cfg.logvar_bounds,
            depth=cfg.encoder_depth
        )

        # 多视图专属解码器
        self.decoder = MultiViewDecoder(
            input_dims=cfg.input_dims,
            hidden_dim=cfg.decoder_hidden_dim if cfg.decoder_hidden_dim is not None else cfg.hidden_dim,
            latent_dim=cfg.latent_dim,
            dropout=cfg.dropout if cfg.decoder_dropout is None else cfg.decoder_dropout,
            activation=cfg.decoder_activation,
            layer_norm=cfg.decoder_layer_norm,
            depth=cfg.decoder_depth
        )

        # RAPF 自适应概率融合
        self.fusion = RAPF(
            num_views=cfg.num_views,
            latent_dim=cfg.latent_dim,
            hidden_dim=(
                cfg.rapf_hidden_dim
                if cfg.rapf_hidden_dim is not None
                else cfg.hidden_dim
            ),
            eps=cfg.eps,
            depth=cfg.rapf_depth,
            activation=cfg.rapf_activation,
            layer_norm=cfg.rapf_layer_norm,
            weight_mode=cfg.rapf_weight_mode,
            variance_prior=cfg.rapf_variance_prior
        )

        # DDEL 证据分类网络
        self.evidence = DDEL(
            latent_dim=cfg.latent_dim,
            num_views=cfg.num_views,
            num_classes=cfg.num_classes,
            hidden_dim=cfg.hidden_dim,
            direction_hidden_dim=cfg.ddel_direction_hidden_dim,
            strength_hidden_dim=cfg.ddel_strength_hidden_dim,
            direction_depth=cfg.ddel_direction_depth,
            strength_depth=cfg.ddel_strength_depth,
            activation=cfg.ddel_activation,
            layer_norm=cfg.ddel_layer_norm,
            use_disagreement=cfg.ddel_disagreement
        )

    def encode(self, views, view_mask, sample=None):
        """对各可见视图进行变分编码。"""

        # 默认训练时采样，评估时不采样
        if sample is None:
            sample = self.training

        return self.encoder(
            views,
            view_mask.bool(),
            sample=sample
        )

    def predict_from_stats(self, mu, logvar, view_mask):
        """根据高斯分布参数进行融合和证据分类。"""

        # RAPF 概率融合
        fused = self.fusion(
            mu,
            logvar,
            view_mask
        )

        # DDEL 证据分类
        disagreement = None

        if self.evidence.use_disagreement:
            mask = view_mask.bool().unsqueeze(-1)
            weights = fused["weights"]

            if weights.ndim == 2:
                weights = weights.unsqueeze(-1)

            difference = (
                mu - fused["mu"].unsqueeze(1)
            ).masked_fill(~mask, 0)

            # 各维度的视图间分歧方差
            between = (
                weights * difference.square()
            ).sum(dim=1)

            # 分歧占总方差的比例，再对潜在维度取平均
            disagreement = (
                between / (fused["var"] + self.fusion.eps)
            ).clamp(0, 1).mean(dim=-1, keepdim=True)

        evidence = self.evidence(
            fused["mu"],
            fused["logvar"],
            fused["view_mask"],
            disagreement=disagreement
        )

        return {
            "fusion": fused,
            "evidence": evidence
        }

    def forward(self, views, view_mask, sample=None):
        """执行模型主干前向传播。"""

        # 第一步：各视图独立编码
        stats = self.encode(
            views,
            view_mask,
            sample=sample
        )

        # 第二步、第三步：融合与证据分类
        output = self.predict_from_stats(
            stats["mu"],
            stats["logvar"],
            view_mask
        )

        # 统一返回各模块输出
        return {
            "stats": stats,
            "fusion": output["fusion"],
            "evidence": output["evidence"]
        }