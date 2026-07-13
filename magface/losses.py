"""MagFace loss: ArcFace-style classification with a magnitude-aware margin
m(a_i) and a magnitude regularizer g(a_i), following Meng et al., 2021
(Sections 3.2 and Appendix B.2).

    m(a_i) = l_margin + (u_margin - l_margin) / (u_a - l_a) * (a_i - l_a)
    g(a_i) = 1 / a_i + a_i / u_a^2

Both depend only on the sample's own embedding norm a_i = ||f_i||, clamped to
[l_a, u_a] as required by the paper's convexity proofs.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class MagLinear(nn.Module):
    """Produces magnitude-aware angular-margin logits plus the raw magnitude.

    Unlike a plain ArcFace head, the margin applied to the ground-truth logit
    is not a fixed constant -- it grows with the sample's own embedding norm,
    so "large magnitude" and "confidently close to the class center" become
    the same thing during optimization.
    """

    def __init__(
        self,
        in_features,
        out_features,
        scale=64.0,
        l_a=10.0,
        u_a=110.0,
        l_margin=0.4,
        u_margin=0.8,
        easy_margin=False,
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.scale = scale
        self.l_a = l_a
        self.u_a = u_a
        self.l_margin = l_margin
        self.u_margin = u_margin
        self.easy_margin = easy_margin

        self.weight = nn.Parameter(torch.Tensor(out_features, in_features))
        nn.init.xavier_uniform_(self.weight)

    def margin(self, a):
        return (self.u_margin - self.l_margin) / (self.u_a - self.l_a) * (a - self.l_a) + self.l_margin

    def forward(self, embeddings, labels):
        a = torch.norm(embeddings, dim=1, keepdim=True).clamp(self.l_a, self.u_a)
        x_norm = embeddings / (torch.norm(embeddings, dim=1, keepdim=True) + 1e-8)
        w_norm = F.normalize(self.weight, dim=1)

        cos_theta = torch.mm(x_norm, w_norm.t()).clamp(-1 + 1e-7, 1 - 1e-7)

        ada_margin = self.margin(a)
        cos_m = torch.cos(ada_margin)
        sin_m = torch.sin(ada_margin)

        sin_theta = torch.sqrt(1.0 - cos_theta ** 2)
        cos_theta_m = cos_theta * cos_m - sin_theta * sin_m  # cos(theta + m)

        if self.easy_margin:
            cos_theta_m = torch.where(cos_theta > 0, cos_theta_m, cos_theta)
        else:
            # keep the margin monotonic decreasing past pi - m, standard ArcFace trick
            threshold = torch.cos(math.pi - ada_margin)
            mm = torch.sin(math.pi - ada_margin) * ada_margin
            cos_theta_m = torch.where(cos_theta > threshold, cos_theta_m, cos_theta - mm)

        one_hot = torch.zeros_like(cos_theta)
        one_hot.scatter_(1, labels.view(-1, 1).long(), 1.0)

        logits = one_hot * cos_theta_m + (1.0 - one_hot) * cos_theta
        logits = logits * self.scale
        return logits, a


class MagLoss(nn.Module):
    """Cross-entropy over MagLinear logits plus the magnitude regularizer g(a_i)."""

    def __init__(self, l_a=10.0, u_a=110.0, lambda_g=35.0):
        super().__init__()
        self.l_a = l_a
        self.u_a = u_a
        self.lambda_g = lambda_g

    def g(self, a):
        return 1.0 / a + a / (self.u_a ** 2)

    def forward(self, logits, labels, a):
        ce = F.cross_entropy(logits, labels)
        reg = self.g(a).mean()
        loss = ce + self.lambda_g * reg
        return loss, ce.detach(), reg.detach()
