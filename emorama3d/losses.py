"""Four primary losses and two optional training-only supervision signals."""
import torch
import torch.nn.functional as F


def stack_targets(items, device):
    return {k:torch.tensor([x.targets[k] for x in items], dtype=torch.float32, device=device)
            for k in items[0].targets}


def top3_rank_loss(logits, prevalence):
    boundary = prevalence.topk(3, dim=-1).values[:, -1:]
    positive = prevalence >= boundary  # All third-place ties belong to T.
    pairs = positive.unsqueeze(2) & (~positive).unsqueeze(1)
    costs = F.softplus(logits.float().unsqueeze(1)-logits.float().unsqueeze(2))
    # Average pairs within each sample, then samples. All-tied samples contribute zero.
    return ((costs*pairs).sum((1,2))/pairs.sum((1,2)).clamp_min(1)).mean()


def affect_loss(outputs, targets, weights):
    zero = outputs["vad_mean"].sum()*0
    parts = {
        "mean": ((outputs["vad_mean"]-targets["vad_mean"])/6).square().mean(),
        "variance": ((outputs["vad_variance"]-targets["vad_variance"])/9).square().mean(),
        "emotion": F.binary_cross_entropy_with_logits(outputs["emotion_logits"].float(), targets["emotion"]),
        "auxiliary": F.binary_cross_entropy_with_logits(outputs["auxiliary_logits"].float(), targets["auxiliary"]),
        "dist": zero, "top3": zero,
    }
    if weights["dist"] > 0:
        parts["dist"] = -(targets["pmf_raw"]*outputs["vad_logits"].float().log_softmax(-1)).sum(-1).mean()
    if weights["top3"] > 0:
        logits = torch.cat([outputs["emotion_logits"], outputs["auxiliary_logits"].unsqueeze(-1)], -1)
        target = torch.cat([targets["emotion"], targets["auxiliary"].unsqueeze(-1)], -1)
        parts["top3"] = top3_rank_loss(logits, target)
    total = sum(parts[k]*weights[k] for k in parts)
    log = {"total": total.detach().item()}
    for k, v in parts.items():
        log[k] = v.detach().item()
        log[f"weight_{k}"] = weights[k]
        log[f"weighted_{k}"] = log[k]*weights[k]
    return total, log
