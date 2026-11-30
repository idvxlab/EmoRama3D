"""Moment and marginal-prevalence metrics, without VAD distribution scores."""
import math
import numpy as np
from .constants import EMOTION_LABELS, VAD_DIMENSIONS
from .data import extract_targets


def validate_prediction(p, tolerance=1e-6):
    if set(p) != {"vad_mean", "vad_variance", "emotion", "auxiliary"}:
        raise ValueError("Prediction must contain only mean, variance, emotion, auxiliary")
    for key, size, lo, hi in (("vad_mean",3,1,7),("vad_variance",3,0,9),("emotion",8,0,1)):
        v = p[key]
        if not isinstance(v, (list,tuple)) or len(v) != size:
            raise ValueError(f"Invalid shape: {key}")
        if any(type(x) not in (int,float) or not math.isfinite(x) or not lo-tolerance <= x <= hi+tolerance for x in v):
            raise ValueError(f"Invalid values: {key}")
    a = p["auxiliary"]
    if type(a) not in (int,float) or not math.isfinite(a) or not -tolerance <= a <= 1+tolerance:
        raise ValueError("Invalid auxiliary")


def tie_weights(values, k):
    values = np.asarray(values, dtype=float)
    boundary = np.sort(values)[-k]
    above = values > boundary
    tied = values == boundary
    return above.astype(float)+tied*(k-above.sum())/tied.sum()


def ranking_scores(pred, target):
    pred = np.asarray(pred); target = np.asarray(target)
    top1 = np.isclose(target, target.max(), rtol=0, atol=1e-12)
    top3 = target >= np.sort(target)[-3]-1e-12
    overlap = min(3., float(tie_weights(pred,3) @ top3))
    return {"top1_accuracy": min(1., float(tie_weights(pred,1) @ top1)),
            "top3_recall": overlap/float(top3.sum()), "hit_at_3": overlap/3}


def _dimensions(values, names):
    finite = [float(v) for v in values if np.isfinite(v)]
    result = {k:float(v) if np.isfinite(v) else None for k,v in zip(names,values)}
    # Undefined R2 stays undefined, never silently replaced by 0 or 1.
    result["macro"] = float(np.mean(finite)) if len(finite) == len(names) else None
    return result


def compute_metrics(predictions, records):
    if not predictions or len(predictions) != len(records):
        raise ValueError("Metrics require matched nonempty predictions and ground truth")
    for p in predictions:
        validate_prediction(p)
    targets = [extract_targets(r) for r in records]
    p = {k:np.asarray([r[k] for r in predictions], dtype=float) for k in predictions[0]}
    t = {k:np.asarray([r[k] for r in targets], dtype=float) for k in targets[0]}
    err = p["vad_mean"]-t["vad_mean"]
    sst = ((t["vad_mean"]-t["vad_mean"].mean(0))**2).sum(0)
    r2 = np.full(3, np.nan)
    np.divide((err**2).sum(0),sst,out=r2,where=sst>0)
    result = {"n":len(records),
        "vad_mean_mae": _dimensions(np.abs(err).mean(0), VAD_DIMENSIONS),
        "vad_mean_r2": _dimensions(1-r2, VAD_DIMENSIONS),
        "vad_variance_mae": _dimensions(np.abs(p["vad_variance"]-t["vad_variance"]).mean(0), VAD_DIMENSIONS),
        "emotion_mae": _dimensions(np.abs(p["emotion"]-t["emotion"]).mean(0), EMOTION_LABELS),
        "emotion_brier": _dimensions(((p["emotion"]-t["emotion"])**2).mean(0), EMOTION_LABELS),
        "auxiliary_mae": float(np.abs(p["auxiliary"]-t["auxiliary"]).mean()),
        "auxiliary_brier": float(((p["auxiliary"]-t["auxiliary"])**2).mean()),
    }
    ranks = [ranking_scores([*a["emotion"],a["auxiliary"]],[*b["emotion"],b["auxiliary"]])
             for a,b in zip(predictions,targets)]
    result.update({f"emotion9_{k}":float(np.mean([r[k] for r in ranks])) for k in ranks[0]})
    target9=np.column_stack((t['emotion'],t['auxiliary']))
    prediction9=np.column_stack((p['emotion'],p['auxiliary']))
    result['emotion9_mae']=float(np.abs(target9-prediction9).mean())
    # KL(Bernoulli(target) || Bernoulli(prediction)); natural logarithms.
    # Clipping predictions makes exact zero/one zero-shot outputs finite.
    q=np.clip(prediction9,1e-6,1-1e-6)
    terms=np.zeros_like(target9)
    positive=target9>0; negative=target9<1
    terms[positive]+=target9[positive]*np.log(target9[positive]/q[positive])
    terms[negative]+=(1-target9[negative])*np.log((1-target9[negative])/(1-q[negative]))
    result['emotion9_bernoulli_kl']=float(terms.mean())
    return result


def selection_score(metrics):
    # Fixed across all arms: auxiliary objectives never change model-selection criterion.
    return (metrics["vad_mean_mae"]["macro"]/6 + metrics["vad_variance_mae"]["macro"]/9
            + metrics["emotion_mae"]["macro"] + metrics["auxiliary_mae"])/4


def flatten(metrics):
    result={}
    for key,value in metrics.items():
        if isinstance(value,dict):
            result.update({f"{key}/{name}":v for name,v in value.items()})
        elif key != "n":
            result[key]=value
    return result
