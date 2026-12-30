"""Small public-data educational feature-selection benchmark.
Usage: python repro/feature_selection_benchmark.py
Dependencies: numpy, scikit-learn. No private research data.
"""
from pathlib import Path
from itertools import combinations
import json
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.feature_selection import f_classif, mutual_info_classif, RFE
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score, accuracy_score, balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SEED, K, POP, STEPS = 42, 7, 8, 8
d = load_breast_cancer()
X, y = d.data, (d.target == 0).astype(int)  # malignant is positive
p = X.shape[1]
methods = ["All features", "ANOVA", "Mutual information", "L1 ranking", "RFE", "GA", "PSO", "ACO"]
preds = {m: np.zeros(len(y)) for m in methods}
folds = {m: [] for m in methods}
selected = {m: [] for m in methods}
trace = {m: [] for m in ("GA", "PSO", "ACO")}

def estimator():
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, solver="liblinear"))

def topk(values):
    return tuple(sorted(np.argsort(-values, kind="stable")[:K].tolist()))

def wrapper(m, xt, yt, fold):
    rng = np.random.default_rng(SEED + fold * 100 + methods.index(m))
    inner = list(StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED+fold).split(xt, yt))
    cache = {}
    def score(sub):
        sub = tuple(sorted(sub))
        if sub not in cache:
            cache[sub] = float(cross_val_score(estimator(), xt[:, sub], yt, cv=inner, scoring="roc_auc").mean())
        return cache[sub]
    def fresh():
        return tuple(sorted(rng.choice(p, K, replace=False).tolist()))
    def mutate(sub):
        sub = set(sub); sub.remove(int(rng.choice(sorted(sub))))
        sub.add(int(rng.choice(sorted(set(range(p))-sub))))
        return tuple(sorted(sub))
    best, best_score = None, -1
    history = []
    def evaluate(pop):
        nonlocal best, best_score
        fitness = np.array([score(s) for s in pop])
        i = int(np.argmax(fitness))
        if fitness[i] > best_score:
            best, best_score = pop[i], float(fitness[i])
        history.append(best_score)
        return fitness
    if m == "GA":
        pop = [fresh() for _ in range(POP)]
        for t in range(STEPS):
            fit = evaluate(pop)
            if t == STEPS - 1: break
            def parent():
                inds = rng.choice(POP, 3, replace=False)
                return pop[int(inds[np.argmax(fit[inds])])]
            children = [best]
            while len(children) < POP:
                pool = sorted(set(parent()) | set(parent()))
                sub = tuple(sorted(rng.choice(pool, K, replace=False).tolist()))
                if rng.random() < .4: sub = mutate(sub)
                children.append(sub)
            pop = children
    elif m == "PSO":
        # Continuous random-key PSO: top K positions define the subset.
        pos = rng.normal(size=(POP, p)); vel = np.zeros_like(pos)
        personal = pos.copy(); pf = np.full(POP, -1.)
        global_pos = pos[0].copy()
        for t in range(STEPS):
            pop = [topk(row) for row in pos]
            oldbest = best_score
            fit = evaluate(pop)
            improve = fit > pf
            personal[improve], pf[improve] = pos[improve], fit[improve]
            if best_score > oldbest: global_pos = pos[int(np.argmax(fit))].copy()
            vel = .65*vel + 1.4*rng.random(pos.shape)*(personal-pos) + 1.4*rng.random(pos.shape)*(global_pos-pos)
            pos += vel
    else:
        pheromone = np.ones(p)
        for t in range(STEPS):
            pop = [tuple(sorted(rng.choice(p, K, replace=False, p=pheromone/pheromone.sum()).tolist())) for _ in range(POP)]
            fit = evaluate(pop)
            pheromone *= .75
            for i in np.argsort(fit)[-3:]:
                pheromone[list(pop[i])] += float(fit[i])
            pheromone = np.maximum(pheromone, .05)
    return best, history, len(cache)

outer = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
for f, (train, test) in enumerate(outer.split(X,y), 1):
    xt, xv, yt, yv = X[train], X[test], y[train], y[test]
    sx = StandardScaler().fit_transform(xt)
    l1 = LogisticRegression(l1_ratio=1.0, C=.1, solver="liblinear", max_iter=2000, random_state=SEED).fit(sx,yt)
    rfe = RFE(LogisticRegression(max_iter=2000, solver="liblinear"), n_features_to_select=K, step=1).fit(sx,yt)
    choices = {"All features":tuple(range(p)), "ANOVA":topk(f_classif(xt,yt)[0]),
               "Mutual information":topk(mutual_info_classif(xt,yt,random_state=SEED)),
               "L1 ranking":topk(np.abs(l1.coef_[0])), "RFE":tuple(np.flatnonzero(rfe.support_))}
    for m in trace:
        choices[m], h, n = wrapper(m,xt,yt,f)
        trace[m].append({"inner_auc":h,"unique_subsets":n})
    for m in methods:
        sub=choices[m]
        fit=estimator().fit(xt[:,sub],yt)
        pr=fit.predict_proba(xv[:,sub])[:,1]
        preds[m][test]=pr
        selected[m].append(list(map(int,sub)))
        folds[m].append(float(roc_auc_score(yv,pr)))
    print("Completed outer fold", f, flush=True)

rows=[]
for m in methods:
    pr=preds[m]; ss=[set(x) for x in selected[m]]
    rows.append({"method":m,"features":p if m=="All features" else K,
                 "roc_auc":float(roc_auc_score(y,pr)),
                 "average_precision":float(average_precision_score(y,pr)),
                 "accuracy":float(accuracy_score(y,pr>=.5)),
                 "balanced_accuracy":float(balanced_accuracy_score(y,pr>=.5)),
                 "mean_fold_auc":float(np.mean(folds[m])),
                 "sd_fold_auc":float(np.std(folds[m],ddof=1)),
                 "mean_pairwise_jaccard":None if m=="All features" else float(np.mean([len(a&b)/len(a|b) for a,b in combinations(ss,2)])),
                 "fold_auc":folds[m], "selected_by_fold":selected[m]})
out={"dataset":"Wisconsin Diagnostic Breast Cancer","n":len(y),"features":[str(x) for x in d.feature_names],
     "positive_class":"malignant","seed":SEED,"outer_folds":5,"inner_folds":3,
     "population":POP,"steps":STEPS,"selected_k":K,
     "results":rows,"wrapper_search":trace}
path=Path(__file__).resolve().parents[1]/"assets"/"feature_benchmark.json"
path.write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
print("Written",path)
for r in rows: print(r["method"],round(r["roc_auc"],4),round(r["average_precision"],4),r["mean_pairwise_jaccard"])
