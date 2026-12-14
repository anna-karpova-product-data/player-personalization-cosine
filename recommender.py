"""Item cosine recommendations for a synthetic catalog of one-time events."""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np


def simulate(seed: int=42, players: int=500, items: int=60):
    if players<50 or items<10:raise ValueError('Insufficient synthetic population')
    rng=np.random.default_rng(seed); topic=rng.integers(0,4,items); preferences=rng.dirichlet([.8]*4,players)
    weights=preferences[:,topic]*(.4+rng.random(items))
    # Each catalog event can be consumed once. Hold out unique later interactions.
    train=np.zeros((players,items)); future=np.zeros((players,items))
    for u in range(players):
        order=rng.choice(items,size=9,replace=False,p=weights[u]/weights[u].sum())
        train[u,order[:6]]=1;future[u,order[6:]]=1
    train[:10]=0 # demonstrate cold start; their future is not used for fitting
    return train,future,topic


def recommend(train: np.ndarray, k: int=5, neighbors: int=15, method: str='cosine') -> np.ndarray:
    if train.ndim!=2 or not np.isfinite(train).all() or (train<0).any() or not 1<=k<=train.shape[1] or neighbors<1:raise ValueError('Invalid interactions or configuration')
    popularity=train.sum(axis=0);item_norm=np.linalg.norm(train,axis=0)
    gram=train.T@train;denom=np.outer(item_norm,item_norm)
    sim=np.divide(gram,denom,out=np.zeros_like(gram),where=denom>0);np.fill_diagonal(sim,0)
    # Nearest neighbors are computed from training interactions only.
    for i in range(sim.shape[0]):
        order=np.argsort(-sim[i],kind='stable');sim[i,order[neighbors:]]=0
    scores=train@sim
    if method=='popularity':scores=np.broadcast_to(popularity,scores.shape).copy()
    elif method=='cosine':
        fallback=(train.sum(axis=1)==0)|(np.max(scores,axis=1)==0)
        scores[fallback]=popularity
    else:raise ValueError('Unknown method')
    scores[train>0]=-np.inf
    result=[]
    for row in scores:
        eligible=np.flatnonzero(np.isfinite(row)); rank=eligible[np.argsort(-row[eligible],kind='stable')[:k]]
        result.append(rank.tolist())
    return np.array(result,dtype=object)


def metrics(recs, future, topics, k):
    hits=[sum(future[u,int(i)]>0 for i in row) for u,row in enumerate(recs)]
    relevant=np.maximum(1,future.sum(axis=1))
    return {'precision_at_k':round(float(np.mean(np.array(hits)/k)),4),
            'recall_at_k':round(float(np.mean(np.array(hits)/relevant)),4),
            'catalog_coverage':round(len(set(int(i) for row in recs for i in row))/future.shape[1],4),
            'mean_distinct_topics':round(float(np.mean([len(set(topics[np.asarray(row,dtype=int)])) for row in recs])),4)}


def main():
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,default=42);p.add_argument('--output',default='results/metrics.json');a=p.parse_args()
    train,future,topics=simulate(a.seed);k=5
    results={method:metrics(recommend(train,k,method=method),future,topics,k) for method in ('popularity','cosine')}
    output={'seed':a.seed,'players':len(train),'items':len(topics),'k':k,'cold_start_players':int((train.sum(axis=1)==0).sum()),'metrics':results}
    path=Path(a.output);path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(output,indent=2)+'\n');print(json.dumps(output,indent=2))
if __name__=='__main__':main()
