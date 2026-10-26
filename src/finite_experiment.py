"""Synthetic categorical responses. All probabilities are supplied in the config."""
import csv, json, platform
from pathlib import Path
import numpy as np
from .coverage import (coverage, truth, retained_probabilities, exact_selected_mean,
                       conditional_reused_coverage)

def run(config, output):
    config = json.loads(Path(config).read_text()) if isinstance(config,(str,Path)) else config
    n,m,N,k,R = [config[a] for a in ['selection_n','minimum_correct','evaluation_n',
                                     'coverage_k','repetitions']]
    if not (1 <= m <= n <= N and 1 <= k <= n and R >= 2):
        raise ValueError('Require 1<=m<=n<=N, 1<=K<=n, and repetitions>=2.')
    q = np.asarray(config['valid_probabilities'],dtype=float)
    if q.ndim != 3 or q.shape[1] != 2 or np.any(q < 0) or np.any(q.sum(-1)>1):
        raise ValueError('Expected prompt x two-checkpoint x valid-structure probabilities.')
    M,T,S = q.shape
    if M > 12:
        raise ValueError('Exact mask enumeration is intended for at most 12 prompts.')
    if len(config['prompt_names']) != M:
        raise ValueError('One prompt name is required per probability row.')
    out = Path(output)
    out.mkdir(parents=True,exist_ok=False)
    rng = np.random.default_rng(config['seed'])
    A = np.empty((R,M,T,S+1),int)
    B_first = np.empty_like(A)
    B = np.empty_like(A)
    for x in range(M):
        for t in range(T):
            probs = np.r_[q[x,t],max(0,1-q[x,t].sum())]
            A[:,x,t] = rng.multinomial(n,probs,size=R)
            B_first[:,x,t] = rng.multinomial(n,probs,size=R)
            B[:,x,t] = B_first[:,x,t] + rng.multinomial(N-n,probs,size=R)
    keep = (A[...,:S].sum(-1) >= m).all(-1)
    size = keep.sum(-1)
    ok = size > 0
    def selected(d):
        return np.divide((d*keep).sum(-1),size,out=np.full(R,np.nan),where=ok)
    exact_u = truth(q,k)
    delta = exact_u[:,1]-exact_u[:,0]
    ua, ub, ubn = coverage(A[...,:S],n,k), coverage(B[...,:S],N,k), coverage(B_first[...,:S],n,k)
    da,db,dbn = ua[:,:,1]-ua[:,:,0], ub[:,:,1]-ub[:,:,0], ubn[:,:,1]-ubn[:,:,0]
    true_gap = selected(np.broadcast_to(delta,(R,M))) - delta.mean()
    estimated_gap = selected(db)-db.mean(-1)
    reuse = selected(da)-selected(dbn)
    inclusion = retained_probabilities(q,n,m)
    selected_true, nonempty = exact_selected_mean(delta,inclusion)
    reused = np.array([[conditional_reused_coverage(q[x,t],n,m,k) for t in range(T)]
                        for x in range(M)])
    reused_delta = reused[:,1]-reused[:,0]
    # Zero-inclusion prompts can have undefined conditional means; they never contribute.
    reused_delta = np.where(inclusion>0,reused_delta,0.)
    exact_reuse,_ = exact_selected_mean(reused_delta-delta,inclusion)
    targets = {'true_selection_gap': selected_true-delta.mean(),
               'estimated_selection_gap':selected_true-delta.mean(),
               'reuse_difference':exact_reuse}
    arrays = {'true_selection_gap':true_gap,'estimated_selection_gap':estimated_gap,
              'reuse_difference':reuse}
    rows=[]
    for name,v in arrays.items():
        v=v[np.isfinite(v)]
        mean=float(v.mean()) if len(v) else None
        se=float(v.std(ddof=1)/np.sqrt(len(v))) if len(v)>1 else None
        rows.append({'quantity':name,'exact_expectation':float(targets[name]) if nonempty else None,
                     'simulation_mean':mean,'monte_carlo_se':se,'nonempty_repetitions':len(v)})
    def write_csv(name, rows):
        with (out/name).open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    write_csv('summary.csv',rows)
    write_csv('prompts.csv',[{'prompt':config['prompt_names'][x],
        'early_success':float(q[x,0].sum()),'late_success':float(q[x,1].sum()),
        'early_coverage':float(exact_u[x,0]),'late_coverage':float(exact_u[x,1]),
        'coverage_change':float(delta[x]),'retention_probability':float(inclusion[x])}
        for x in range(M)])
    np.savez_compressed(out/'repetitions.npz',selection_counts=A,evaluation_counts=B,
        evaluation_first_n_counts=B_first,retained=keep,retained_count=size,**arrays)
    (out/'settings.json').write_text(json.dumps(config,indent=2)+'\n')
    (out/'environment.json').write_text(json.dumps({'python':platform.python_version(),
        'numpy':np.__version__,'data_origin':'synthetic categorical draws',
        'nonempty_probability':float(nonempty),'observed_nonempty_fraction':float(ok.mean()),
        'expected_retained_fraction':float(inclusion.mean()),'observed_retained_fraction':float(keep.mean())},indent=2)+'\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(9,3.5))
    axes[0].bar(config['prompt_names'],delta)
    axes[0].axhline(0,color='black',linewidth=.7)
    axes[0].set_ylabel(f'True change in coverage at K={k}')
    axes[0].tick_params(axis='x',rotation=30,labelsize=8)
    if ok.any(): axes[1].hist(estimated_gap[ok],bins=35,color='#3879a6',alpha=.8)
    if nonempty: axes[1].axvline(targets['estimated_selection_gap'],color='#a33a31',label='Exact mean')
    axes[1].set_xlabel('Estimated selected-minus-full change')
    if nonempty: axes[1].legend(fontsize=8)
    fig.tight_layout();fig.savefig(out/'coverage_and_selection.png',dpi=160);plt.close(fig)
    print('Synthetic experiment:',out)
    print('Nonempty repetitions:',int(ok.sum()),'/',R)
    print('Mean retained fraction: exact',float(inclusion.mean()),'; observed',float(keep.mean()))
    for row in rows: print(row)
    return rows
