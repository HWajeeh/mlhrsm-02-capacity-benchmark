import sys, os
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from common import *
layer=sys.argv[1]; which=sys.argv[2]
os.makedirs(os.path.join(HERE,'..','cache'),exist_ok=True)
f=os.path.join(HERE,'..','cache',f'{which}_{layer}.npz')
if os.path.exists(f): sys.exit()
X,y,ids,tr,d=load_layer(layer); Xtr,ytr,Xte=X[tr],y[tr],X[~tr]
t=time.time()
if which=='hgb':   # LightGBM-style histogram GBDT (sklearn); stand-in because lightgbm not installable offline
    from sklearn.ensemble import HistGradientBoostingRegressor as H
    kw=dict(max_iter=600,learning_rate=0.05,max_leaf_nodes=63,min_samples_leaf=50,l2_regularization=1.0,random_state=SEED)
    pt=H(loss='squared_error',**kw).fit(Xtr,ytr).predict(Xte)
    q={a:H(loss='quantile',quantile=a,**kw).fit(Xtr,ytr).predict(Xte) for a in (0.05,0.5,0.95)}
    lo,md,hi=q[0.05],q[0.5],q[0.95]
elif which=='mlp':
    from sklearn.neural_network import MLPRegressor
    from sklearn.preprocessing import StandardScaler
    # group split of TRAIN stations: 85% fit, 15% calibration for residual-quantile intervals
    rng=np.random.default_rng(SEED); st=np.unique(ids[tr]); cal=set(rng.choice(st,int(0.15*len(st)),replace=False))
    iscal=np.array([i in cal for i in ids[tr]])
    sc=StandardScaler().fit(Xtr[~iscal]); ym,ys=ytr[~iscal].mean(),ytr[~iscal].std()
    m=MLPRegressor(hidden_layer_sizes=(256,128,64),alpha=1e-4,batch_size=512,learning_rate_init=1e-3,max_iter=60,
                   early_stopping=True,validation_fraction=0.1,n_iter_no_change=6,random_state=SEED)
    m.fit(sc.transform(Xtr[~iscal]),(ytr[~iscal]-ym)/ys)
    pr=lambda A: m.predict(sc.transform(A))*ys+ym
    res=ytr[iscal]-pr(Xtr[iscal]); pt=pr(Xte)
    lo,md,hi=pt+np.quantile(res,0.05),pt+np.quantile(res,0.5),pt+np.quantile(res,0.95)
    print('mlp iters',m.n_iter_)
elif which=='lgbm':   # optional: real LightGBM (not installed where results were produced)
    import lightgbm as lgb
    kw=dict(n_estimators=600,learning_rate=0.05,num_leaves=63,min_child_samples=50,reg_lambda=1.0,random_state=SEED,verbose=-1)
    pt=lgb.LGBMRegressor(**kw).fit(Xtr,ytr).predict(Xte)
    q={a:lgb.LGBMRegressor(objective='quantile',alpha=a,**kw).fit(Xtr,ytr).predict(Xte) for a in (0.05,0.5,0.95)}
    lo,md,hi=q[0.05],q[0.5],q[0.95]
elif which=='xgb':    # optional (not run in the reported results)
    import xgboost as xgb
    kw=dict(n_estimators=600,learning_rate=0.05,max_depth=8,min_child_weight=50,reg_lambda=1.0,random_state=SEED,tree_method='hist')
    pt=xgb.XGBRegressor(**kw).fit(Xtr,ytr).predict(Xte)
    q={a:xgb.XGBRegressor(objective='reg:quantileerror',quantile_alpha=a,**kw).fit(Xtr,ytr).predict(Xte) for a in (0.05,0.5,0.95)}
    lo,md,hi=q[0.05],q[0.5],q[0.95]
elif which=='cat':    # optional (not run in the reported results)
    from catboost import CatBoostRegressor as CB
    kw=dict(iterations=600,learning_rate=0.05,depth=8,random_seed=SEED,verbose=0)
    pt=CB(loss_function='RMSE',**kw).fit(Xtr,ytr).predict(Xte)
    q={a:CB(loss_function=f'Quantile:alpha={a}',**kw).fit(Xtr,ytr).predict(Xte) for a in (0.05,0.5,0.95)}
    lo,md,hi=q[0.05],q[0.5],q[0.95]
else: raise SystemExit('unknown model '+which)
np.savez(f,pt=pt,lo=lo,md=md,hi=hi,fit_time=time.time()-t)
print(layer,which,'done',round(time.time()-t,1))
