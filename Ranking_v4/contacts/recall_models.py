"""LightGBM LambdaRank, 49 признаков. Сначала подбор на днях 2–3."""
from prepare_recall import CACHE, OUT, CV, RATIO, COLS, e
from fit_metrics import save_fit
import numpy as np
import pandas as pd
import lightgbm as lgb
import json

def read(day):
    return pd.read_parquet(CACHE/f'{day}.parquet')

def rank(x,s):
    scores=pd.Series(s)
    assert np.isfinite(scores).all() and len(scores)==len(x)
    r=scores.groupby(x.search_id,sort=False).rank(method='average').to_numpy()
    n=x.search_size.to_numpy(dtype=np.float64)
    return np.divide(r-1,n-1,out=np.full(len(r),0.5),where=n>1)

def baseline(x,d):
    if d=='test':
        return x.blend.to_numpy(), {}
    idx=x.row_id.to_numpy()
    full=np.load(e.one(CV/'cache',f'*/day{d}.npz'))['Full'][idx]
    pos=np.load(e.one(RATIO/'cache',f'*/day{d}-Pos20.npz'))['Pos20'][idx]
    blend=.8*rank(x,full)+.2*rank(x,pos)
    return blend,dict(Full=full,Pos20=pos)

class Eval:
    """Ранги внутри выдач. Лексикографический порядок item_id задан исходной сортировкой."""
    def __init__(self,x):
        self.y=x.target.to_numpy(dtype=np.int32)
        self.n=x.groupby('search_id',sort=False).size().to_numpy()
        self.start=self.n.cumsum()-self.n
        self.row=np.repeat(np.arange(len(self.n)),self.n)
        self.local=np.arange(len(x))-self.start[self.row]
        self.buf=np.full((len(self.n),self.n.max()),np.inf)
        self.discount=1/np.log2(np.arange(2,12))
        self.ideal=self.dcg(self.top(self.y))
        assert np.all(self.ideal>0)
    def order(self,s):
        assert len(s)==len(self.y) and np.isfinite(s).all()
        self.buf[self.row,self.local]=-s
        return np.argsort(self.buf,axis=1,kind='stable')
    def top(self,s):
        order=self.order(s)[:,:10]
        keep=order<self.n[:,None]
        return np.where(keep,self.y[np.where(keep,order+self.start[:,None],0)],0)
    def dcg(self,top):
        return (top*self.discount).sum(axis=1)
    def metrics(self,s):
        top=self.top(s)
        return dict(groups=len(top),ndcg=float((self.dcg(top)/self.ideal).mean()),
                    contacts=int((top==3).sum()),total_contacts=int((self.y==3).sum()),
                    opens=int((top==1).sum()),total_opens=int((self.y==1).sum()),
                    gain=int(top.sum()),total_gain=int(self.y.sum()),
                    hit=int((top.sum(axis=1)>0).sum()))

def pooled(records):
    a={k:sum(r[k] for r in records) for k in records[0] if k!='ndcg'}
    a['ndcg']=sum(r['ndcg']*r['groups'] for r in records)/a['groups']
    a['recall']=a['contacts']/a['total_contacts'] if a['total_contacts'] else np.nan
    a['target_recall']=a['gain']/a['total_gain']
    a['actions']=a['contacts']+a['opens']
    return a

def matrix(x):
    return np.ascontiguousarray(x[COLS].to_numpy(dtype=np.float32))

class TrainAudit:
    """Reuse matrices across trials. Only full active searches are scored."""
    def __init__(self,days):
        self.days=list(days)
        self.blocks=[]
        for day in self.days:
            x=read(day)
            self.blocks.append((matrix(x),Eval(x),x[['search_id','target']]))

    def log(self,model,name,stage,p,valid_day=None,valid=None,contact=False):
        scores=[]
        subset=[]
        for mat,ev,keys in self.blocks:
            pred=model.predict(mat,num_threads=4)
            scores.append(ev.metrics(pred))
            if contact:
                mask=keys.groupby('search_id',sort=False).target.transform('max').eq(3).to_numpy()
                if mask.any():
                    subset.append(Eval(keys.loc[mask]).metrics(pred[mask]))
        return save_fit(OUT/'fit_history.csv',stage,name,p,self.days,pooled(scores),valid_day,
                        pooled([valid]) if valid is not None else None,
                        'contact_queries' if contact else 'all_active', pooled(subset) if subset else None)

def dataset(days,contact_only=False):
    chunks=[];labels=[];groups=[]
    for day in days:
        x=read(day)
        if contact_only:
            x=x[x.groupby('search_id',sort=False).target.transform('max').eq(3)]
        chunks.append(matrix(x))
        labels.append(x.target.eq(3).astype('int32').to_numpy() if contact_only else x.target.to_numpy())
        groups.append(x.groupby('search_id',sort=False).size().to_numpy())
    return lgb.Dataset(np.concatenate(chunks),label=np.concatenate(labels),group=np.concatenate(groups),
        feature_name=COLS,categorical_feature=e.CAT,params={'max_bin':32,'feature_pre_filter':False,
        'num_threads':4,'verbosity':-1}).construct()

def fit(data,p):
    a=p.copy()
    gain=a.pop('gain')
    depth=a['max_depth']
    a['num_leaves']=min(2**depth,a['num_leaves'])
    trees=a.pop('trees')
    return lgb.train(dict(**a,objective='lambdarank',label_gain=[0,1,2,gain],
        feature_pre_filter=False,max_bin=32,force_col_wise=True,verbosity=-1,
        seed=42,num_threads=4,deterministic=True),data,num_boost_round=trees)

def options(trial):
    return dict(gain=trial.suggest_categorical('gain',[3,5,9,16,32]),
                max_depth=trial.suggest_int('max_depth',3,6),
                num_leaves=trial.suggest_int('num_leaves',6,26),
                learning_rate=trial.suggest_float('learning_rate',.015,.12,log=True),
                trees=trial.suggest_int('trees',40,220),
                min_data_in_leaf=trial.suggest_int('min_data_in_leaf',80,2400,log=True),
                lambda_l1=trial.suggest_float('lambda_l1',.01,8.,log=True),
                lambda_l2=trial.suggest_float('lambda_l2',2.,200.,log=True),
                feature_fraction=trial.suggest_float('feature_fraction',.5,1.),
                lambdarank_truncation_level=trial.suggest_int('lambdarank_truncation_level',10,32))

def tune(count):
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study=optuna.create_study(study_name='contacts49',storage='sqlite:///'+(CACHE/'tuning.sqlite').as_posix(),
        directions=['maximize']*3,load_if_exists=True,
        sampler=optuna.samplers.TPESampler(seed=42,n_startup_trials=12))
    if len(study.trials)==0:
        for gain in [3,9,32]:
            study.enqueue_trial(dict(gain=gain,max_depth=3,num_leaves=8,learning_rate=.02107,trees=212,
                min_data_in_leaf=595,lambda_l1=3.18,lambda_l2=41.78,feature_fraction=.555,
                lambdarank_truncation_level=32))
    folds={}
    for d in [2,3]:
        x=read(d)
        blend,other=baseline(x,d)
        ev=Eval(x)
        assert abs(ev.metrics(other['Full'])['ndcg']-e.REF[d])<1e-8
        print('baseline',d,ev.metrics(blend),flush=True)
        folds[d]=(dataset(range(d-1)),matrix(x),ev,TrainAudit(range(d-1)))
    def obj(trial):
        p=options(trial)
        ms=[]
        for d,(data,valid,ev,audit) in folds.items():
            model=fit(data,p)
            pred=model.predict(valid,num_threads=4)
            np.save(CACHE/f'trial{trial.number}_{d}.npy',pred,allow_pickle=False)
            ms.append(ev.metrics(pred))
            row=audit.log(model,f'trial_{trial.number}','optuna',p,d,ms[-1])
            trial.set_user_attr(f'fold_valid_day_{d}',{k:v for k,v in row.items()
                                if k.startswith(('train_','valid_','gap_'))})
        m=pooled(ms)
        print(trial.number,round(m['ndcg'],6),m['contacts'],m['gain'],flush=True)
        return m['ndcg'],m['recall'],m['target_recall']
    done=sum(t.state.name=='COMPLETE' for t in study.trials)
    study.optimize(obj,n_trials=max(0,count-done))
    pd.DataFrame([dict(trial=t.number,ndcg=t.values[0],recall=t.values[1],target_recall=t.values[2],
        params=json.dumps(t.params)) for t in study.trials if t.state.name=='COMPLETE']).to_csv(OUT/'trials.csv',index=False)

if __name__=='__main__':
    import sys
    tune(int(sys.argv[1]) if len(sys.argv)>1 else 50)

