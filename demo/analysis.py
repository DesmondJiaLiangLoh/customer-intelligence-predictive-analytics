import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score, adjusted_rand_score, roc_auc_score, average_precision_score, brier_score_loss, mean_absolute_error, r2_score
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier, XGBRegressor
import shap
ROOT=Path(__file__).resolve().parents[1]
FEATURES=['tenure','premium','policies','engagement','claims','days_since_contact']
TARGETS=['purchase','cross_sell','churn','response']
def run():
    rng=np.random.default_rng(2017); n=2400; g=rng.integers(0,4,n)
    X=pd.DataFrame(dict(tenure=np.maximum(1,rng.normal(12+g*18,10)),premium=np.maximum(100,rng.normal(450+g*380,200)),policies=np.maximum(1,rng.poisson(1+g*.7)),engagement=np.clip(rng.normal(.2+g*.18,.15),0,1),claims=rng.poisson(.4+g*.15),days_since_contact=np.maximum(0,rng.normal(150-g*30,35))))
    z=(X-X.mean())/X.std(); sigmoid=lambda x:1/(1+np.exp(-x))
    logits=[.8*z.engagement+.3*z.premium-.3*z.days_since_contact, .7*z.engagement+.5*z.policies-.4, -.8*z.tenure-.8*z.engagement+.5*z.claims-.4, .9*z.engagement-.5*z.days_since_contact-.3]
    Y=pd.DataFrame({k:rng.binomial(1,sigmoid(v)) for k,v in zip(TARGETS,logits)})
    Y['clv']=np.maximum(0,2.1*X.premium+180*X.policies+350*X.engagement-100*X.claims+rng.normal(0,350,n))
    tr,te=train_test_split(np.arange(n),test_size=.25,random_state=2017)
    scaler=StandardScaler().fit(X.iloc[tr]); a=scaler.transform(X.iloc[tr]); b=scaler.transform(X.iloc[te]); km=KMeans(n_clusters=4,n_init=20,random_state=2017).fit(a); labels=km.predict(b)
    ward=AgglomerativeClustering(n_clusters=4,linkage='ward').fit_predict(a); pca=PCA(n_components=2).fit(a); xy=pca.transform(b)
    scores={}; preds={}; explanations={}; lift={}
    for k in TARGETS:
        lr=LogisticRegression(max_iter=1000).fit(a,Y[k].iloc[tr]); model=XGBClassifier(n_estimators=100,max_depth=3,learning_rate=.07,n_jobs=2,random_state=2017).fit(X.iloc[tr],Y[k].iloc[tr]); p=model.predict_proba(X.iloc[te])[:,1]; q=lr.predict_proba(b)[:,1]; actual=Y[k].iloc[te].to_numpy(); preds[k]=p
        scores[k]={name:dict(auc=float(roc_auc_score(actual,v)),ap=float(average_precision_score(actual,v)),brier=float(brier_score_loss(actual,v))) for name,v in [('logistic',q),('xgboost',p)]}
        order=np.argsort(-p); lift[k]=[dict(fraction=i/10,gain=float(actual[order[:i*len(p)//10]].sum()/actual.sum())) for i in range(1,11)]
        sv=shap.TreeExplainer(model)(X.iloc[te[:100]]).values; explanations[k]=dict(zip(FEATURES,np.abs(sv).mean(axis=0).tolist()))
    reg=XGBRegressor(n_estimators=120,max_depth=3,learning_rate=.07,n_jobs=2,random_state=2017).fit(X.iloc[tr],Y.clv.iloc[tr]); clv=np.maximum(0,reg.predict(X.iloc[te])); scores['clv']=dict(mae=float(mean_absolute_error(Y.clv.iloc[te],clv)),r2=float(r2_score(Y.clv.iloc[te],clv)),baseline_mae=float(mean_absolute_error(Y.clv.iloc[te],np.repeat(Y.clv.iloc[tr].median(),len(te)))))
    explanations['clv']=dict(zip(FEATURES,np.abs(shap.TreeExplainer(reg)(X.iloc[te[:100]]).values).mean(axis=0).tolist()))
    products=['Motor','Travel','Home','Personal accident']; channels=['Agent','Broker','Direct','Digital']; events=[]
    # Synthetic prior purchase sequences; not used as model labels or features.
    for i in range(n):
        for j in range(3): events.append(dict(customer=f'C{i:04}',step=j,product=products[(g[i]+j+rng.integers(0,2))%4],channel=channels[(g[i]+rng.integers(0,2))%4]))
    ev=pd.DataFrame(events); ev['state']=ev['product']+' / '+ev.channel; ev['next']=ev.groupby('customer').state.shift(-1); transitions=ev[ev.customer.isin([f'C{i:04}' for i in tr])].dropna(subset=['next']).groupby(['state','next']).size().reset_index(name='count'); transitions['probability']=transitions['count']/transitions.groupby('state')['count'].transform('sum')
    profiles=[]
    for j,i in enumerate(te):
        profiles.append(dict(id=f'C{i:04}',segment=int(labels[j]),x=float(xy[j,0]),y=float(xy[j,1]),clv=float(clv[j]),features={k:float(X[k].iloc[i]) for k in FEATURES},**{k:float(preds[k][j]) for k in TARGETS}))
    result=dict(n=n,train=len(tr),test=len(te),scores=scores,shap=explanations,lift=lift,segments=dict(silhouette=float(silhouette_score(a,km.labels_)),ward_silhouette=float(silhouette_score(a,ward)),agreement=float(adjusted_rand_score(km.labels_,ward)),centres=scaler.inverse_transform(km.cluster_centers_).tolist(),features=FEATURES),profiles=profiles,transitions=transitions.to_dict('records'))
    (ROOT/'data').mkdir(exist_ok=True); pd.concat([X,Y],axis=1).assign(customer=[f'C{i:04}' for i in range(n)]).to_csv(ROOT/'data/synthetic_customers.csv',index=False); ev.drop(columns=['next']).to_csv(ROOT/'data/synthetic_sequences.csv',index=False); pd.DataFrame(profiles).drop(columns=['features']).to_csv(ROOT/'data/heldout_scores.csv',index=False); (ROOT/'results.json').write_text(json.dumps(result,indent=2,allow_nan=False)); return result
if __name__=='__main__': run()
