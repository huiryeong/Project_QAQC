"""RMG 그리드서치 (로트 단위 학습 8 : 테스트 2). 사용법: python RMG_그리드서치_8대2.py [RMG_전처리.csv]
RMG_학습_8대2.py가 같은 폴더에 있어야 함."""
import itertools, time, os
import sys; sys.argv=['x', sys.argv[1] if len(sys.argv)>1 else 'RMG_전처리.csv']
exec(open('RMG_학습_8대2.py',encoding='utf-8').read().split("if __name__ == '__main__':")[0])
GB=[dict(learning_rate=a,max_leaf_nodes=b,min_samples_leaf=c) for a,b,c in itertools.product([0.03,0.05,0.1],[15,31,63],[20,40,100])]
TR=[dict(max_depth=d,min_samples_leaf=l) for d,l in itertools.product([4,5,6,7,8],[20,50,100])]
def mk(kind,p):
    if kind=='boost': return HistGradientBoostingClassifier(max_iter=300,l2_regularization=1.0,random_state=SEED,**p)
    return DecisionTreeClassifier(class_weight={0:5,1:1},random_state=SEED,**p)
X=x[FEATURES].values
def nested(kind,grid):
    pred=np.zeros(len(x),bool); prob=np.full(len(x),np.nan); info=[]
    for k,(tr,te) in enumerate(outer):
        splits=list(StratifiedGroupKFold(n_splits=N_INNER,shuffle=True,random_state=SEED+k).split(X[tr],strat[tr],lot[tr]))
        best=(-1,None,None)
        for gi,p in enumerate(grid):
            oof=np.zeros(len(tr))
            for itr,ite in splits:
                m=mk(kind,p); m.fit(X[tr][itr],y[tr][itr]); oof[ite]=m.predict_proba(X[tr][ite])[:,1]
            th=pick_threshold(oof,t[tr]); sc=(oof[y[tr]==1]>=th).mean()
            if sc>best[0]: best=(sc,gi,th)
        m=mk(kind,grid[best[1]]); m.fit(X[tr],y[tr]); p=m.predict_proba(X[te])[:,1]; prob[te]=p; pred[te]=p>=best[2]
        info.append(str(grid[best[1]])); print(kind,k,grid[best[1]],round(best[0]*100,1),flush=True)
    return pred,prob,info
rows=[]
for kind,g,nm in [('tree',TR,'결정 나무 (튜닝)'),('boost',GB,'부스팅 (튜닝)')]:
    t0=time.time(); pr,pb,info=nested(kind,g); o,_=score(nm,pr,pb,info); rows.append(o); print(nm,round(o['9번 제거%'],2),round(o['불량 손실%'],2),f'{time.time()-t0:.0f}s',flush=True)
pd.DataFrame(rows).to_csv('RMG_그리드서치_8대2_결과.csv',index=False,encoding='utf-8-sig')
print(pd.DataFrame(rows).round(2).to_string())
