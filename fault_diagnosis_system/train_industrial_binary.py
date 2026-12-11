"""Optimize unified fault presence directly; secondary labels share the same encoder."""
from pathlib import Path
import os,tempfile,json
import numpy as np,joblib
from scipy.special import expit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import ExtraTreesClassifier,HistGradientBoostingClassifier
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits
from train_industrial_unified import rows,CLASSES,binary_quality
from models.industrial_neural import AudioSetEncoder

def probability(model,x):
    return model.predict_proba(x)[:,1] if hasattr(model,'predict_proba') else expit(model.decision_function(x))

def main():
    seen={};counts={}
    with tempfile.TemporaryDirectory(prefix='pem-binary-training-') as temporary,threadpool_limits(3):
        os.environ['NUMBA_CACHE_DIR']=temporary;os.environ['MPLCONFIGDIR']=temporary
        encoder=AudioSetEncoder()
        train_x,train_y=rows(encoder,'train',seen,counts)
        val_x,val_y=rows(encoder,'validation',seen,counts)
        fault=~np.isin(train_y,[CLASSES.index('Healthy'),CLASSES.index('Other')])
        options=[]
        for c in (.001,.01,.1,1):
            options.append((f'linear-{c}',make_pipeline(StandardScaler(),LogisticRegression(C=c,max_iter=2000,class_weight='balanced'))))
        for leaf in (2,5):
            options.append((f'forest-leaf-{leaf}',ExtraTreesClassifier(n_estimators=256,max_features=.6,
                            min_samples_leaf=leaf,n_jobs=3,class_weight='balanced',random_state=32018)))
        options.append(('boost',make_pipeline(StandardScaler(),PCA(n_components=128,whiten=True,random_state=4821),
                         HistGradientBoostingClassifier(max_iter=180,max_leaf_nodes=15,l2_regularization=1,random_state=32018))))
        for c in (1,10):
            options.append((f'rbf-{c}',make_pipeline(StandardScaler(),PCA(n_components=128,whiten=True,random_state=4821),
                                              SVC(C=c,gamma=.01,class_weight='balanced'))))
        best=None
        for name,model in options:
            model.fit(train_x,fault.astype(int))
            scores=probability(model,val_x)
            candidate=None
            for cutoff in np.unique(np.r_[np.linspace(.05,.95,37),np.quantile(scores,np.linspace(.02,.98,49))]):
                report=binary_quality(scores,val_y,cutoff)
                recall=report['tp']/max(1,report['tp']+report['fn'])
                specificity=report['tn']/max(1,report['tn']+report['fp'])
                merit=(min(recall,specificity),recall+specificity)
                if candidate is None or merit>candidate[0]:candidate=(merit,float(cutoff),report)
            print('BINARY_VALIDATION',name,json.dumps(dict(cutoff=candidate[1],metrics=candidate[2])),flush=True)
            if best is None or candidate[0]>best[0]:best=(candidate[0],name,model,candidate[1],candidate[2])
        _,name,model,cutoff,validation=best
        test_x,test_y=rows(encoder,'test',seen,counts)
        test=binary_quality(probability(model,test_x),test_y,cutoff)
        print('BINARY_TEST',json.dumps(dict(model=name,cutoff=cutoff,metrics=test)),flush=True)
        base=Path(__file__).with_name('models')/'industrial_unified_v1.joblib'
        payload=joblib.load(base)
        payload.update(fault_model=model,fault_threshold=cutoff,binary_validation=validation,binary_test=test,
                       binary_estimator=name,source_counts=counts,primary_objective='fault_presence',
                       field_accuracy_validated=False,quality_gate_passed=False)
        output=base.with_name('industrial_unified_v2.joblib');partial=output.with_suffix('.tmp')
        try:joblib.dump(payload,partial,compress=3);partial.replace(output)
        finally:partial.unlink(missing_ok=True)
    assert not Path(temporary).exists()

if __name__=='__main__':main()
