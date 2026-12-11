"""Train one normal-context industrial head; pump fault waveforms remain evaluation-only."""
from pathlib import Path
import os,tempfile,json,collections,hashlib,wave
import numpy as np,joblib
from sklearn.pipeline import Pipeline,make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import ExtraTreesClassifier
from threadpoolctl import threadpool_limits
from scipy.signal import resample_poly
from models.industrial_neural import NeuralIndustrial
from models.industrial_normal_context import NormalContext
from data.industrial_reference_corpus import ReferenceCorpus,SEALED_FAMILIES
from data.public_background import fetch_public_music
from train_industrial_binary import probability
from train_industrial_music import metrics

def group_metrics(scores,y,groups,cutoff):
    return {name:metrics(scores[groups==name],y[groups==name],cutoff) for name in sorted(set(groups))}

def merit(reports):
    rates=[]
    for report in reports.values():
        if report['tp']+report['fn']:rates.append(report['tp']/(report['tp']+report['fn']))
        if report['tn']+report['fp']:rates.append(report['tn']/(report['tn']+report['fp']))
    return min(rates),float(np.mean(rates))

def encode_rows(model,corpus,split):
    waves,y,groups,conditions=corpus.rows(split)
    x=model.feature_matrix(waves)
    return x,y,groups,conditions

def field_scores(first,second):
    root=Path(__file__).resolve().parents[1];results={}
    for name,path in [('fault_music',root/'acousticeye/recordings/managed/20261210_214752_893725/raw_context/recent.wav'),
                      ('dual_music',Path('D:/AcousticEye/recordings/managed/20261209_190936_715231/raw_context/recent.wav'))]:
        digest=hashlib.sha256(path.read_bytes()).hexdigest()
        with wave.open(str(path),'rb') as f:
            raw=np.frombuffer(f.readframes(f.getnframes()),'<i2').reshape(-1,4).astype(np.float32)/32768
        waves=[resample_poly(raw[start:start+96000,0],1,3) for start in range(0,len(raw)-96000+1,24000)]
        features=first.feature_matrix(waves);report={}
        for label,model in [('zero_reference',first),('normal_context',second)]:
            q=model.estimate_features(features)['fault']
            report[label]=dict(windows=len(q),fault_windows=int((q>=model.payload['fault_threshold']).sum()))
        assert hashlib.sha256(path.read_bytes()).hexdigest()==digest
        results[name]=dict(recording_sha256=digest,counts=report,overlapping_windows=True)
        print('NORMAL_CONTEXT_FIELD',name,json.dumps(results[name]),flush=True)
    return results

def main():
    directory=Path(__file__).with_name('models')
    with tempfile.TemporaryDirectory(prefix='pem-normal-context-training-') as temporary,threadpool_limits(3):
        os.environ['NUMBA_CACHE_DIR']=temporary;os.environ['MPLCONFIGDIR']=temporary
        music,manifest=fetch_public_music()
        corpus=ReferenceCorpus(music,manifest)
        first=NeuralIndustrial(directory/'industrial_unified_beats_v1.joblib')
        waves,reference_groups=corpus.references()
        reference=first.feature_matrix(waves);del waves
        x,y,groups,conditions=encode_rows(first,corpus,'train')
        vx,vy,vgroups,vconditions=encode_rows(first,corpus,'validation')
        best=None
        for whiten in (False,True):
            for guided in (False,True):
                context=NormalContext(128,whiten,False,first.payload['fault_model'],guided).fit_reference(x,reference,reference_groups)
                zx=context.transform(x);zv=context.transform(vx)
                models=[]
                for c in (.001,.01,.1):
                    models.append((f'linear-{c}',make_pipeline(StandardScaler(),LogisticRegression(C=c,max_iter=1600,class_weight='balanced'))))
                models.append(('forest',ExtraTreesClassifier(n_estimators=160,min_samples_leaf=3,max_features=.7,
                                                             n_jobs=3,class_weight='balanced',random_state=71121)))
                for name,model in models:
                    model.fit(zx,y.astype(int));scores=probability(model,zv)
                    candidate=None
                    for cutoff in np.unique(np.r_[np.linspace(.05,.95,37),np.quantile(scores,np.linspace(.02,.98,49))]):
                        reports=group_metrics(scores,vy,vgroups,cutoff);quality=merit(reports)
                        if candidate is None or quality>candidate[0]:candidate=(quality,float(cutoff),reports)
                    print('NORMAL_CONTEXT_VALIDATION',json.dumps(dict(whiten=whiten,identity_guided=guided,head=name,
                                                cutoff=candidate[1],worst_group_rate=candidate[0][0],groups=candidate[2])),flush=True)
                    if best is None or candidate[0]>best[0]:
                        pipe=Pipeline([('normal_context',context),('fault_head',model)])
                        best=(candidate[0],pipe,candidate[1],candidate[2],dict(whiten=whiten,identity_guided=guided,head=name))
        _,pipeline,cutoff,validation,choice=best
        print('NORMAL_CONTEXT_SELECTION',json.dumps(dict(choice=choice,cutoff=cutoff,groups=validation)),flush=True)
        tx,ty,tgroups,tconditions=encode_rows(first,corpus,'test')
        scores=probability(pipeline,tx);quality=metrics(scores,ty,cutoff)
        groups_report=group_metrics(scores,ty,tgroups,cutoff)
        baseline=first.estimate_features(tx)['fault']
        baseline_report=metrics(baseline,ty,first.payload['fault_threshold'])
        print('NORMAL_CONTEXT_TEST',json.dumps(dict(metrics=quality,groups=groups_report,
                         conditions=group_metrics(scores,ty,tconditions,cutoff),zero_reference_baseline=baseline_report)),flush=True)
        payload=dict(first.payload)
        payload.update(estimators=[(1.,pipeline)],fault_model=pipeline,fault_threshold=cutoff,
                     binary_validation=validation,binary_test=quality,test_groups=groups_report,reference_choice=choice,
                     reference_group_counts=dict(collections.Counter(reference_groups)),reference_audio_files=len(corpus.excluded),
                     normal_reference_adaptation=True,training_fault_families=['air','mimii'],validation_unseen_fault_family='slider',
                     test_unseen_fault_family='pump',sealed_fault_families=list(SEALED_FAMILIES),
                     source_manifest=corpus.records,public_music=manifest,training_field_recordings=False,
                     quality_gate_passed=False,field_accuracy_validated=False,version='industrial-unified-normal-context-v1')
        candidate=NeuralIndustrial.__new__(NeuralIndustrial)
        candidate.encoder=first.encoder;candidate.payload=payload;candidate.classes=first.classes;candidate.model_name=payload['version']
        payload['recording_audit']=field_scores(first,candidate)
        output=directory/'industrial_unified_normal_context_v1.joblib';partial=output.with_suffix('.tmp')
        try:joblib.dump(payload,partial,compress=3);partial.replace(output)
        finally:partial.unlink(missing_ok=True)
    assert not Path(temporary).exists()
if __name__=='__main__':main()
