"""Revision-only deterministic column order and fitted-model provenance.

Production API is unchanged. Canonical feature order is a versioned change;
historical fits are not relabelled as fits from this implementation.
"""
from pathlib import Path
import hashlib,json,os
import pandas as pd
from stable_api import StableAPI

class ReproducibleModelAPI(StableAPI):
    def __init__(self,*,fit_log=None,threads=4):
        super().__init__()
        self.optimal_params['device']='cpu'
        self.optimal_params['n_jobs']=threads
        self.fit_log=Path(fit_log) if fit_log else None

    def _train_model(self,train_data,y_train,model_type='K-Sweep XGBoost'):
        x=self._make_advanced_features(train_data)
        record={'feature_names':list(x.columns),'rows':len(x),'requested_params':dict(self.optimal_params),
            'feature_matrix_sha256':hashlib.sha256(pd.util.hash_pandas_object(x,index=True).values.tobytes()).hexdigest(),
            'labels_sha256':hashlib.sha256(pd.util.hash_pandas_object(pd.Series(y_train),index=True).values.tobytes()).hexdigest(),
            'environment':{k:os.environ.get(k) for k in ['PYTHONHASHSEED','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','PEPTIDIA_FORCE_CPU']},
            'load_before':os.getloadavg()}
        model,features=super()._train_model(train_data,y_train,model_type)
        estimators=[getattr(c,'estimator',getattr(c,'base_estimator',None)) for c in getattr(model,'calibrated_classifiers_',[])]
        if not estimators:estimators=[model]
        configs=[json.loads(e.get_booster().save_config()) for e in estimators]
        record['fitted_boosters']=configs
        for config in configs:
            generic=config['learner']['generic_param']
            if generic['device']!='cpu':raise RuntimeError(f'Unexpected fitted device: {generic}')
            if int(generic['nthread'])!=int(self.optimal_params['n_jobs']):raise RuntimeError(f'Unexpected fitted threads: {generic}')
        record['load_after']=os.getloadavg()
        if self.fit_log:
            with self.fit_log.open('a') as f:f.write(json.dumps(record,default=str)+'\n')
        return model,features
