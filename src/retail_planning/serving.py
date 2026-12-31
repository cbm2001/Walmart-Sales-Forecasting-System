"""Load only this project's trusted model artifacts; serve historical as-of forecasts."""
import joblib
import numpy as np
import pandas as pd
import sklearn
from threadpoolctl import threadpool_limits
from .learned import features, calendar_features


def load_bundle(path):
    bundle=joblib.load(path)
    if bundle.get("format_version")!=1 or bundle["sklearn_version"]!=sklearn.__version__:
        raise ValueError("Unsupported bundle format or scikit-learn version")
    return bundle


def predict_bundle(bundle,horizon=28):
    if not isinstance(horizon,int) or not 1<=horizon<=28:
        raise ValueError("Horizon must be an integer from 1 to 28")
    origin=pd.Timestamp(bundle["origin"])
    dates=pd.date_range(origin-pd.Timedelta(days=27),periods=28+horizon)
    values=np.full((len(bundle["ids"]),28+horizon),np.nan)
    values[:,:28]=bundle["tail"]
    calendar=calendar_features(dates)
    with threadpool_limits(limits=4):
        for day in range(28,len(dates)):
            values[:,day]=np.maximum(bundle["model"].predict(features(values,day,bundle["static"],calendar)),0)
    output=pd.DataFrame(values[:,28:],index=bundle["ids"],columns=dates[28:])
    return output.rename_axis(index="id",columns="date").stack().rename("prediction").reset_index()
