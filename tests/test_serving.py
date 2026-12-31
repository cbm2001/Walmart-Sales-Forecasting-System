import pandas as pd
import pytest
from retail_planning.data import make_demo,load_sales
from retail_planning.learned import recursive_forecast
from retail_planning.serving import load_bundle,predict_bundle
from retail_planning.api import response_for


def test_saved_bundle_exactly_reproduces_forecasts(tmp_path):
    make_demo(tmp_path)
    data=load_sales(tmp_path,2)
    expected,_=recursive_forecast(data,model_name="ridge",bundle_path=tmp_path/"model.joblib")
    bundle=load_bundle(tmp_path/"model.joblib")
    actual=predict_bundle(bundle)
    pd.testing.assert_frame_equal(expected,actual,check_exact=True)
    sid=bundle["ids"][0]
    status,payload=response_for(bundle,actual,f"/forecast?series_id={sid}&horizon=7")
    assert status==200 and len(payload["forecasts"])==7
    assert pd.Timestamp(payload["forecasts"][0]["date"])>pd.Timestamp(bundle["origin"])
    assert response_for(bundle,actual,"/forecast?series_id=missing")[0]==404
    assert response_for(bundle,actual,f"/forecast?series_id={sid}&horizon=29")[0]==400
    with pytest.raises(ValueError):
        predict_bundle(bundle,29)
