import numpy as np
import pandas as pd
import pytest
from retail_planning.planner import draft_order,overview,item_label,store_label,department_label
from retail_planning.planner import label_catalog,category_label


def test_manual_stock_and_pending_orders_reduce_top_up():
    plan=draft_order(np.ones(28)*2,10,5,7,extra_cover=3)
    assert plan["target_stock"]==31
    assert plan["top_up"]==16
    assert plan["check_delivery"]
    assert draft_order(np.ones(28),100,0,7)["top_up"]==0
    with pytest.raises(ValueError):
        draft_order(np.ones(28),-1,0,7)


def test_overview_flags_sales_not_stockouts():
    catalog=pd.DataFrame({"id":["a","b"],"item_id":["FOODS_1_001","FOODS_1_002"]})
    dates=pd.date_range("2020-01-01",periods=14)
    history=pd.DataFrame({"id":["a"]*7+["b"]*7,"date":list(dates[:7])*2,"units":[0]*7+[1]*7})
    future=pd.DataFrame({"id":["a"]*7+["b"]*7,"date":list(dates[7:])*2,"prediction":[1]*14})
    result=overview(catalog,history,future).set_index("id")
    assert result.loc["a","review"]
    assert not result.loc["b","review"]
    assert "stock" not in result.loc["a","note"].lower()
    assert item_label("FOODS_1_001")=="Food item 001"
    assert store_label("CA_1")=="California · Store 1"
    assert department_label("HOUSEHOLD_2")=="Household · Department 2"


def test_combined_category_aliases_are_unique_and_stable_across_stores_and_samples():
    universe=pd.DataFrame({"cat_id":["FOODS"]*3,"item_id":["FOODS_1_001","FOODS_2_001","FOODS_3_001"]})
    catalog=pd.concat([universe.assign(store_id="CA_1"),universe.assign(store_id="TX_1")],ignore_index=True)
    result=label_catalog(catalog,universe)
    assert result[result.store_id=="CA_1"].display_name.nunique()==3
    assert result.groupby("item_id").display_name.nunique().eq(1).all()
    subset=label_catalog(catalog.iloc[[1]],universe.iloc[::-1])
    assert subset.display_name.iloc[0]==result.display_name.iloc[1]
    assert category_label("FOODS")=="Food"
