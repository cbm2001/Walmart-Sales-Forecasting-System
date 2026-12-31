"""Employee-facing labels and transparent draft-stock arithmetic."""
import math
import numpy as np
import pandas as pd

STATES={"CA":"California","TX":"Texas","WI":"Wisconsin"}
CATEGORIES={"FOODS":"Food","HOBBIES":"Leisure","HOUSEHOLD":"Household"}


def category_label(code):
    return CATEGORIES.get(code,code.title())


def label_catalog(catalog,universe=None):
    """Display aliases are unique within a category and consistent across stores.

    Use the complete original product catalog to keep aliases stable across samples.
    They are neutral identifiers, not inferred product names.
    """
    source=catalog if universe is None else universe
    items=source[["cat_id","item_id"]].drop_duplicates().copy()
    items["cat_id"]=items.cat_id.astype(str)
    items["item_id"]=items.item_id.astype(str)
    if items.item_id.duplicated().any():
        raise ValueError("An item must belong to exactly one category")
    items=items.sort_values(["cat_id","item_id"])
    items["alias_number"]=items.groupby("cat_id").cumcount()+1
    items["display_name"]=[f"{category_label(cat)} item {number:03d}" for cat,number in zip(items.cat_id,items.alias_number)]
    result=catalog.drop(columns=["display_name"],errors="ignore").merge(
        items[["cat_id","item_id","display_name"]],on=["cat_id","item_id"],how="left",validate="many_to_one")
    if result.display_name.isna().any():
        raise ValueError("Catalog contains an item missing from the alias universe")
    return result


def store_label(code):
    state,number=code.rsplit("_",1)
    return f"{STATES.get(state,state)} · Store {number}"


def department_label(code):
    category,number=code.rsplit("_",1)
    return f"{CATEGORIES.get(category,category.title())} · Department {number}"


def item_label(code):
    parts=code.split("_")
    return f"{CATEGORIES.get(parts[0],parts[0].title())} item {parts[-1]}"


def overview(catalog,history,forecasts):
    start=forecasts.date.min()
    recent=history[(history.date>=start-pd.Timedelta(days=7))&(history.date<start)].groupby("id",observed=True).units.sum()
    next_week=forecasts[forecasts.date<start+pd.Timedelta(days=7)].groupby("id",observed=True).prediction.sum()
    result=catalog.merge(recent.rename("last_week"),on="id",how="left",validate="one_to_one").merge(
        next_week.rename("next_week"),on="id",how="left",validate="one_to_one")
    if result[["last_week","next_week"]].isna().any().any():
        raise ValueError("Missing sales or forecast for a catalog item")
    result["change_units"]=result.next_week-result.last_week
    # This is a sales-trend flag, never a claim about real stock availability.
    result["review"]=(result.change_units>=2)&(result.next_week>=1.2*result.last_week)
    result["note"]=np.where(result.review,"Sales expected to rise","Steady or lower sales")
    return result.sort_values(["review","next_week"],ascending=[False,False]).reset_index(drop=True)


def draft_order(forecast,on_hand,on_order,lead_days,extra_cover=0.0,review_days=7):
    values=np.asarray(forecast,dtype=float)
    if not np.isfinite(values).all() or (values<0).any() or len(values)<lead_days+review_days:
        raise ValueError("Need finite nonnegative forecasts for the delivery and review period")
    if any(not np.isfinite(x) or x<0 or int(x)!=x for x in [on_hand,on_order]):
        raise ValueError("Stock counts must be nonnegative whole units")
    if lead_days<1 or review_days<1 or not np.isfinite(extra_cover) or extra_cover<0:
        raise ValueError("Invalid delivery time or extra cover")
    expected=values[:lead_days+review_days].sum()
    target=math.ceil(expected+extra_cover)
    return {"expected_sales":float(expected),"extra_cover":float(extra_cover),"target_stock":target,
        "top_up":max(0,target-int(on_hand)-int(on_order)),"before_delivery":float(values[:lead_days].sum()),
        "check_delivery":bool(on_hand<values[:lead_days].sum())}
