"""Department sales outlook and manually entered stock-planning scenario."""
from pathlib import Path
import json
import sys
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/"src"))
from retail_planning.planner import store_label,category_label,overview,draft_order

st.set_page_config(page_title="Department desk",page_icon="◫",layout="wide")
st.markdown("""<style>
.stApp { background:#f5f4ee; color:#20332f; }
.stApp h2,.stApp h3,[data-testid="stCaptionContainer"],[data-testid="stWidgetLabel"],
[data-testid="stMarkdownContainer"] { color:#20332f!important; }
input { color:#20332f!important; -webkit-text-fill-color:#20332f!important; }
[data-baseweb="select"] { color:#20332f!important; }
.stSelectbox [data-baseweb="select"] div { color:#20332f!important; }
.stNumberInput input,.stNumberInput [data-baseweb="base-input"] { background:#fff!important; color:#20332f!important; }
html,body,[class*="css"] { font-family:'Segoe UI',Arial,sans-serif; }
.block-container { max-width:1440px; padding-top:1.8rem; padding-bottom:3rem; }
[data-testid="stHeader"] { background:transparent; }
[data-testid="stSidebar"] { display:none; }
.masthead { display:flex; justify-content:space-between; align-items:center; padding:22px 26px;
 background:#20332f; color:#fff; border-radius:12px; margin-bottom:24px; gap:18px; }
.masthead .eyebrow { color:#c1d8cd; font-size:11px; text-transform:uppercase; letter-spacing:2px; }
.masthead h1 { color:white; font-size:29px; margin:4px 0 0; padding:0; font-weight:600; }
.masthead .demo { border:1px solid #718b7d; border-radius:30px; padding:6px 12px; font-size:12px; white-space:nowrap; }
h2 { font-size:22px!important; font-weight:600!important; letter-spacing:-.35px; }
h3 { font-size:18px!important; font-weight:600!important; }
[data-testid="stMetric"] { background:#fff; border:1px solid #dedfd7; border-radius:10px; padding:17px 20px; }
[data-testid="stMetricValue"] { font-size:29px; color:#20332f; }
[data-testid="stMetricLabel"] { color:#66756e; }
[data-testid="stVerticalBlockBorderWrapper"]>div { border-color:#dedfd7!important; border-radius:10px!important; }
[data-baseweb="select"]>div,[data-baseweb="input"] { background:#fff; border-radius:7px; }
.stButton button,.stDownloadButton button { border-color:#176a59; border-radius:7px; color:#176a59; }
@media(max-width:700px) { .masthead {padding:18px;} .masthead h1 {font-size:23px;} .masthead .demo {font-size:10px;} }
</style>
<div class="masthead"><div><div class="eyebrow">Store operations · Planning</div><h1>Department desk</h1></div>
<div class="demo">Historical planning demo</div></div>""",unsafe_allow_html=True)

@st.cache_data(show_spinner=False)
def load_planner(folder,modified):
    path=Path(folder)
    return (pd.read_parquet(path/"catalog.parquet"),pd.read_parquet(path/"history.parquet"),
            pd.read_parquet(path/"forecast.parquet"),pd.read_csv(path/"buffers.csv"),
            json.loads((path/"metadata.json").read_text()))

folder=ROOT/"artifacts/planner"
if not (folder/"metadata.json").exists():
    folder=ROOT/"data/planner"
if not (folder/"metadata.json").exists():
    st.info("The department demo is not prepared yet. Setup instructions are in README.md.")
    st.stop()
catalog,history,future,buffers,metadata=load_planner(str(folder),(folder/"metadata.json").stat().st_mtime_ns)
start=pd.Timestamp(metadata["forecast_start"])
st.subheader("Category overview")
st.caption(f"Sales through {pd.Timestamp(metadata['as_of']).strftime('%d %b %Y')} · Planning {start.strftime('%d %b')}–{pd.Timestamp(metadata['forecast_end']).strftime('%d %b %Y')}")
filters=st.columns(2)
with filters[0]:
    store=st.selectbox("Store",sorted(catalog.store_id.unique()),format_func=store_label)
with filters[1]:
    categories=sorted(catalog.loc[catalog.store_id==store,"cat_id"].unique())
    category=st.selectbox("Category",categories,format_func=category_label)
scope=catalog[(catalog.store_id==store)&(catalog.cat_id==category)].copy()
items=overview(scope,history,future)
next_units=items.next_week.sum()
last_units=items.last_week.sum()
metrics=st.columns(3)
metrics[0].metric("Expected sales · next 7 days",f"{next_units:,.0f} units",f"{next_units-last_units:+.0f} vs last week",delta_color="off")
metrics[1].metric("Items with rising sales",int(items.review.sum()),help="Expected sales are at least 20% and 2 units above last week.")
metrics[2].metric("Items in this view",len(items))
st.caption("Selected items · anonymized product names")

left,right=st.columns([1.55,1],gap="large")
with left:
    st.subheader("Items to review")
    label_map=items.set_index("id").display_name.to_dict()
    selected=st.selectbox("Item to review",items.id.tolist(),format_func=lambda sid:label_map[sid])
    visible=items[["display_name","last_week","next_week","note"]].copy()
    visible["last_week"]=visible.last_week.astype(int)
    visible["next_week"]=visible.next_week.round(1)
    visible=visible.rename(columns={"display_name":"Item","last_week":"Sold last week","next_week":"Expected next week","note":"Sales outlook"})
    st.dataframe(visible,hide_index=True,use_container_width=True,height=390)
    export_items=visible.assign(item_code=items.item_id.to_numpy(),original_department_code=items.dept_id.to_numpy(),series_id=items.id.to_numpy(),store=store)
    st.download_button("Export category outlook",export_items.to_csv(index=False),"category_outlook.csv","text/csv")
    selected_item=items[items.id==selected].iloc[0]
    selected_forecast=future[future.id==selected].sort_values("date")
    selected_history=history[history.id==selected].sort_values("date")
    st.subheader("Sales outlook")
    blocks=[]
    for frame,value,label in [(selected_history,"units","Sold"),(selected_forecast,"prediction","Expected")]:
        frame=frame.copy()
        frame["week"]=((frame.date-start).dt.days//7)
        weekly=frame.groupby("week",observed=True)[value].sum()
        for week,units in weekly.items():
            if -4<=week<=3:
                blocks.append({"week":start+pd.Timedelta(days=int(week)*7),"units":float(units),"kind":label})
    chart=pd.DataFrame(blocks)
    fig=go.Figure()
    for kind,color in [("Sold","#b8beb1"),("Expected","#176a59")]:
        part=chart[chart.kind==kind]
        fig.add_bar(x=part.week,y=part.units,name=kind,marker_color=color,
                    hovertemplate="Week of %{x|%d %b}<br>%{y:.1f} units<extra>"+kind+"</extra>")
    fig.update_layout(height=285,paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=0,r=0,t=10,b=0),font=dict(color="#20332f",family="Segoe UI"),
        legend=dict(orientation="h",y=1.12,x=0),bargap=.25,
        xaxis=dict(title="Week starting",tickformat="%d %b",showgrid=False),
        yaxis=dict(title="Units",gridcolor="#dedfd7",rangemode="tozero"))
    st.plotly_chart(fig,use_container_width=True,config={"displayModeBar":False})

with right:
    with st.container(border=True):
        st.subheader("Draft a stock plan")
        st.write(f"**{selected_item.display_name}**")
        st.caption(store_label(store)+" · "+category_label(category))
        stock=st.number_input("Units on hand",min_value=0,value=None,step=1,placeholder="Enter your stock count",
                              help="Enter your count; inventory is not connected.",key=f"stock_{selected}")
        pending=st.number_input("Units already on order",min_value=0,value=0,step=1,
                                help="Only include units expected to arrive by the next delivery.",key=f"incoming_{selected}")
        lead=st.number_input("Days until the next delivery",min_value=1,max_value=21,value=7,step=1,key=f"lead_{selected}")
        extra=st.checkbox("Add extra cover for higher sales",value=False,
                           help="Adds a buffer for forecast error; may increase leftover stock.",key=f"cover_{selected}")
        recent=selected_history[selected_history.date>pd.Timestamp(metadata["as_of"])-pd.Timedelta(days=28)].units.mean()
        q=float(buffers.loc[buffers.lead_days==lead,"scaled_buffer"].iloc[0])
        extra_units=q*max(float(recent),1)*(lead+7) if extra else 0
        st.caption(f"Planning period: {lead} days to delivery + 7 days to the next review.")
        expected=float(selected_forecast.prediction.iloc[:lead+7].sum())
        st.metric(f"Expected sales · next {lead+7} days",f"{expected:,.1f} units")
        if stock is None:
            st.info("Enter stock on hand to calculate a top-up.")
        else:
            plan=draft_order(selected_forecast.prediction,stock,pending,int(lead),extra_units)
            st.metric("Draft top-up",f"{plan['top_up']:,} {'unit' if plan['top_up']==1 else 'units'}")
            st.caption(f"{plan['target_stock']} units of planned cover − {stock} on hand − {pending} already ordered.")
            if plan["check_delivery"]:
                st.warning(f"Expected sales before delivery are about {plan['before_delivery']:.1f} units. Check whether incoming stock will arrive sooner.")
            if extra:
                st.caption(f"Includes {extra_units:.1f} units of extra cover.")
            if not plan["top_up"]:
                st.success("No top-up in this scenario.")
            export=pd.DataFrame([dict(item_label=selected_item.display_name,item_code=selected_item.item_id,series_id=selected,store=store,
                category=category,original_department_code=selected_item.dept_id,
                as_of=metadata["as_of"],on_hand=stock,on_order=pending,delivery_days=lead,
                review_days=7,extra_cover_enabled=extra,**plan)])
            st.download_button("Export draft stock plan",export.to_csv(index=False),"draft_stock_plan.csv","text/csv")
        st.caption("Draft only · no order is placed")

with st.expander("Data details"):
    st.caption("Historical Walmart M5 sales · selected items · no live inventory")
    st.caption(f"Selected item code: {selected_item.item_id} · Original subgroup: {selected_item.dept_id} · Store code: {store}")

