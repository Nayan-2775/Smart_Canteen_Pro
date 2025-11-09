# Dependencies:
# pip install streamlit pandas plotly openpyxl xlsxwriter scikit-learn

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import io
from datetime import datetime, timedelta

# optional ML import
try:
    from sklearn.linear_model import LinearRegression
except Exception:
    LinearRegression = None

st.set_page_config(page_title="Smart Canteen Analytics — PRO", layout="wide", initial_sidebar_state="expanded")

# ---------------- Helpers (loading / normalize / infer) ----------------
def normalize_cols(df):
    df = df.copy()
    df.columns = [str(c).strip().lower().replace(" ", "_").replace(".", "_") for c in df.columns]
    return df

def find_col(cols, keywords):
    for k in keywords:
        for c in cols:
            if k in c:
                return c
    return None

def infer_item_id_column(df):
    cols = list(df.columns)
    for prefer in ("item_id","itemid","id"):
        for c in cols:
            if str(c).lower().strip() == prefer:
                return c
    candidates = [c for c in cols if any(k in str(c).lower() for k in ["item", "id", "code", "sku"])]
    if candidates:
        return candidates[0]
    return cols[0] if cols else None

def load_and_prepare(sales_df, menu_df, show_warnings=True):
    # normalize copied originals for diagnostics
    raw_sales_cols = list(sales_df.columns)
    raw_menu_cols = list(menu_df.columns)

    sales = normalize_cols(sales_df)
    menu = normalize_cols(menu_df)

    # diagnostics in sidebar
    st.sidebar.markdown("**Detected columns (raw)**")
    st.sidebar.write("Sales:", raw_sales_cols)
    st.sidebar.write("Menu:", raw_menu_cols)

    # heuristic rename
    s_cols = sales.columns.tolist()
    sales_date_col = find_col(s_cols, ["date", "day", "transaction_date", "sales_date", "order_date"])
    sales_item_col = find_col(s_cols, ["item_id","itemid","item","id","product_id"])
    sales_qty_col  = find_col(s_cols, ["quantity","qty","qnty","sold"])
    sales_total_col= find_col(s_cols, ["total_amount","total","amount","revenue","order_value"])
    sales_student_col = find_col(s_cols, ["student_id","studentid","stud_id","customer_id","customer","buyer"])

    m_cols = menu.columns.tolist()
    menu_item_col = find_col(m_cols, ["item_id","itemid","item","id","code","sku"])
    menu_name_col = find_col(m_cols, ["item_name","name","item_name","item","product_name"])
    menu_cat_col  = find_col(m_cols, ["category","cat","type","group"])
    menu_price_col= find_col(m_cols, ["price","selling_price","sell_price","mrp","rate"])
    menu_cost_col = find_col(m_cols, ["cost","cost_price","procure_cost","costprice"])

    # rename if found
    if sales_date_col: sales = sales.rename(columns={sales_date_col: "date"})
    if sales_item_col: sales = sales.rename(columns={sales_item_col: "item_id"})
    if sales_qty_col:  sales = sales.rename(columns={sales_qty_col: "quantity"})
    if sales_total_col:sales = sales.rename(columns={sales_total_col: "total_amount"})
    if sales_student_col: sales = sales.rename(columns={sales_student_col: "student_id"})

    if menu_item_col: menu = menu.rename(columns={menu_item_col: "item_id"})
    if menu_name_col: menu = menu.rename(columns={menu_name_col: "item_name"})
    if menu_cat_col:  menu = menu.rename(columns={menu_cat_col: "category"})
    if menu_price_col:menu = menu.rename(columns={menu_price_col: "price"})
    if menu_cost_col: menu = menu.rename(columns={menu_cost_col: "cost"})

    # infer item_id if missing
    if 'item_id' not in sales.columns:
        inferred = infer_item_id_column(sales)
        if show_warnings: st.warning(f"Inferred sales item id column '{inferred}' → renaming to 'item_id'")
        sales = sales.rename(columns={inferred: 'item_id'})
    if 'item_id' not in menu.columns:
        inferred = infer_item_id_column(menu)
        if show_warnings: st.warning(f"Inferred menu item id column '{inferred}' → renaming to 'item_id'")
        menu = menu.rename(columns={inferred: 'item_id'})

    # ensure date
    if "date" in sales.columns:
        sales['date'] = pd.to_datetime(sales['date'], errors='coerce')
    else:
        sales['date'] = pd.to_datetime(datetime.today().date())

    # quantity default
    sales['quantity'] = pd.to_numeric(sales.get('quantity', pd.Series([1]*len(sales))), errors='coerce').fillna(1).astype(int)

    # price/cost numeric
    if 'price' in menu.columns:
        menu['price'] = pd.to_numeric(menu['price'], errors='coerce')
    else:
        menu['price'] = np.nan
    if 'cost' in menu.columns:
        menu['cost'] = pd.to_numeric(menu['cost'], errors='coerce')
    else:
        menu['cost'] = np.nan

    # merge safe columns
    merge_cols = [c for c in ['item_id','item_name','category','price','cost'] if c in menu.columns]
    merged = pd.merge(sales, menu[merge_cols], on='item_id', how='left')

    # fallback price from sales row
    if (('price' not in merged.columns) or merged['price'].isna().all()) and ('price' in sales.columns):
        merged['price'] = pd.to_numeric(sales['price'], errors='coerce')

    # ensure total_amount present and compute if needed
    if 'total_amount' in merged.columns:
        merged['total_amount'] = pd.to_numeric(merged['total_amount'], errors='coerce')
    else:
        merged['total_amount'] = np.nan
    mask = merged['total_amount'].isna() | (merged['total_amount'] == 0)
    merged.loc[mask, 'total_amount'] = (merged.loc[mask, 'quantity'].fillna(0) * merged.loc[mask, 'price'].fillna(0)).astype(float)

    # finalize cleaning
    merged['total_amount'] = merged['total_amount'].fillna(0).astype(float)
    merged['quantity'] = pd.to_numeric(merged['quantity'], errors='coerce').fillna(0).astype(int).clip(lower=0)
    merged['category'] = merged.get('category', pd.Series(['unknown']*len(merged))).fillna('unknown').astype(str).str.lower()
    if 'item_name' not in merged.columns:
        merged['item_name'] = merged['item_id'].astype(str)

    # margin if possible
    if 'cost' in merged.columns and not merged['cost'].isna().all():
        merged['margin'] = (merged['price'].fillna(0) - merged['cost'].fillna(0)) * merged['quantity']
    else:
        merged['margin'] = np.nan

    # time/hour extraction if time column present
    time_col = find_col(list(sales.columns), ["time","order_time","txn_time","timestamp"])
    if time_col and time_col in sales.columns:
        try:
            sales['time_only'] = pd.to_datetime(sales[time_col], errors='coerce').dt.time
            sales['hour'] = pd.to_datetime(sales[time_col], errors='coerce').dt.hour
            # re-merge hour into merged using index alignment
            merged = merged.reset_index(drop=True)
            sales_idx = sales.reset_index(drop=True)
            # best-effort: append hour if lengths match, else left-merge on item_id+date
            if len(sales_idx) == len(merged):
                merged['hour'] = sales_idx['hour']
            else:
                merged = merged.merge(sales[['item_id','date','hour']], on=['item_id','date'], how='left')
        except Exception:
            merged['hour'] = np.nan
    else:
        if 'hour' not in merged.columns:
            merged['hour'] = np.nan

    # create sale_id if missing to form baskets
    if 'sale_id' not in merged.columns:
        if 'student_id' in merged.columns:
            merged['sale_id'] = merged['date'].dt.strftime('%Y%m%d') + "_" + merged['student_id'].astype(str)
        else:
            merged['sale_id'] = merged['date'].dt.strftime('%Y%m%d') + "_" + (merged.groupby('date').cumcount()+1).astype(str)

    return merged

# ---------------- Association rules / recommender ----------------
def build_transactions(df):
    tx = df.groupby('sale_id')['item_id'].apply(lambda items: list(items.astype(str))).tolist()
    return tx

def pair_recommendations(transactions):
    from collections import defaultdict
    n_tx = len(transactions)
    item_count = defaultdict(int)
    pair_count = defaultdict(int)
    for items in transactions:
        unique = set(items)
        for it in unique:
            item_count[it] += 1
        unique_list = sorted(unique)
        for i in range(len(unique_list)):
            for j in range(i+1, len(unique_list)):
                a = unique_list[i]; b = unique_list[j]
                pair_count[(a,b)] += 1
    rows = []
    for (a,b), cnt in pair_count.items():
        support = cnt / n_tx
        conf_ab = cnt / item_count[a] if item_count[a] else 0
        conf_ba = cnt / item_count[b] if item_count[b] else 0
        supp_a = item_count[a]/n_tx
        supp_b = item_count[b]/n_tx
        lift = (support / (supp_a * supp_b)) if (supp_a*supp_b) > 0 else np.nan
        rows.append({'item_a':a, 'item_b':b, 'count':cnt, 'support':support, 'conf_a_to_b':conf_ab, 'conf_b_to_a':conf_ba, 'lift':lift})
    pairs_df = pd.DataFrame(rows)
    if pairs_df.empty:
        return pairs_df
    pairs_df = pairs_df.sort_values(['lift','support','count'], ascending=[False, False, False])
    return pairs_df

def recommend_for_item(item_id, pairs_df, top_k=5):
    df = pairs_df[(pairs_df['item_a']==str(item_id)) | (pairs_df['item_b']==str(item_id))].copy()
    if df.empty:
        return pd.DataFrame()
    df['score'] = df['lift'].fillna(0) * df[['conf_a_to_b','conf_b_to_a']].max(axis=1)
    df = df.sort_values('score', ascending=False)
    df['recommended_item'] = df.apply(lambda r: r['item_b'] if r['item_a']==str(item_id) else r['item_a'], axis=1)
    return df[['recommended_item','count','support','conf_a_to_b','conf_b_to_a','lift']].head(top_k)

# ---------------- Forecast helper ----------------
def forecast_item_quantity(daily_qty_df, days_ahead=7):
    daily_qty_df = daily_qty_df.sort_values('date').dropna(subset=['quantity'])
    if daily_qty_df.empty:
        return pd.DataFrame()
    if LinearRegression is not None and len(daily_qty_df) >= 3:
        X = (daily_qty_df['date'] - daily_qty_df['date'].min()).dt.days.values.reshape(-1,1)
        y = daily_qty_df['quantity'].values
        model = LinearRegression()
        model.fit(X,y)
        last_day = daily_qty_df['date'].max()
        future_days = [(last_day + timedelta(days=i+1)) for i in range(days_ahead)]
        Xf = np.array([(d - daily_qty_df['date'].min()).days for d in future_days]).reshape(-1,1)
        ypred = model.predict(Xf)
        ypred = np.where(ypred<0,0,ypred)
        return pd.DataFrame({'date':future_days,'predicted_quantity':ypred})
    else:
        window = min(7, len(daily_qty_df))
        mean_qty = daily_qty_df['quantity'].tail(window).mean() if window>0 else 0
        last_day = daily_qty_df['date'].max()
        future_days = [(last_day + timedelta(days=i+1)) for i in range(days_ahead)]
        preds = [mean_qty]*days_ahead
        return pd.DataFrame({'date':future_days,'predicted_quantity':preds})

# ---------------- Excel export helper ----------------
def create_excel_bytes(summaries: dict):
    output = io.BytesIO()
    for engine in ('xlsxwriter','openpyxl'):
        try:
            with pd.ExcelWriter(output, engine=engine) as writer:
                for sheet_name, df in summaries.items():
                    try:
                        df.to_excel(writer, sheet_name=sheet_name[:31], index=False)
                    except Exception:
                        pd.DataFrame({}).to_excel(writer, sheet_name=sheet_name[:31], index=False)
            break
        except ModuleNotFoundError:
            continue
    return output.getvalue()

# ---------------- UI & Inputs ----------------
st.sidebar.title("Data Input & Filters")
use_sample = st.sidebar.checkbox("Use sample CSVs from /mnt/data if available", value=True)
uploaded_sales = st.sidebar.file_uploader("Upload sales CSV", type=['csv','xlsx'])
uploaded_menu  = st.sidebar.file_uploader("Upload menu CSV", type=['csv','xlsx'])

sales_df = None; menu_df = None
if uploaded_sales:
    try:
        sales_df = pd.read_excel(uploaded_sales) if str(uploaded_sales.name).lower().endswith('.xlsx') else pd.read_csv(uploaded_sales)
    except Exception as e:
        st.sidebar.error(f"Error reading sales: {e}")
if uploaded_menu:
    try:
        menu_df = pd.read_excel(uploaded_menu) if str(uploaded_menu.name).lower().endswith('.xlsx') else pd.read_csv(uploaded_menu)
    except Exception as e:
        st.sidebar.error(f"Error reading menu: {e}")

if sales_df is None and menu_df is None and use_sample:
    try:
        sales_df = pd.read_csv("/mnt/data/Datasets - sales_2025_11_01.csv.csv")
        st.sidebar.info("Loaded sample sales from /mnt/data")
    except Exception:
        pass
    try:
        menu_df = pd.read_csv("/mnt/data/Datasets - menu.csv.csv")
        st.sidebar.info("Loaded sample menu from /mnt/data")
    except Exception:
        pass

if sales_df is None:
    st.sidebar.warning("Upload sales CSV or place sample at /mnt/data.")
if menu_df is None:
    st.sidebar.warning("Upload menu CSV or place sample at /mnt/data.")

# ---------------- Main App ----------------
if sales_df is not None and menu_df is not None:
    st.title("Smart Canteen Analytics — PRO")
    merged = load_and_prepare(sales_df, menu_df)
    if merged is None:
        st.stop()

    # Date range
    min_date = merged['date'].min()
    max_date = merged['date'].max()
    if pd.isna(min_date): min_date = pd.to_datetime(datetime.today().date())
    if pd.isna(max_date): max_date = pd.to_datetime(datetime.today().date())
    st.sidebar.markdown("### Date range")
    date_range = st.sidebar.date_input("Select range", value=(min_date.date(), max_date.date()))
    if isinstance(date_range, tuple) and len(date_range)==2:
        start_date, end_date = pd.to_datetime(date_range[0]), pd.to_datetime(date_range[1])
    else:
        start_date = pd.to_datetime(date_range); end_date = start_date

    # Slicers: category, item search, customer type if present, hour range
    categories = merged['category'].dropna().unique().tolist()
    categories = sorted([str(x) for x in categories if str(x) != 'nan'])
    sel_cats = st.sidebar.multiselect("Category (multi)", options=categories, default=categories if categories else None)

    # item search & multi-select
    item_map = merged[['item_id','item_name']].drop_duplicates().assign(item_display=lambda d: d['item_name'].astype(str) + " (" + d['item_id'].astype(str) + ")")
    item_options = item_map['item_display'].tolist()
    sel_items_disp = st.sidebar.multiselect("Select items (optional)", options=item_options, default=None)
    sel_item_ids = [s.split('(')[-1].strip(')') for s in sel_items_disp] if sel_items_disp else None

    # customer type (if exists)
    cust_cols = [c for c in merged.columns if any(k in c for k in ['customer','buyer','customer_type','role','type'])]
    sel_customer_type = None
    if cust_cols:
        ct_col = cust_cols[0]
        cust_vals = merged[ct_col].dropna().unique().tolist()
        sel_customer_type = st.sidebar.multiselect("Customer type", options=cust_vals, default=None)

    # hour range slider if hours present
    if merged['hour'].notna().any():
        min_h = int(np.nanmin(merged['hour'].dropna().astype(int)))
        max_h = int(np.nanmax(merged['hour'].dropna().astype(int)))
        hour_range = st.sidebar.slider("Hour range (0-23)", min_value=0, max_value=23, value=(min_h, max_h))
    else:
        hour_range = None

    # Apply filters
    mask = (merged['date'] >= start_date) & (merged['date'] <= end_date)
    if sel_cats:
        mask = mask & (merged['category'].isin(sel_cats))
    if sel_item_ids:
        mask = mask & (merged['item_id'].astype(str).isin(sel_item_ids))
    if sel_customer_type and cust_cols:
        mask = mask & (merged[ct_col].isin(sel_customer_type))
    if hour_range:
        mask = mask & merged['hour'].between(hour_range[0], hour_range[1], inclusive="both")

    df = merged.loc[mask].copy()
    if df.empty:
        st.warning("No records after applying filters. Adjust slicers.")
        st.stop()

    # Aggregations & KPIs
    daily_revenue = df.groupby('date', as_index=False)['total_amount'].sum().sort_values('date')
    top_items = df.groupby(['item_id','item_name'], as_index=False)['quantity'].sum().sort_values('quantity', ascending=False).reset_index(drop=True)
    cat_daily = df.groupby(['date','category'], as_index=False)['quantity'].sum()
    veg_nonveg_daily = cat_daily.pivot(index='date', columns='category', values='quantity').fillna(0)
    total_revenue = df['total_amount'].sum()
    transactions = df['sale_id'].nunique() if 'sale_id' in df.columns else len(df)
    unique_items = df['item_id'].nunique()

    # KPI cards
    col1, col2, col3, col4, col5 = st.columns([2,1,1,1,1])
    col1.metric("Total Revenue (selected)", f"₹ {total_revenue:,.0f}")
    col2.metric("Transactions", f"{transactions}")
    col3.metric("Unique Items Sold", f"{unique_items}")
    avg_order_val = df.groupby('sale_id')['total_amount'].sum().mean() if 'sale_id' in df.columns else df['total_amount'].mean()
    col4.metric("Avg Order Value", f"₹ {avg_order_val:,.2f}")
    col5.metric("Avg Qty / Trans", f"{df.groupby('sale_id')['quantity'].sum().mean():.2f}" if 'sale_id' in df.columns else f"{df['quantity'].mean():.2f}")

    # Layout: visual row 1
    st.markdown("### Revenue & Category Overview")
    r1c1, r1c2 = st.columns([2,1])
    # revenue time series with cumulative overlay
    with r1c1:
        fig = go.Figure()
        fig.add_trace(go.Bar(x=daily_revenue['date'], y=daily_revenue['total_amount'], name='Daily Revenue'))
        fig.add_trace(go.Scatter(x=daily_revenue['date'], y=daily_revenue['total_amount'].cumsum(), name='Cumulative', yaxis='y2', mode='lines+markers'))
        fig.update_layout(title="Revenue (daily + cumulative)", xaxis_title="Date", yaxis_title="Revenue", yaxis2=dict(overlaying='y', side='right', title='Cumulative'))
        st.plotly_chart(fig, width='stretch')

    # category breakdown
    with r1c2:
        cat_sum = df.groupby('category', as_index=False)['quantity'].sum().sort_values('quantity', ascending=False)
        fig2 = px.pie(cat_sum, values='quantity', names='category', title="Category share by qty")
        st.plotly_chart(fig2, width='stretch')

    # Layout: visual row 2
    st.markdown("### Top Items & Trends")
    r2c1, r2c2 = st.columns([1,1.2])
    with r2c1:
        top_n = st.slider("Top N items to display", min_value=3, max_value=30, value=10)
        display_top = top_items.head(top_n)
        fig3 = px.bar(display_top, x='quantity', y='item_name', orientation='h', labels={'quantity':'Units'}, title=f"Top {top_n} Items")
        fig3.update_layout(yaxis={'categoryorder':'total ascending'})
        st.plotly_chart(fig3, width='stretch')
        st.dataframe(display_top[['item_name','quantity']].rename(columns={'item_name':'Item','quantity':'Units Sold'}).head(20))

    with r2c2:
        # top item trend selectable
        trend_item = st.selectbox("Choose an item to see daily trend", options=top_items['item_id'].astype(str).tolist(), index=0)
        # FIXED: use list for columns in groupby sum instead of tuple
        trend_df = df[df['item_id'].astype(str)==str(trend_item)].groupby('date', as_index=False)[['quantity','total_amount']].sum().sort_values('date')
        if not trend_df.empty:
            fig4 = px.line(trend_df, x='date', y='quantity', labels={'quantity':'Qty','date':'Date'}, title=f"Daily quantity trend for item {trend_item}")
            st.plotly_chart(fig4, width='stretch')
        else:
            st.info("No data for selected item trend.")

    # Heatmap: hour vs items (if hour exists)
    st.markdown("### Time-based & Basket Analysis")
    h1, h2 = st.columns([1,1])
    with h1:
        if df['hour'].notna().any():
            heat = df.groupby(['hour','item_name'], as_index=False)['quantity'].sum()
            pivot_heat = heat.pivot(index='hour', columns='item_name', values='quantity').fillna(0)
            # show heatmap of top M items only
            topM = int(st.slider("Top M items for heatmap", min_value=3, max_value=20, value=10))
            top_items_for_heat = top_items['item_name'].head(topM).tolist()
            pivot_small = pivot_heat[top_items_for_heat] if set(top_items_for_heat).issubset(pivot_heat.columns) else pivot_heat
            fig_h = go.Figure(data=go.Heatmap(z=pivot_small.values, x=pivot_small.columns, y=pivot_small.index, colorscale='Viridis'))
            fig_h.update_layout(title="Hourly sales heatmap (Qty)", xaxis_title="Item", yaxis_title="Hour")
            st.plotly_chart(fig_h, width='stretch')
        else:
            st.info("No hour/time data available for heatmap.")

    with h2:
        # Basket size distribution (items per sale)
        if 'sale_id' in df.columns:
            basket = df.groupby('sale_id')['item_id'].nunique().reset_index(name='unique_items')
            fig_b = px.histogram(basket, x='unique_items', nbins=10, title="Basket size distribution (unique items per transaction)")
            st.plotly_chart(fig_b, width='stretch')
        else:
            st.info("No sale_id field to compute basket analysis.")

    # Price vs quantity scatter (interest)
    st.markdown("### Price vs Quantity & Order Value Distribution")
    s1, s2 = st.columns([1,1])
    with s1:
        if df['price'].notna().any():
            scatter_df = df.groupby(['item_id','item_name'], as_index=False).agg({'price':'mean','quantity':'sum'}).sort_values('quantity', ascending=False)
            fig_s = px.scatter(scatter_df.head(200), x='price', y='quantity', text='item_name', title="Price vs Total Quantity (per item)", labels={'price':'Avg Price','quantity':'Total Qty'})
            fig_s.update_traces(textposition='top center', marker=dict(size=10))
            st.plotly_chart(fig_s, width='stretch')
        else:
            st.info("Price data missing for scatter.")

    with s2:
        fig_val = px.box(df, y='total_amount', points='outliers', title="Order Value Distribution")
        st.plotly_chart(fig_val, width='stretch')

    # Recommender
    st.subheader("Recommender — Items often bought together")
    transactions = build_transactions(df)
    pairs_df = pair_recommendations(transactions)
    if pairs_df.empty:
        st.info("Insufficient basket/co-occurrence data for recommendations.")
    else:
        st.write("Top pair rules (lift/supp):")
        st.dataframe(pairs_df.head(30))
        chosen = st.selectbox("Get recommendations for item", options=top_items['item_id'].astype(str).tolist())
        recs = recommend_for_item(chosen, pairs_df, top_k=8)
        if not recs.empty:
            id_to_name = dict(top_items[['item_id','item_name']].astype(str).values)
            recs['recommended_item_name'] = recs['recommended_item'].map(id_to_name).fillna(recs['recommended_item'])
            st.table(recs[['recommended_item_name','count','support','conf_a_to_b','lift']].rename(columns={'recommended_item_name':'Recommended Item'}))
        else:
            st.info("No recommendations found for this item.")

    # Forecast & Inventory (compact)
    st.subheader("Forecast & Inventory (quick)")
    f_item = st.selectbox("Forecast item", options=top_items['item_id'].astype(str).tolist(), index=0)
    days = st.slider("Forecast days ahead", min_value=1, max_value=30, value=7)
    item_hist = df[df['item_id'].astype(str)==str(f_item)].groupby('date', as_index=False)['quantity'].sum().reset_index(drop=True)
    if not item_hist.empty:
        fc = forecast_item_quantity(item_hist, days_ahead=days)
        st.line_chart(item_hist.set_index('date')['quantity'].tail(60), width='stretch')
        st.line_chart(fc.set_index('date')['predicted_quantity'], width='stretch')
        st.dataframe(fc)
    else:
        st.info("No history for selected item to forecast.")

    # Margin insights
    st.subheader("Margin / Pricing Insights")
    if 'margin' in df.columns and not df['margin'].isna().all():
        ms = df.groupby(['item_id','item_name'], as_index=False).agg({'margin':'sum','total_amount':'sum','quantity':'sum'})
        ms['margin_per_unit'] = ms['margin'] / ms['quantity'].replace({0:np.nan})
        low = ms.sort_values('margin_per_unit').head(10)
        st.dataframe(low[['item_name','quantity','total_amount','margin_per_unit']].rename(columns={'item_name':'Item','quantity':'Units','total_amount':'Revenue','margin_per_unit':'Margin/Unit'}))
    else:
        st.info("Cost/price needed for margin insights (menu.csv).")

    # Export & raw data
    st.markdown("### Export & Raw Data")
    st.dataframe(df.head(200))
    summaries = {
        'daily_revenue': daily_revenue,
        'top_items': top_items,
        'veg_nonveg_daily': veg_nonveg_daily.reset_index()
    }
    if not pairs_df.empty: summaries['item_pairs'] = pairs_df
    excel_bytes = create_excel_bytes(summaries)
    st.download_button("Download summaries (Excel)", data=excel_bytes, file_name=f"smart_canteen_pro_{start_date.date()}_{end_date.date()}.xlsx", mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
    st.download_button("Download filtered CSV", data=df.to_csv(index=False).encode('utf-8'), file_name=f"filtered_{start_date.date()}_{end_date.date()}.csv", mime="text/csv")

    st.markdown("---")
    st.markdown("PRO features: multiple slicers (category, items, hour), heatmap, richer charts, recommender, forecasting, inventory hints, and margin insights. Customize visuals as needed for your demo.")
else:
    st.title("Smart Canteen Analytics — PRO")
    st.info("Upload sales & menu CSV or enable sample CSVs in the sidebar to get started.")
