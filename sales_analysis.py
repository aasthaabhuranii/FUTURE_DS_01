# ============================================================
# FUTURE_DS_01 - Business Sales Performance Analytics
# Future Interns | Data Science & Analytics Track
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# ── Style ────────────────────────────────────────────────────
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("Set2")
COLORS = ['#4C72B0','#DD8452','#55A868','#C44E52','#8172B2','#937860']

# ============================================================
# 1. GENERATE SAMPLE SALES DATASET
# ============================================================
np.random.seed(42)
n = 500

regions     = ['North', 'South', 'East', 'West', 'Central']
categories  = ['Electronics', 'Clothing', 'Furniture', 'Groceries', 'Sports']
products    = {
    'Electronics': ['Laptop', 'Phone', 'Tablet', 'Headphones', 'Camera'],
    'Clothing':    ['T-Shirt', 'Jeans', 'Jacket', 'Dress', 'Shoes'],
    'Furniture':   ['Chair', 'Table', 'Sofa', 'Bed', 'Shelf'],
    'Groceries':   ['Fruits', 'Vegetables', 'Dairy', 'Snacks', 'Beverages'],
    'Sports':      ['Cricket Bat', 'Football', 'Yoga Mat', 'Dumbbells', 'Cycle'],
}

cat_col      = np.random.choice(categories, n)
product_col  = [np.random.choice(products[c]) for c in cat_col]
region_col   = np.random.choice(regions, n)
dates        = [datetime(2024, 1, 1) + timedelta(days=int(x))
                for x in np.random.randint(0, 365, n)]

base_price = {'Electronics':800,'Clothing':60,'Furniture':350,'Groceries':25,'Sports':120}
unit_price = [base_price[c] * np.random.uniform(0.8, 1.3) for c in cat_col]
quantity   = np.random.randint(1, 20, n)
discount   = np.random.uniform(0, 0.25, n)
revenue    = [p * q * (1 - d) for p, q, d in zip(unit_price, quantity, discount)]

df = pd.DataFrame({
    'Date': dates, 'Region': region_col, 'Category': cat_col,
    'Product': product_col, 'Unit_Price': np.round(unit_price, 2),
    'Quantity': quantity, 'Discount': np.round(discount, 2),
    'Revenue': np.round(revenue, 2)
})
df['Month']  = df['Date'].apply(lambda d: d.strftime('%b'))
df['Month_Num'] = df['Date'].apply(lambda d: d.month)
df['Quarter'] = df['Date'].apply(lambda d: f"Q{(d.month-1)//3+1}")

print("=" * 55)
print("   BUSINESS SALES PERFORMANCE ANALYTICS")
print("=" * 55)
print(f"\n📦 Dataset Shape : {df.shape[0]} rows × {df.shape[1]} cols")
print(df.head())

# ============================================================
# 2. KEY KPIs
# ============================================================
total_revenue  = df['Revenue'].sum()
total_orders   = len(df)
avg_order_val  = df['Revenue'].mean()
total_units    = df['Quantity'].sum()
avg_discount   = df['Discount'].mean() * 100

print("\n" + "=" * 55)
print("   📊 KEY PERFORMANCE INDICATORS")
print("=" * 55)
print(f"  Total Revenue      : ₹{total_revenue:,.0f}")
print(f"  Total Orders       : {total_orders:,}")
print(f"  Avg Order Value    : ₹{avg_order_val:,.0f}")
print(f"  Total Units Sold   : {total_units:,}")
print(f"  Avg Discount Given : {avg_discount:.1f}%")

# ============================================================
# 3. ANALYSIS
# ============================================================
# Monthly revenue
monthly = (df.groupby(['Month_Num','Month'])['Revenue']
             .sum().reset_index()
             .sort_values('Month_Num'))

# Category revenue
cat_rev = df.groupby('Category')['Revenue'].sum().sort_values(ascending=False)

# Top 10 products
top_products = df.groupby('Product')['Revenue'].sum().sort_values(ascending=False).head(10)

# Regional revenue
regional = df.groupby('Region')['Revenue'].sum().sort_values(ascending=False)

# Quarterly
quarterly = df.groupby('Quarter')['Revenue'].sum()

# ============================================================
# 4. DASHBOARD (6-panel figure)
# ============================================================
fig, axes = plt.subplots(2, 3, figsize=(18, 11))
fig.suptitle('📊 Business Sales Performance Dashboard – 2024\nFuture Interns | DS Task 1',
             fontsize=16, fontweight='bold', y=1.01)

# Panel 1 – Monthly Revenue Trend
ax = axes[0, 0]
ax.plot(monthly['Month'], monthly['Revenue']/1e3, marker='o',
        color=COLORS[0], linewidth=2.5, markersize=7)
ax.fill_between(monthly['Month'], monthly['Revenue']/1e3, alpha=0.15, color=COLORS[0])
ax.set_title('Monthly Revenue Trend', fontweight='bold')
ax.set_xlabel('Month'); ax.set_ylabel('Revenue (₹ Thousands)')
ax.tick_params(axis='x', rotation=45)

# Panel 2 – Revenue by Category
ax = axes[0, 1]
bars = ax.bar(cat_rev.index, cat_rev.values/1e3, color=COLORS[:len(cat_rev)], edgecolor='white')
ax.set_title('Revenue by Category', fontweight='bold')
ax.set_ylabel('Revenue (₹ Thousands)')
ax.tick_params(axis='x', rotation=30)
for bar in bars:
    ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.5,
            f'₹{bar.get_height():.0f}K', ha='center', va='bottom', fontsize=8)

# Panel 3 – Top 10 Products
ax = axes[0, 2]
top_products.plot(kind='barh', ax=ax, color=COLORS[2], edgecolor='white')
ax.set_title('Top 10 Products by Revenue', fontweight='bold')
ax.set_xlabel('Revenue (₹)')
ax.invert_yaxis()

# Panel 4 – Regional Performance
ax = axes[1, 0]
wedges, texts, autotexts = ax.pie(regional.values, labels=regional.index,
                                   autopct='%1.1f%%', colors=COLORS,
                                   startangle=90, pctdistance=0.82)
for at in autotexts: at.set_fontsize(9)
ax.set_title('Revenue by Region', fontweight='bold')

# Panel 5 – Quarterly Revenue
ax = axes[1, 1]
quarterly.plot(kind='bar', ax=ax, color=COLORS[3], edgecolor='white', width=0.5)
ax.set_title('Quarterly Revenue Comparison', fontweight='bold')
ax.set_ylabel('Revenue (₹)')
ax.set_xlabel('Quarter')
ax.tick_params(axis='x', rotation=0)

# Panel 6 – KPI Summary
ax = axes[1, 2]
ax.axis('off')
kpi_data = [
    ['Total Revenue',    f'₹{total_revenue:,.0f}'],
    ['Total Orders',     f'{total_orders:,}'],
    ['Avg Order Value',  f'₹{avg_order_val:,.0f}'],
    ['Units Sold',       f'{total_units:,}'],
    ['Avg Discount',     f'{avg_discount:.1f}%'],
    ['Top Category',     cat_rev.idxmax()],
    ['Top Region',       regional.idxmax()],
    ['Best Quarter',     quarterly.idxmax()],
]
table = ax.table(cellText=kpi_data, colLabels=['Metric','Value'],
                 cellLoc='center', loc='center', bbox=[0,0,1,1])
table.auto_set_font_size(False); table.set_fontsize(10)
table.auto_set_column_width([0, 1])
for (r, c), cell in table.get_celld().items():
    if r == 0:
        cell.set_facecolor('#4C72B0'); cell.set_text_props(color='white', fontweight='bold')
    elif r % 2 == 0:
        cell.set_facecolor('#EEF2F7')
ax.set_title('KPI Summary', fontweight='bold', pad=10)

plt.tight_layout()
plt.savefig('FUTURE_DS_01_dashboard.png', dpi=150, bbox_inches='tight')
plt.show()
print("\n✅ Dashboard saved as FUTURE_DS_01_dashboard.png")

# ============================================================
# 5. INSIGHTS & RECOMMENDATIONS
# ============================================================
print("\n" + "=" * 55)
print("   💡 KEY INSIGHTS & RECOMMENDATIONS")
print("=" * 55)

best_month   = monthly.loc[monthly['Revenue'].idxmax(), 'Month']
worst_month  = monthly.loc[monthly['Revenue'].idxmin(), 'Month']
top_cat      = cat_rev.idxmax()
bottom_cat   = cat_rev.idxlast() if hasattr(cat_rev,'idxlast') else cat_rev.idxmin()
top_region   = regional.idxmax()
top_product  = top_products.idxmax()

print(f"\n📈 INSIGHTS:")
print(f"  1. {top_cat} is the highest-revenue category (₹{cat_rev[top_cat]:,.0f})")
print(f"  2. {top_region} region leads in sales performance")
print(f"  3. {best_month} was the best performing month")
print(f"  4. {worst_month} had the lowest revenue — needs attention")
print(f"  5. '{top_product}' is the single best-selling product")

print(f"\n🎯 RECOMMENDATIONS:")
print(f"  1. Increase inventory & marketing for {top_cat} — highest demand")
print(f"  2. Run targeted promotions in low-performing regions")
print(f"  3. Investigate {worst_month} dip — seasonal or operational issue?")
print(f"  4. Upsell bundling strategies for top products")
print(f"  5. Reduce discount rate (avg {avg_discount:.1f}%) to protect margins")

print("\n✅ Task 1 Complete | Repo: FUTURE_DS_01")