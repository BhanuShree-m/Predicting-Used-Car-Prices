"""Run this script as a lightweight EDA companion, or copy cells into a notebook."""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from src.data import load_clean_data
import matplotlib.pyplot as plt
df = load_clean_data()
print('Shape:', df.shape)
print(df[['Price_INR','Kilometer','ModelYear']].describe().round(2))
print('\nMissing values:')
print(df.isna().sum().sort_values(ascending=False).head(10))
fig, ax = plt.subplots(figsize=(7, 4))
ax.hist(df['Price_INR'], bins=30, edgecolor='white')
ax.set(title='Used-car listing price distribution', xlabel='Price (INR)', ylabel='Listings')
fig.tight_layout()
(ROOT / 'reports' / 'figures' / 'eda_price_distribution.png').parent.mkdir(parents=True, exist_ok=True)
fig.savefig(ROOT / 'reports' / 'figures' / 'eda_price_distribution.png', dpi=150)
plt.close(fig)
