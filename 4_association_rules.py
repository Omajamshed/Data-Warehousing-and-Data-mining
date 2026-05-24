"""
=============================================================
DATA MINING - ASSOCIATION RULE MINING
Dataset: Data_restaurant.xlsx
Goal: Discover which menu items are frequently ordered together
      using the Apriori algorithm and generate association rules.
=============================================================
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import warnings
warnings.filterwarnings("ignore")

# mlxtend is required: pip install mlxtend
try:
    from mlxtend.frequent_patterns import apriori, association_rules
    from mlxtend.preprocessing import TransactionEncoder
except ImportError:
    raise SystemExit(
        "mlxtend is not installed. Run:  pip install mlxtend"
    )

# ------------------------------------------------------------------
# 1. LOAD DATA
# ------------------------------------------------------------------
df = pd.read_excel("Data_restaurant.xlsx")

print("=" * 55)
print("ASSOCIATION RULE MINING - Restaurant Order Data")
print("=" * 55)
print(f"\nRaw shape: {df.shape}")
print("\nUnique items:", df["Item_Name"].nunique())
print("Item frequency:")
print(df["Item_Name"].value_counts())

# ------------------------------------------------------------------
# 2. BUILD TRANSACTION TABLE
#    Each Customer_ID = one transaction containing all items they ordered
# ------------------------------------------------------------------
transactions = (
    df.groupby("Customer_ID")["Item_Name"]
      .apply(list)
      .tolist()
)

print(f"\nTotal transactions (unique customers): {len(transactions)}")
print("Sample transaction:", transactions[0])

# One-hot encode
te = TransactionEncoder()
te_array = te.fit_transform(transactions)
basket_df = pd.DataFrame(te_array, columns=te.columns_)

print("\nBasket matrix shape:", basket_df.shape)
print(basket_df.head())

# ------------------------------------------------------------------
# 3. FREQUENT ITEMSETS (APRIORI)
# ------------------------------------------------------------------
print("\n" + "-" * 40)
print("FREQUENT ITEMSETS — Apriori Algorithm")
print("-" * 40)

min_support = 0.05   # 5% of customers
frequent_itemsets = apriori(
    basket_df, min_support=min_support, use_colnames=True
)
frequent_itemsets["length"] = frequent_itemsets["itemsets"].apply(len)
frequent_itemsets.sort_values("support", ascending=False, inplace=True)
frequent_itemsets.reset_index(drop=True, inplace=True)

print(f"\nTotal frequent itemsets (min_support={min_support}): {len(frequent_itemsets)}")
print(frequent_itemsets.to_string())

# Support bar chart for single items
singletons = frequent_itemsets[frequent_itemsets["length"] == 1].copy()
singletons["item"] = singletons["itemsets"].apply(lambda x: list(x)[0])
singletons.sort_values("support", ascending=True, inplace=True)

plt.figure(figsize=(8, 5))
plt.barh(singletons["item"], singletons["support"], color="steelblue")
plt.xlabel("Support (fraction of customers)")
plt.title("Frequent Single Items — Support")
plt.tight_layout()
plt.savefig("association_item_support.png", dpi=150)
plt.close()
print("Saved: association_item_support.png")

# ------------------------------------------------------------------
# 4. ASSOCIATION RULES
# ------------------------------------------------------------------
print("\n" + "-" * 40)
print("ASSOCIATION RULES")
print("-" * 40)

rules = association_rules(
    frequent_itemsets, metric="confidence", min_threshold=0.5
)
rules.sort_values("lift", ascending=False, inplace=True)
rules.reset_index(drop=True, inplace=True)

rules["antecedents_str"] = rules["antecedents"].apply(lambda x: ", ".join(sorted(x)))
rules["consequents_str"] = rules["consequents"].apply(lambda x: ", ".join(sorted(x)))

print(f"\nTotal rules generated: {len(rules)}")
display_cols = [
    "antecedents_str", "consequents_str",
    "support", "confidence", "lift"
]
print("\nTop 20 rules by Lift:")
print(rules[display_cols].head(20).to_string(index=True))

# ------------------------------------------------------------------
# 5. VISUALISATIONS
# ------------------------------------------------------------------

# --- Support vs Confidence scatter, coloured by Lift ---
plt.figure(figsize=(8, 6))
scatter = plt.scatter(
    rules["support"],
    rules["confidence"],
    c=rules["lift"],
    cmap="YlOrRd",
    s=80,
    alpha=0.8,
    edgecolors="grey",
    linewidths=0.4
)
plt.colorbar(scatter, label="Lift")
plt.xlabel("Support")
plt.ylabel("Confidence")
plt.title("Association Rules — Support vs Confidence (colour = Lift)")
plt.tight_layout()
plt.savefig("association_scatter.png", dpi=150)
plt.close()
print("Saved: association_scatter.png")

# --- Top-10 rules by Lift — horizontal bar ---
top10 = rules.head(10).copy()
top10["rule"] = top10["antecedents_str"] + "  →  " + top10["consequents_str"]
top10.sort_values("lift", ascending=True, inplace=True)

plt.figure(figsize=(10, 6))
bars = plt.barh(top10["rule"], top10["lift"], color="coral")
plt.xlabel("Lift")
plt.title("Top-10 Association Rules by Lift")
for bar, conf in zip(bars, top10["confidence"]):
    plt.text(
        bar.get_width() + 0.01, bar.get_y() + bar.get_height() / 2,
        f"conf={conf:.2f}", va="center", fontsize=8
    )
plt.tight_layout()
plt.savefig("association_top10_lift.png", dpi=150)
plt.close()
print("Saved: association_top10_lift.png")

# ------------------------------------------------------------------
# 6. INTERPRETATION GUIDE
# ------------------------------------------------------------------
print("\n" + "=" * 55)
print("KEY METRICS EXPLAINED")
print("=" * 55)
print(
    "  Support    : P(A ∩ B)  — how often both items appear together\n"
    "  Confidence : P(B | A)  — how often B is bought when A is bought\n"
    "  Lift       : confidence / P(B)\n"
    "               > 1 means A and B are positively correlated\n"
    "               = 1 means independent\n"
    "               < 1 means negatively correlated\n"
)

if len(rules) > 0:
    best = rules.iloc[0]
    print("Best rule by Lift:")
    print(
        f"  {best['antecedents_str']}  →  {best['consequents_str']}\n"
        f"  Support={best['support']:.3f}  "
        f"Confidence={best['confidence']:.3f}  "
        f"Lift={best['lift']:.3f}"
    )

# Save full rules table
rules[display_cols].to_csv("association_rules_output.csv", index=False)
print("\nFull rules saved: association_rules_output.csv")
