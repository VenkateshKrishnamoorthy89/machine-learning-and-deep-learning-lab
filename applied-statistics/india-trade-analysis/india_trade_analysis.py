# -*- coding: utf-8 -*-
"""
Created on Mon Apr  7 22:56:17 2025

@author: Venkatesh Krishnamoorthy
"""

# Imports
import pandas as pd
import matplotlib.pyplot as plt
import warnings

warnings.filterwarnings("ignore")

# Load data
export_df = pd.read_csv('2018-2010_export.csv')
import_df = pd.read_csv('2018-2010_import.csv')

# -----------------------------
# Task 1: Top Ten Export Destinations of India
# -----------------------------
top_export_countries = export_df.groupby('country')['value'].sum().sort_values(ascending=False).head(10)
print("Top 10 Export Destinations:\n", top_export_countries)

# -----------------------------
# Task 2: Top Trading Partners (Exports + Imports)
# -----------------------------
export_by_country = export_df.groupby('country')['value'].sum()
import_by_country = import_df.groupby('country')['value'].sum()

trade_summary = pd.DataFrame({
    'Export Value': export_by_country,
    'Import Value': import_by_country
}).fillna(0)

trade_summary['Total Trade'] = trade_summary['Export Value'] + trade_summary['Import Value']
top_trade_partners = trade_summary.sort_values('Total Trade', ascending=False).head(10)
print("\nTop 10 Trading Partners:\n", top_trade_partners)

# -----------------------------
# Task 3: Trade Deficit Insights
# -----------------------------
trade_summary['Trade Deficit'] = trade_summary['Import Value'] - trade_summary['Export Value']
top_trade_deficit = trade_summary.sort_values('Trade Deficit', ascending=False).head(10)
print("\nTop 10 Trade Deficits:\n", top_trade_deficit)

# -----------------------------
# Task 4: Max Export Value of a Commodity to UK per Year
# -----------------------------
uk_exports = export_df[export_df['country'] == 'U K']
uk_max_exports = uk_exports.groupby('year')['value'].max()

plt.figure(figsize=(10, 6))
plt.plot(uk_max_exports.index, uk_max_exports.values, marker='o')
plt.title('Maximum Export Value of a Commodity to the UK (2010–2018)')
plt.xlabel('Year')
plt.ylabel('Export Value (Million USD)')
plt.grid(True)
plt.tight_layout()
plt.show()

# -----------------------------
# Task 5: Compare Mean Import/Export Values per Commodity
# -----------------------------
export_means = export_df.groupby('Commodity')['value'].mean()
import_means = import_df.groupby('Commodity')['value'].mean()

commodity_means = pd.DataFrame({
    'Mean Export Value': export_means,
    'Mean Import Value': import_means
}).dropna()

commodity_means['Average Value'] = (commodity_means['Mean Export Value'] + commodity_means['Mean Import Value']) / 2
top_commodity_means = commodity_means.sort_values('Average Value', ascending=False).head(10)
print("\nTop Commodities by Avg Trade Value:\n", top_commodity_means)

# -----------------------------
# Task 6: Analyze Imports Made by Australia (i.e., Exports to Australia)
# -----------------------------
australia_imports_from_india = export_df[export_df['country'] == 'AUSTRALIA']
australia_imports_by_year = australia_imports_from_india.groupby('year')['value'].sum()

plt.figure(figsize=(10, 6))
plt.plot(australia_imports_by_year.index, australia_imports_by_year.values, marker='o', color='green')
plt.title("Australia's Imports from India (2010–2018)")
plt.xlabel('Year')
plt.ylabel('Import Value (Million USD)')
plt.grid(True)
plt.tight_layout()
plt.show()

# -----------------------------
# Export to Excel (No xlsxwriter)
# -----------------------------
# Create cleaned versions of all outputs for export
top_export_countries_df = top_export_countries.reset_index(name='Export Value')
top_trade_partners_df = top_trade_partners.reset_index()
top_trade_deficit_df = top_trade_deficit.reset_index()
top_commodity_means_df = top_commodity_means.reset_index()
australia_imports_df = australia_imports_by_year.reset_index(name='India Exported (Australia Imported)')

# Save to Excel using Pandas default engine (usually openpyxl or xlswriter if available)
output_path = 'India_Trade_Analysis_2010_2018.xlsx'
with pd.ExcelWriter(output_path) as writer:  # No need to specify engine
    top_export_countries_df.to_excel(writer, sheet_name='Top Export Destinations', index=False)
    top_trade_partners_df.to_excel(writer, sheet_name='Top Trade Partners', index=False)
    top_trade_deficit_df.to_excel(writer, sheet_name='Trade Deficits', index=False)
    top_commodity_means_df.to_excel(writer, sheet_name='Commodity Means', index=False)
    australia_imports_df.to_excel(writer, sheet_name='Australia Imports', index=False)

print(f"\nExcel report saved to: {output_path}")



