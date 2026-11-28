"""
Detailed threshold statistics for pLDDT and CA_RMSD combinations.
"""
import os
import pandas as pd
import numpy as np
import glob

# Find all result directories
result_dirs = glob.glob('output/motif_ss/*__motif_ss_*')

print("="*80)
print("DETAILED THRESHOLD STATISTICS - pLDDT AND CA_RMSD COMBINATIONS")
print("="*80)

all_data = []

for result_dir in sorted(result_dirs):
    folder_name = os.path.basename(result_dir)
    domain = folder_name.split('__motif_ss_')[0]
    info_csv = os.path.join(result_dir, 'ESMfold_results_8', 'info_with_rmsd.csv')

    if not os.path.exists(info_csv):
        continue

    try:
        df = pd.read_csv(info_csv)
        plddt_col = None
        for col in ['pLDDT', 'plddt', 'mean_plddt', 'avg_plddt']:
            if col in df.columns:
                plddt_col = col
                break

        if plddt_col is None or 'ca_rmsd' not in df.columns:
            continue

        df_clean = df.dropna(subset=[plddt_col, 'ca_rmsd'])

        for idx, row in df_clean.iterrows():
            all_data.append({
                'domain': domain,
                'folder': folder_name,
                'design': row['domain'],
                'plddt': row[plddt_col],
                'rmsd': row['ca_rmsd']  # Using CA_RMSD instead
            })
    except Exception as e:
        continue

df_all = pd.DataFrame(all_data)

print(f"\nTotal designs: {len(df_all)}")
print(f"Total domains: {df_all['domain'].nunique()}")

# Define thresholds
plddt_thresholds = [70, 80]
rmsd_thresholds = [1.0, 1.5, 2.0]

def calculate_statistics(df, domain_name="Overall"):
    """Calculate statistics for a given dataframe."""
    n_total = len(df)

    stats = {
        'domain': domain_name,
        'n_total': n_total
    }

    # Individual pLDDT thresholds
    for threshold in plddt_thresholds:
        n = (df['plddt'] > threshold).sum()
        pct = n / n_total * 100 if n_total > 0 else 0
        stats[f'plddt>{threshold}'] = n
        stats[f'plddt>{threshold}_pct'] = pct

    # Individual RMSD thresholds
    for threshold in rmsd_thresholds:
        n = (df['rmsd'] < threshold).sum()
        pct = n / n_total * 100 if n_total > 0 else 0
        stats[f'rmsd<{threshold}'] = n
        stats[f'rmsd<{threshold}_pct'] = pct

    # Combined conditions
    for plddt_t in plddt_thresholds:
        for rmsd_t in rmsd_thresholds:
            n = ((df['plddt'] > plddt_t) & (df['rmsd'] < rmsd_t)).sum()
            pct = n / n_total * 100 if n_total > 0 else 0
            stats[f'plddt>{plddt_t}_rmsd<{rmsd_t}'] = n
            stats[f'plddt>{plddt_t}_rmsd<{rmsd_t}_pct'] = pct

    return stats

# Calculate for each domain
all_stats = []

for domain in sorted(df_all['domain'].unique()):
    df_domain = df_all[df_all['domain'] == domain]
    stats = calculate_statistics(df_domain, domain)
    all_stats.append(stats)

# Calculate overall
overall_stats = calculate_statistics(df_all, "Overall")
all_stats.append(overall_stats)

# Create DataFrame
df_stats = pd.DataFrame(all_stats)

# Display results
print("\n" + "="*80)
print("INDIVIDUAL THRESHOLD STATISTICS")
print("="*80)

print("\n1. pLDDT THRESHOLDS:")
print("-" * 80)
print(f"{'Domain':<10} {'Total':>7} {'pLDDT>70':>12} {'%':>7} {'pLDDT>80':>12} {'%':>7}")
print("-" * 80)
for idx, row in df_stats.iterrows():
    print(f"{row['domain']:<10} {row['n_total']:>7} "
          f"{row['plddt>70']:>12} {row['plddt>70_pct']:>6.1f}% "
          f"{row['plddt>80']:>12} {row['plddt>80_pct']:>6.1f}%")

print("\n2. CA_RMSD THRESHOLDS:")
print("-" * 80)
print(f"{'Domain':<10} {'Total':>7} {'CA_RMSD<1.0':>12} {'%':>7} {'CA_RMSD<1.5':>12} {'%':>7} {'CA_RMSD<2.0':>12} {'%':>7}")
print("-" * 80)
for idx, row in df_stats.iterrows():
    print(f"{row['domain']:<10} {row['n_total']:>7} "
          f"{row['rmsd<1.0']:>12} {row['rmsd<1.0_pct']:>6.1f}% "
          f"{row['rmsd<1.5']:>12} {row['rmsd<1.5_pct']:>6.1f}% "
          f"{row['rmsd<2.0']:>12} {row['rmsd<2.0_pct']:>6.1f}%")

print("\n" + "="*80)
print("COMBINED CONDITIONS - pLDDT>70")
print("="*80)
print(f"{'Domain':<10} {'Total':>7} "
      f"{'CA_RMSD<1.0':>12} {'%':>7} "
      f"{'CA_RMSD<1.5':>12} {'%':>7} "
      f"{'CA_RMSD<2.0':>12} {'%':>7}")
print("-" * 80)
for idx, row in df_stats.iterrows():
    print(f"{row['domain']:<10} {row['n_total']:>7} "
          f"{row['plddt>70_rmsd<1.0']:>12} {row['plddt>70_rmsd<1.0_pct']:>6.1f}% "
          f"{row['plddt>70_rmsd<1.5']:>12} {row['plddt>70_rmsd<1.5_pct']:>6.1f}% "
          f"{row['plddt>70_rmsd<2.0']:>12} {row['plddt>70_rmsd<2.0_pct']:>6.1f}%")

print("\n" + "="*80)
print("COMBINED CONDITIONS - pLDDT>80")
print("="*80)
print(f"{'Domain':<10} {'Total':>7} "
      f"{'CA_RMSD<1.0':>12} {'%':>7} "
      f"{'CA_RMSD<1.5':>12} {'%':>7} "
      f"{'CA_RMSD<2.0':>12} {'%':>7}")
print("-" * 80)
for idx, row in df_stats.iterrows():
    print(f"{row['domain']:<10} {row['n_total']:>7} "
          f"{row['plddt>80_rmsd<1.0']:>12} {row['plddt>80_rmsd<1.0_pct']:>6.1f}% "
          f"{row['plddt>80_rmsd<1.5']:>12} {row['plddt>80_rmsd<1.5_pct']:>6.1f}% "
          f"{row['plddt>80_rmsd<2.0']:>12} {row['plddt>80_rmsd<2.0_pct']:>6.1f}%")

# Create detailed breakdown for each domain
print("\n" + "="*80)
print("DETAILED BREAKDOWN BY DOMAIN")
print("="*80)

for domain in sorted(df_all['domain'].unique()):
    df_domain = df_all[df_all['domain'] == domain]
    n_total = len(df_domain)

    print(f"\n{'='*80}")
    print(f"DOMAIN: {domain.upper()}")
    print(f"{'='*80}")
    print(f"Total designs: {n_total}")

    print(f"\n{'Criteria':<30} {'Count':>10} {'Percentage':>12}")
    print("-" * 52)

    # pLDDT only
    print("\npLDDT Thresholds (RMSD any):")
    for threshold in plddt_thresholds:
        n = (df_domain['plddt'] > threshold).sum()
        pct = n / n_total * 100
        print(f"  pLDDT > {threshold:<22} {n:>10} {pct:>11.1f}%")

    # CA_RMSD only
    print("\nCA_RMSD Thresholds (pLDDT any):")
    for threshold in rmsd_thresholds:
        n = (df_domain['rmsd'] < threshold).sum()
        pct = n / n_total * 100
        print(f"  CA_RMSD < {threshold:<19} {n:>10} {pct:>11.1f}%")

    # Combined - pLDDT > 70
    print("\npLDDT > 70 AND:")
    for rmsd_t in rmsd_thresholds:
        n = ((df_domain['plddt'] > 70) & (df_domain['rmsd'] < rmsd_t)).sum()
        pct = n / n_total * 100
        print(f"  CA_RMSD < {rmsd_t:<19} {n:>10} {pct:>11.1f}%")

    # Combined - pLDDT > 80
    print("\npLDDT > 80 AND:")
    for rmsd_t in rmsd_thresholds:
        n = ((df_domain['plddt'] > 80) & (df_domain['rmsd'] < rmsd_t)).sum()
        pct = n / n_total * 100
        print(f"  CA_RMSD < {rmsd_t:<19} {n:>10} {pct:>11.1f}%")

# Save statistics
output_csv = 'output/motif_ss/threshold_statistics.csv'
df_stats.to_csv(output_csv, index=False)

# Create a more readable summary table
print("\n" + "="*80)
print("SUMMARY MATRIX - pLDDT>70")
print("="*80)
print("\n" + " " * 15 + "CA_RMSD < 1.0Å       CA_RMSD < 1.5Å       CA_RMSD < 2.0Å")
print(" " * 15 + "Count    %           Count    %           Count    %")
print("-" * 80)
for idx, row in df_stats.iterrows():
    print(f"{row['domain']:<10} "
          f"{row['plddt>70_rmsd<1.0']:>7} {row['plddt>70_rmsd<1.0_pct']:>6.1f}%    "
          f"{row['plddt>70_rmsd<1.5']:>7} {row['plddt>70_rmsd<1.5_pct']:>6.1f}%    "
          f"{row['plddt>70_rmsd<2.0']:>7} {row['plddt>70_rmsd<2.0_pct']:>6.1f}%")

print("\n" + "="*80)
print("SUMMARY MATRIX - pLDDT>80")
print("="*80)
print("\n" + " " * 15 + "CA_RMSD < 1.0Å       CA_RMSD < 1.5Å       CA_RMSD < 2.0Å")
print(" " * 15 + "Count    %           Count    %           Count    %")
print("-" * 80)
for idx, row in df_stats.iterrows():
    print(f"{row['domain']:<10} "
          f"{row['plddt>80_rmsd<1.0']:>7} {row['plddt>80_rmsd<1.0_pct']:>6.1f}%    "
          f"{row['plddt>80_rmsd<1.5']:>7} {row['plddt>80_rmsd<1.5_pct']:>6.1f}%    "
          f"{row['plddt>80_rmsd<2.0']:>7} {row['plddt>80_rmsd<2.0_pct']:>6.1f}%")

# Best performing combinations
print("\n" + "="*80)
print("BEST PERFORMING COMBINATIONS")
print("="*80)

combinations = [
    ('plddt>80_rmsd<1.0', 'pLDDT>80 & CA_RMSD<1.0Å', 'Most Stringent'),
    ('plddt>80_rmsd<1.5', 'pLDDT>80 & CA_RMSD<1.5Å', 'Very Stringent'),
    ('plddt>80_rmsd<2.0', 'pLDDT>80 & CA_RMSD<2.0Å', 'Stringent'),
    ('plddt>70_rmsd<1.0', 'pLDDT>70 & CA_RMSD<1.0Å', 'High Quality'),
    ('plddt>70_rmsd<1.5', 'pLDDT>70 & CA_RMSD<1.5Å', 'Good Quality'),
    ('plddt>70_rmsd<2.0', 'pLDDT>70 & CA_RMSD<2.0Å', 'Acceptable Quality'),
]

for col, label, category in combinations:
    print(f"\n{category}: {label}")
    print("-" * 80)
    df_sorted = df_stats[df_stats['domain'] != 'Overall'].sort_values(f'{col}_pct', ascending=False)
    for idx, row in df_sorted.iterrows():
        print(f"  {row['domain']:10s}: {row[col]:4d} designs ({row[f'{col}_pct']:5.1f}%)")
    overall = df_stats[df_stats['domain'] == 'Overall'].iloc[0]
    print(f"  {'Overall':10s}: {overall[col]:4d} designs ({overall[f'{col}_pct']:5.1f}%)")

print(f"\n✓ Statistics saved to: {output_csv}")

# Generate recommendations
print("\n" + "="*80)
print("RECOMMENDATIONS")
print("="*80)

overall_row = df_stats[df_stats['domain'] == 'Overall'].iloc[0]

print("\n1. QUALITY LEVELS SUMMARY:")
print(f"   - Most Stringent (pLDDT>80 & CA_RMSD<1.0Å): {overall_row['plddt>80_rmsd<1.0']} designs ({overall_row['plddt>80_rmsd<1.0_pct']:.1f}%)")
print(f"   - High Quality (pLDDT>70 & CA_RMSD<1.0Å):   {overall_row['plddt>70_rmsd<1.0']} designs ({overall_row['plddt>70_rmsd<1.0_pct']:.1f}%)")
print(f"   - Good Quality (pLDDT>70 & CA_RMSD<1.5Å):   {overall_row['plddt>70_rmsd<1.5']} designs ({overall_row['plddt>70_rmsd<1.5_pct']:.1f}%)")
print(f"   - Acceptable (pLDDT>70 & CA_RMSD<2.0Å):     {overall_row['plddt>70_rmsd<2.0']} designs ({overall_row['plddt>70_rmsd<2.0_pct']:.1f}%)")

print("\n2. DOMAIN-SPECIFIC RECOMMENDATIONS:")
for domain in sorted(df_all['domain'].unique()):
    row = df_stats[df_stats['domain'] == domain].iloc[0]

    # Find best criterion for this domain
    best_count = 0
    best_criterion = ""

    for col, label, category in combinations:
        if row[col] > best_count:
            best_count = row[col]
            best_criterion = label

    print(f"\n   {domain.upper()}:")
    print(f"   - Best achievable: {best_criterion} ({row[col]} designs)")

    # Recommend realistic threshold
    if row['plddt>70_rmsd<1.0'] >= 10:
        print(f"   - Recommended: pLDDT>70 & CA_RMSD<1.0Å (High Quality)")
    elif row['plddt>70_rmsd<1.5'] >= 10:
        print(f"   - Recommended: pLDDT>70 & CA_RMSD<1.5Å (Good Quality)")
    elif row['plddt>70_rmsd<2.0'] >= 10:
        print(f"   - Recommended: pLDDT>70 & CA_RMSD<2.0Å (Acceptable)")
    else:
        print(f"   - Recommended: Consider relaxing thresholds or redesigning")

print("\n✓ Done!")
