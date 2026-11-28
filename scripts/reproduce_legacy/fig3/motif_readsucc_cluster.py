import os
import pandas as pd

def process_files(base_path: str, output_csv: str):
    result_list = []

    for root, dirs, files in os.walk(base_path):
        for dir_name in dirs:
            results_path = os.path.join(root, dir_name, 'out_0609_ESMfold_mini_ca_seq8', 'results')
            if os.path.exists(results_path):
                pymol_alignment_file = os.path.join(results_path, 'pymol_alignment_results.csv')
                single_scores_file = os.path.join(results_path, 'single_scores.csv')
                single_clusters_file = os.path.join(results_path, 'single_clusters.csv')

                if os.path.exists(pymol_alignment_file) and os.path.exists(single_scores_file):
                    pymol_df = pd.read_csv(pymol_alignment_file)
                    pymol_df['domain'] = pymol_df['PDB_File']
                    single_scores_df = pd.read_csv(single_scores_file)

                    merged_df = pd.merge(pymol_df, single_scores_df, on='domain')

                    # 成功的 design
                    filtered_df = merged_df[(merged_df['pLDDT'] >= 70) & (merged_df['RMSD'] <= 1)]

                    n_success = len(filtered_df)
                    n_clusters = None

                    if n_success > 0 and os.path.exists(single_clusters_file):
                        clusters_df = pd.read_csv(single_clusters_file)
                        # 确保 domain 是 join 键
                        if 'domain' in clusters_df.columns:
                            merged2 = pd.merge(filtered_df, clusters_df, on='domain')
                            n_clusters = merged2['single_cluster_idx'].nunique()

                    result_list.append({
                        'subfolder': dir_name,
                        'qualified_cases': n_success,
                        'n_clusters': n_clusters
                    })

    result_df = pd.DataFrame(result_list)
    result_df.to_csv(output_csv, index=False)
    print(f"Results saved to {output_csv}")

# 示例使用
base_path = '/home/junyu/project/monomer_test/base_neigh/base_rcsbcluster30_fixtopo_motif_1000_fix_update_generateall/2024-06-02_00-02-49/last/shortrcsb'
output_csv = base_path + '/motif_results_with_singleclusters.csv'
process_files(base_path, output_csv)
