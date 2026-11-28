import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

def read_and_plot_rmsd(base_path: str, output_plot: str):
    rmsd_data = []
    plddt_data = []

    # 遍历 base_path 下的所有子文件夹
    for root, dirs, files in os.walk(base_path):
        for dir_name in dirs:
            results_path = os.path.join(root, dir_name, 'out_0609_ESMfold_mini_ca_seq8', 'results')
            pymol_alignment_file = os.path.join(results_path, 'pymol_alignment_results.csv')
            plddt_file = os.path.join(results_path, 'single_plddt.csv')

            if os.path.exists(pymol_alignment_file):
                pymol_df = pd.read_csv(pymol_alignment_file)
                plddt = pd.read_csv(plddt_file)

                if 'RMSD' in pymol_df.columns:
                    # 记录每个子文件夹的所有RMSD值
                    for rmsd in pymol_df['RMSD']:
                        case_name = dir_name.split('_')[0]  # 取第一个部分

                        rmsd_data.append({'case': case_name, 'RMSD': rmsd})

                if 'plddt' in plddt.columns:
                    # 记录每个子文件夹的所有RMSD值
                    for plddt_value in plddt['plddt']:
                        case_name = dir_name.split('_')[0]  # 取第一个部分

                        plddt_data.append({'case': case_name, 'plddt': plddt_value})

    # 将数据转换为 DataFrame
    rmsd_df = pd.DataFrame(rmsd_data)
    plddt_df = pd.DataFrame(plddt_data)

    rmsd_df=pd.concat([rmsd_df, plddt_df])
    sns.color_palette("coolwarm" )
    # 计算每个子文件夹的平均 RMSD 并排序
    mean_rmsd = rmsd_df.groupby('case')['RMSD'].mean().sort_values(ascending=True)
    sorted_cases = mean_rmsd.index.tolist()
    print(mean_rmsd)
    # 设置子文件夹的顺序
    rmsd_df['case'] = pd.Categorical(rmsd_df['case'], categories=sorted_cases, ordered=True)

    custom_order = [
        "1bcf", "2kl8", "1prw", "6exz", "3ixt", "1ycr", "5ius", "6e6r",
        "4zyp", "5trv", "6vw1", "5wn9", "1qjg", "7mrx", "5tpn", "5yui", "4jhw"
    ]
    rmsd_df['case'] = pd.Categorical(rmsd_df['case'], categories=custom_order, ordered=True)

    #plddt
    # 将数据转换为 DataFrame
    plddt_df = pd.DataFrame(plddt_data)
    sns.color_palette("coolwarm" )
    # 计算每个子文件夹的平均 RMSD 并排序
    mean_plddt = plddt_df.groupby('case')['plddt'].mean().sort_values(ascending=True)
    sorted_cases = mean_plddt.index.tolist()
    print(mean_rmsd)
    # 设置子文件夹的顺序
    plddt_df['case'] = pd.Categorical(plddt_df['case'], categories=sorted_cases, ordered=True)


    # 绘制箱型图
    # 在绘图前，手动指定顺序


    plt.figure(figsize=(14, 8))
    #sns.boxplot(x='case', y='RMSD', data=rmsd_df, palette='coolwarm')
    sns.boxplot(x='case', y='plddt', data=rmsd_df, palette='coolwarm')

    plt.xticks(rotation=90, fontsize=26)

    # 去掉底部的 "case" 标签
    plt.xlabel('')

    # plt.ylabel('Motif RMSD (Å)', fontsize=26)
    plt.ylabel('Mean ESMFold pLDDT',fontsize=26)
    plt.tick_params(axis='y', labelsize=20)
    plt.tight_layout()
    plt.savefig(output_plot)
    plt.show()


# 示例使用
base_path ='/home/junyu/project/monomer_test/base_neigh/base_rcsbcluster30_fixtopo_motif_1000_fix_update_generateall/2024-06-02_00-02-49/last/shortrcsb'
output_plot = 'rmsd_boxplot.png'
read_and_plot_rmsd(base_path, output_plot)
