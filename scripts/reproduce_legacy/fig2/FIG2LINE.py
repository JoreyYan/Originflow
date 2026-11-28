import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import numpy as np, pandas as pd



def read_and_process_csv(file_path, source_name):
    """读取CSV文件并处理helix_percent列"""
    df = pd.read_csv(file_path)

    # 检查是否有helix_percent列，如果没有就用pct_helix代替
    if 'helix_percent' not in df.columns and 'pct_helix' in df.columns:
        df['helix_percent'] = df['pct_helix']
        print(f"{source_name}: 使用 pct_helix 列代替 helix_percent")
    if 'coil_percent' not in df.columns and 'pct_coil' in df.columns:
        df['coil_percent'] = df['pct_coil']
        print(f"{source_name}: 使用 pct_helix 列代替 helix_percent")

    # 添加来源标记
    df['Source'] = source_name

    return df


def plot_mil(target='helix_percent'):  # radius_gyration  Contact_Order

    # 假设这是两个CSV文件的路径
    cath_path = '/media/junyu/DATA/cath-dataset-nonredundant-S40/5k///val_metrics.csv'
    mmcif_path = '/media/junyu/DATA/mmcif/allchainprocessd/metadata_homoer.csv'
    chroma_path = '/home/junyu/project/monomer_test/0821test/csv/ss_csv/Chroma.csv'
    Originflow='//home/junyu/project/originpaper/fig1/Originflow/generated/val_metrics.csv'
    Originflow_PFODE='//home/junyu/project/monomer_test/0821test/csv/ss_csv/Originflow_PFODE.csv'
    Originflow_heun_PFODE='//home/junyu/project/monomer_test/0821test/csv/ss_csv/Originflow_heun_PFODE.csv'
    #RFdiffusion_path= '/home/junyu/project/monomer_test/RFdiffusion/sample/case/ESMfold_results/info.csv'
    RF2_path= '/home/junyu/project/originpaper/fig1/RFdiffusion/generated/val_metrics.csv'
    Genie2_path= "/home/junyu/project/originpaper/fig1/Genie2/designs/val_metrics.csv"
    Frameflowv2_path= "/home/junyu/project/originpaper/fig1/Frameflow_v2/generated/val_metrics.csv"
    Foldlowv2_path= "/home/junyu/project/originpaper/fig1/Foldflow_v2/results/val_metrics.csv"
   #
   #  # 读取并处理CSV文件
    cath = read_and_process_csv(cath_path, 'CATH')
    mmcif = read_and_process_csv(mmcif_path, 'mmcif')
    chroma = read_and_process_csv(chroma_path, 'Chroma')
    Originflow = read_and_process_csv(Originflow, 'Originflow(500s)')
    Originflow_PFODE = read_and_process_csv(Originflow_PFODE, 'Originflow_PFODE(500s)')
    Originflow_heun_PFODE = read_and_process_csv(Originflow_heun_PFODE, 'Originflow_heun_PFODE(50s)')
    #RFdiffusion = read_and_process_csv(RFdiffusion_path, 'RFdiffusion')
    RF2 = read_and_process_csv(RF2_path, 'RFdiffusion')
    Genie2 = read_and_process_csv(Genie2_path, 'Genie2(1000s)')
    Frameflowv2 = read_and_process_csv(Frameflowv2_path, 'Frameflowv2')
    Foldlowv2 = read_and_process_csv(Foldlowv2_path, 'Foldlowv2')

    # 将两个DataFrame合并为一个
    df_combined = pd.concat([Originflow,Originflow_PFODE,Originflow_heun_PFODE,Genie2])  # ,,,df4 df2,df3,df4, ,df6,df7,df8 ,,df6,df7,df8 df3,df4,df5, ,df7,df8

    # 使用示例：你的多 CSV 读成 dfs 字典后


    # 使用seaborn的lmplot来绘制radius_gyration相对于modeled_seq_len的变化
    # hue参数用来区分不同的数据来源
    g = sns.lmplot(
        x='modeled_seq_len', y=target, hue='Source',
        data=df_combined, scatter=False, x_ci='sd',
        height=6, aspect=1.5, legend=False
    )

    # ---- 1) 轴内留白（让数据与坐标轴边界有距离）
    ax = g.axes[0, 0]
    ax.margins(x=0.03, y=0.08)  # 3% 水平、8% 垂直留白
    # 等价写法：ax.set_xmargin(0.03); ax.set_ymargin(0.08)

    # ---- 2) 画布边缘留白（四周白边）
    fig = g.fig
    fig.set_size_inches(12, 6)  # 尺寸
    fig.subplots_adjust(left=0.12, right=0.98, top=0.92, bottom=0.18)

    # (可选) 移到外部的图例，避免挤占空间
  #  ax.legend(loc='center left', bbox_to_anchor=(0.1, 0.8), frameon=True, fontsize=12)

    ax.set_xlim(0, 600)
    ax.set_title(target + ' vs Sequence Length', fontsize=16)
    ax.set_xlabel('seq_len', fontsize=16)
    ax.set_ylabel(target, fontsize=16)
    ax.tick_params(labelsize=16)

    plt.show()


if __name__ == '__main__':
    plot_mil(target='radius_gyration')