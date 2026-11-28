import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
# 从CSV文件中读取数据
csv_file_path = '/home/junyu/project/frame-flow-main/eva/motif.csv'  # 替换为你的CSV文件路径
df = pd.read_csv(csv_file_path)

# 按照 Proflow 列排序
df = df.sort_values(by='Proflow', ascending=False)

# 创建柱状图
fig, ax = plt.subplots(figsize=(14, 8))

bar_width = 0.2
index = np.arange(len(df))
palette = sns.color_palette("coolwarm", 5)
# 画每个模型的柱状图
ax.bar(index, df['Proflow'], bar_width, label='Originflow', color=palette[0])
ax.bar(index + bar_width, df['Evodiff'], bar_width, label='Evodiff', color=palette[4])
ax.bar(index + 2 * bar_width, df['RF diffusion'], bar_width, label='RF diffusion', color='grey')

# 添加标签和标题
# ax.set_xlabel('Case')
ax.set_ylabel('In silico Success Rate(%)',fontsize=26)
# ax.set_title('Success Rates for Different Models')
ax.set_xticks(index + bar_width)
# ax.xticks(rotation=45, fontsize=14)
ax.set_xticklabels(df['case'], rotation=45,fontsize=26)
ax.tick_params(axis='y', labelsize=20)  # 调整 y 轴刻度字体大小

# 设置图注字体大小
legend = ax.legend(title='Model', title_fontsize=12, fontsize=12)
for text in legend.get_texts():
    text.set_fontsize(14)  # 设置图注文字大小

# 显示图表
plt.tight_layout()
plt.show()




# 按照 Proflow 列排序
# df = df.sort_values(by='Proflow', ascending=False)
#
# # 将数据转换为适合 Seaborn 的格式
# df_melted = pd.melt(df, id_vars=['case'], value_vars=['Proflow', 'Evodiff', 'RF diffusion'],
#                     var_name='Model', value_name='Success')
# # 设置颜色
# MYC = {'Evodiff': 'skyblue', 'RF diffusion': 'salmon', 'Proflow': 'lightgreen'}
#
# # 创建柱状图
# plt.figure(figsize=(14, 8))
# sns.barplot(data=df_melted, x='case', y='Success', hue='Model', palette=MYC)
#
# # 添加标签和标题，并设置字体大小
# # plt.xlabel('Case', fontsize=16)
# plt.ylabel('# Success', fontsize=16)
# # plt.title('Success Rates for Different Models', fontsize=18)
# plt.xticks(rotation=45, fontsize=14)
# plt.yticks(fontsize=14)
# plt.legend(title='Model', title_fontsize=14, fontsize=12)
#
# # 显示图表
# plt.tight_layout()
# plt.show()