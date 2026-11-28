import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
# 读取三个CSV文件并合并
df1 = pd.read_csv('mainalpha_ss_sim.csv')
df2 = pd.read_csv('mainbeta_ss_sim.csv')
df3 = pd.read_csv('alphabeta_ss_sim.csv')
# 合并三个数据框
df = pd.concat([df1, df2, df3], ignore_index=True)
# 使用seaborn绘制散点图
plt.figure(figsize=(10, 6))

# 调整点的大小和字体大小
sns.scatterplot(data=df, x='c_proportion', y='f1', hue='types', palette='coolwarm', s=100)  # s 参数控制点的大小

plt.xlabel('C Proportion', fontsize=14)
plt.ylabel('F1 Score', fontsize=14)
plt.title('C Proportion vs F1 Score by Type', fontsize=16)
plt.legend(title='Types', fontsize=12, title_fontsize=14)
plt.xticks(fontsize=12)
plt.yticks(fontsize=12)
plt.show()
