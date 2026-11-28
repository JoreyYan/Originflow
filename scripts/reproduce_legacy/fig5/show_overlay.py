import pandas as pd
import matplotlib.pyplot as plt

# 读取最新的CD合并数据
df_cd = pd.read_csv("/home/junyu/project/binder_target/cd/combined_cd_long.csv")

# 定义分类（根据之前提供的二级结构表）
helix_only = ["7RBY-94", "7RBY-75", "7RBY-34", "7RBY-81",
              "5O45-18", "5O45-28", "5O45-50",
              "VE4", "VE9", "VE12"]
strand_only = ["7RBY-40", "VE2", "VE3", "VE5", "VE6", "VE7", "VE10", "VE11"]
mixed = ["VE1", "VE8"]

# 绘制 overlay 图函数
def plot_overlay(samples, title):
    plt.figure(figsize=(8,6))
    for s in samples:
        subset = df_cd[df_cd["Sample"] == s]
        if not subset.empty:
            plt.plot(subset["Wavelength (nm)"], subset["Signal (mdeg)"], label=s)
    plt.xlabel("Wavelength (nm)", fontsize=14)
    plt.ylabel("CD Signal (mdeg)", fontsize=14)
    plt.title(f"CD Overlay — {title}", fontsize=16)
    plt.legend(fontsize=10, loc="best")
    plt.tight_layout()
    return plt

# 分别绘制三类
plot_overlay(helix_only, "Helix-only")
plt.show()

plot_overlay(strand_only, "Strand-only")
plt.show()

plot_overlay(mixed, "Mixed helix/strand")
plt.show()
