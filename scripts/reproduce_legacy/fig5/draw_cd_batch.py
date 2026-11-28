import os
import glob
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# ========= 1) 解析 CSV（与你现有一致） =========
def parse_cd_csv(csv_path: str) -> pd.DataFrame:
    """
    解析 Chirascan 输出的 CSV 文件，提取 Wavelength + CircularDichroism 数据。
    返回 DataFrame，包含列：Wavelength_nm, CD_raw (mdeg)，按波长升序。
    """
    with open(csv_path, "r", encoding="utf-8", errors="ignore") as f:
        lines = f.readlines()

    start_idx = None
    for i in range(len(lines) - 1):
        if lines[i].strip().startswith("Wavelength") and lines[i+1].strip().startswith("CircularDichroism"):
            start_idx = i + 2
            break
    if start_idx is None:
        raise ValueError(f"未找到 CircularDichroism 数据块: {csv_path}")

    data_rows = []
    for j in range(start_idx, len(lines)):
        parts = [p.strip() for p in lines[j].split(",")]
        if len(parts) != 2:
            break
        try:
            wl = float(parts[0]); cd = float(parts[1])
            data_rows.append((wl, cd))
        except:
            break

    df = pd.DataFrame(data_rows, columns=["Wavelength_nm", "CD_raw"])
    return df.sort_values("Wavelength_nm")

# ========= 2) 绘图（按你的样式略微参数化） =========
def plot_cd_with_markers(
    df: pd.DataFrame,
    save_path: str = None,
    x_show_min: float = 180,
    x_show_max: float = 280,
    x_clip_min: float = 200,
    x_clip_max: float = 260,
    helix_wls=(208, 222),
    strand_wls=(215, 218),
    dpi: int = 300,
    fontsize: int = 16
):
    """
    绘制 CD 光谱并标注 Helix/Strand 特征波长；保存为 PNG（可选）。
    - x_clip_min/max: 用于取数据区间（你的实验范围是200–260）
    - x_show_min/max: 用于显示的X轴范围（保持你固定180–280的要求）
    """
    # 仅用 200–260 nm 数据绘制
    cd_window = df[(df["Wavelength_nm"] >= x_clip_min) & (df["Wavelength_nm"] <= x_clip_max)].copy()
    if cd_window.empty:
        raise ValueError("在指定区间内没有数据点。")

    # y 轴范围整到 5 的倍数
    ymin = float(np.floor(cd_window["CD_raw"].min() / 5.0) * 5)
    ymax = float(np.ceil(cd_window["CD_raw"].max() / 5.0) * 5)
    # 标注高度：距离顶部下移 40%
    label_y = ymax - (ymax - ymin) * 0.4

    plt.figure(figsize=(8, 5), dpi=dpi)
    plt.plot(cd_window["Wavelength_nm"], cd_window["CD_raw"], lw=1.5, color="black", label="CD data")
    plt.xlabel("Wavelength (nm)", fontsize=fontsize)
    plt.ylabel("CD (mdeg)", fontsize=fontsize)
    # plt.title("CD Spectrum with Structural Markers", fontsize=fontsize)
    plt.xlim(x_show_min, x_show_max)
    plt.ylim(ymin, ymax)

    # Helix（红色）
    for wl in helix_wls:
        plt.axvline(x=wl, color="red", linestyle="--", alpha=0.7, label="Helix" if wl == helix_wls[0] else None)
        plt.text(wl, label_y, f"{wl} nm", rotation=90, color="red",
                 va="bottom", ha="left", fontsize=10)

    # Strand（蓝色）
    for wl in strand_wls:
        plt.axvline(x=wl, color="blue", linestyle="--", alpha=0.7, label="Strand" if wl == strand_wls[0] else None)
        plt.text(wl, label_y, f"{wl} nm", rotation=90, color="blue",
                 va="bottom", ha="left", fontsize=10)

    # 图注放底部
    plt.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=3, fontsize=fontsize)

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=dpi, bbox_inches="tight")
    plt.close()

# ========= 3) 批量处理目录下的所有 CSV =========
def batch_plot_cd(input_dir: str, output_dir: str = None):
    """
    遍历 input_dir 下的所有 *.csv，逐个解析并绘图。
    - output_dir 为空时，默认把 PNG 输出到与 CSV 相同目录下。
    - 输出文件名与 CSV 同名，后缀改为 .png
    """
    csv_paths = sorted(glob.glob(os.path.join(input_dir, "*.csv")))
    if not csv_paths:
        print(f"目录中未找到 CSV 文件：{input_dir}")
        return

    for i, csv_path in enumerate(csv_paths, 1):
        try:
            df = parse_cd_csv(csv_path)
            base = os.path.splitext(os.path.basename(csv_path))[0]
            out_dir = output_dir if output_dir else os.path.dirname(csv_path)
            out_path = os.path.join(out_dir, f"{base}.png")

            plot_cd_with_markers(df, save_path=out_path)
            print(f"[{i}/{len(csv_paths)}] ✅ 已保存: {out_path}")
        except Exception as e:
            print(f"[{i}/{len(csv_paths)}] ❌ 处理失败: {csv_path}\n原因: {e}")

# ========= 4) 使用示例 =========
if __name__ == "__main__":
    # 修改为你的数据目录
    INPUT_DIR = "/home/junyu/project/binder_target/cd"
    # 可选：输出目录（不填则输出到各CSV所在目录）
    OUTPUT_DIR = None  # 比如 "/home/junyu/project/binder_target/cd/plots"

    batch_plot_cd(INPUT_DIR, OUTPUT_DIR)
