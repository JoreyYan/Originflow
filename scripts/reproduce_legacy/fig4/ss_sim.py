import glob
import mdtraj as md
from sklearn.metrics import precision_score, accuracy_score, recall_score, f1_score
import matplotlib.pyplot as plt
import csv
def calculate_ss(pdb_file):
    """
    计算 PDB 文件的二级结构序列
    """
    traj = md.load(pdb_file)
    ss = md.compute_dssp(traj, simplified=True)
    return ss[0]


def compare_ss(ss1, ss2):
    """
    比较两个二级结构序列，计算相同的二级结构占总长度的百分比
    """
    min_len = min(len(ss1), len(ss2))
    matches = sum(1 for i in range(min_len) if ss1[i] == ss2[i])
    return matches / min_len
def calculate_metrics(ss1, ss2):
    """
    计算精确度、准确度、召回率和F1分数
    """
    min_len = min(len(ss1), len(ss2))
    y_true = ss1[:min_len]
    y_pred = ss2[:min_len]

    precision = precision_score(y_true, y_pred, average='weighted', zero_division=0)
    accuracy = accuracy_score(y_true, y_pred)
    recall = recall_score(y_true, y_pred, average='weighted', zero_division=0)
    f1 = f1_score(y_true, y_pred, average='weighted', zero_division=0)

    return precision, accuracy, recall, f1
def compare_ss_beta(ss1, ss2):
    """
    只比较二级结构序列中‘E’的位置，计算相同的‘E’占总长度的百分比
    """
    beta_positions = [i for i, x in enumerate(ss1) if x == 'E']
    if not beta_positions:
        return 0.0  # 如果没有 'E' 返回 0

    matches = sum(1 for i in beta_positions if i < len(ss2) and ss2[i] == 'E')
    return matches / len(beta_positions)

def calculate_c_proportion(ss):
    """
    计算二级结构序列中C的占比
    """
    c_count = ss.tolist().count('C')
    return c_count / len(ss)

def main(types,pdb_file, dir_path,    similarities = [],    c_proportions = []):
    # 计算目标 PDB 文件的二级结构序列
    target_ss = calculate_ss(pdb_file)

    # 获取目录中的所有 PDB 文件
    pdb_files = glob.glob(dir_path + '*.pdb')

    results = []

    for file in pdb_files:
        # 计算目录中每个 PDB 文件的二级结构序列
        file_ss = calculate_ss(file)

        # 比较二级结构序列
        similarity = compare_ss(target_ss, file_ss)

        # 计算C的占比
        c_proportion = calculate_c_proportion(file_ss)

        # 计算指标
        precision, accuracy, recall, f1 = calculate_metrics(target_ss, file_ss)

        # 保存结果
        results.append((file, similarity, precision, accuracy, recall, f1, c_proportion,types))

    # 输出结果并绘制散点图



    for file, similarity, precision, accuracy, recall, f1, c_proportion,types in results:
        # print(
        #     f"PDB File: {file.split('ss_')[-1].split('_t')[0]} - Similarity: {similarity * 100:.2f}%, Precision: {precision:.2f}, Accuracy: {accuracy:.2f}, Recall: {recall:.2f}, F1 Score: {f1:.2f}")
        similarities.append(similarity)
        c_proportions.append(c_proportion)

    print(f"{file.split('ss_')[-1].split('_t')[0]} Average Similarity: {sum(similarities) / len(similarities) * 100:.2f}%")
    return results



types='mainalpha'
# 示例使用
pdbs=glob.glob(f'/home/junyu/project/monomer_test/ss/{types}/*.pdb')
similarities = []
c_proportions = []
output_csv=f'{types}_ss_sim.csv'



results_all=[]
for pdb in pdbs:
    pdb_file = pdb
    name=pdb.split('/')[-1].split('.')[0]
    dir_path = f'//home/junyu/project/sym/home/junyu/last_H800/H800_design/{types}/32_cvode_ss_{name}_temp1_500/'
    results=main(types,pdb_file, dir_path,similarities,c_proportions)
    results_all=results_all+results

with open(output_csv, 'w', newline='') as csvfile:
    csvwriter = csv.writer(csvfile)
    csvwriter.writerow(['file', 'similarity', 'precision', 'accuracy', 'recall', 'f1', 'c_proportion','types'])
    csvwriter.writerows(results_all)

# # 绘制散点图
# plt.scatter(c_proportions, similarities)
# plt.xlabel('C Proportion')
# plt.ylabel('Similarity')
# plt.title('C Proportion vs Similarity')
# plt.show()
