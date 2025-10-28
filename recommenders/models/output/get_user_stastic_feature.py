# extract_user_features.py
import json
import pandas as pd
import csv
import os
import matplotlib.pyplot as plt

def extract_user_features(json_path, csv_path, output_path):
    print("开始提取用户静态特征...")
    print(f"JSON 文件: {json_path}")
    print(f"用户特征 CSV: {csv_path}")

    # 1️⃣ 读取 JSON 文件
    with open(json_path, 'r', encoding='utf-8') as f:
        mapping = json.load(f)

    # 清洗并转成整数
    clean_mapping = {}
    for k, v in mapping.items():
        try:
            k_clean = int(str(k).strip())
            v_clean = int(str(v).strip())
            clean_mapping[k_clean] = v_clean
        except ValueError:
            print(f"跳过无效映射: {k} -> {v}")
    print(f"成功读取 {len(clean_mapping)} 个用户映射")

    # 读取用户特征表
    user_df = pd.read_csv(csv_path, encoding="utf-8", sep=",", dtype=str)
    print(f"成功加载用户特征表，共 {len(user_df)} 行")

    if 'user_id' not in user_df.columns:
        print("CSV 文件中找不到 'user_id' 列，请检查文件格式！")
        print(f"当前列名: {list(user_df.columns)}")
        return

    # 转换 user_id 为 int
    user_df['user_id'] = user_df['user_id'].str.strip()
    user_df = user_df[user_df['user_id'].str.isnumeric()]
    user_df['user_id'] = user_df['user_id'].astype(int)
    user_map = user_df.set_index('user_id').to_dict('index')

    # 匹配并提取特征
    output_rows = []
    not_found = []

    for key_id, value_id in clean_mapping.items():
        if key_id in user_map:
            info = user_map[key_id]
            output_rows.append({
                'key_user_id': key_id,
                'activity': int(info.get('activity')),
                'diversity': int(info.get('diversity')),
                'conformity': int(info.get('conformity'))
            })
        else:
            not_found.append(key_id)

    # 保存结果（无引号）
    output_df = pd.DataFrame(output_rows)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    output_df.to_csv(output_path, index=False)
    print(f"已保存 {len(output_df)} 条记录到: {output_path}")

    # 输出未匹配项
    if not_found:
        print(f"未找到 {len(not_found)} 个用户的特征，示例: {not_found[:10]}")
    else:
        print("所有用户特征均成功匹配！")

    # 6️⃣ 绘制特征分布图
    if not output_df.empty:
        features = ['activity', 'diversity', 'conformity']
        for feature in features:
            plt.figure(figsize=(6, 4))
            counts = output_df[feature].value_counts().sort_index()
            plt.bar(counts.index.astype(str), counts.values, color='skyblue', edgecolor='black')
            plt.title(f"{feature.capitalize()} Distribution", fontsize=14)
            plt.xlabel(feature.capitalize(), fontsize=12)
            plt.ylabel("User Count", fontsize=12)
            plt.grid(axis='y', linestyle='--', alpha=0.5)
            plt.tight_layout()
            print(f"{feature} 分布:\n{counts.to_string()}\n")
            plt.show()
    else:
        print("没有可绘制的用户特征数据。")

if __name__ == "__main__":
    json_path = "SparseNet/original_user_ids.json"         
    csv_path = "/home/zengjunchao/code/Agent4Rec/datasets/Beauty/simulation/user_statistic.csv"
    output_path = "SparseNet/user_feature_mapping.csv"

    extract_user_features(json_path, csv_path, output_path)
