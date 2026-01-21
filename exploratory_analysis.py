import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import networkx as nx
import warnings
warnings.filterwarnings('ignore')

plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']  # 解决中文显示
plt.rcParams['axes.unicode_minus'] = False

# ==================== 1. 读取与预处理数据 ====================
def load_and_preprocess_data(filepath):
    with open(filepath, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    students = data['students']
    
    # 构建主分析DataFrame
    records = []
    for s in students:
        record = {
            'ID': s['id'],
            '认知属性掌握总数': sum([v for v in s['cognitive_attributes'].values() if isinstance(v, (int, float))]),
            '规范度总分': sum(s['norm_scores'].values()),
            '是否有涂改': 1 if s['process_features']['has_correction'] else 0,
            '步骤数': s['process_features']['step_count'],
            '诊断置信度': s['process_features']['confidence']
        }
        # 添加认知属性（缺失值填充为-1以示区别）
        for attr in ['A1', 'A2', 'A3', 'A4', 'A5']:
            record[attr] = s['cognitive_attributes'].get(attr, -1)
        
        # 添加错误类型（二值化）
        for err in ['E_DiscountPeriod', 'E_IRR_Interpolation', 'E_TimePoint']:
            record[err] = 1 if err in s['errors'] else 0
        
        # 添加规范分项
        for norm in ['flowchart', 'formula', 'unit']:
            record[f'规范_{norm}'] = s['norm_scores'][norm]
        
        records.append(record)
    
    df = pd.DataFrame(records).set_index('ID')
    return df, data['metadata']

# ==================== 2. 聚类分析：生成雷达图 ====================
def perform_clustering_and_plot(df, output_prefix):
    # 选择所有学生都有的特征进行聚类（排除部分缺失的A3,A4）
    cluster_features = ['A1', 'A2', 'A5', '规范度总分', '是否有涂改', '步骤数']
    X = df[cluster_features].fillna(0)  # 对缺失的A3,A4用0填充（这里A3,A4在S09,S10缺失）
    
    # 标准化
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # K-Means聚类（尝试2-3类）
    n_clusters = min(3, len(df)-1)
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    df['Cluster'] = kmeans.fit_predict(X_scaled)
    
    # 计算每个簇的特征均值（雷达图数据）
    cluster_means = df.groupby('Cluster')[cluster_features].mean()
    
    # 绘制雷达图
    angles = np.linspace(0, 2 * np.pi, len(cluster_features), endpoint=False).tolist()
    angles += angles[:1]  # 闭合
    
    fig, ax = plt.subplots(figsize=(10, 8), subplot_kw=dict(projection='polar'))
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c']
    
    for idx, (cluster, row) in enumerate(cluster_means.iterrows()):
        values = row.tolist()
        values += values[:1]
        ax.plot(angles, values, 'o-', linewidth=2, label=f'Cluster {cluster}', color=colors[idx])
        ax.fill(angles, values, alpha=0.1, color=colors[idx])
    
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels([f'{feat}\n(均值:{cluster_means[feat].mean():.2f})' for feat in cluster_features], fontsize=9)
    ax.set_title('学生群体聚类特征雷达图\n(基于认知属性、规范度与行为)', size=14, pad=20)
    ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0))
    plt.tight_layout()
    plt.savefig(f'{output_prefix}_cluster_radar.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # 输出聚类数据
    cluster_json = {
        'cluster_assignments': df['Cluster'].to_dict(),
        'cluster_centers': cluster_means.round(3).to_dict(orient='index'),
        'features_used': cluster_features
    }
    with open(f'{output_prefix}_cluster_data.json', 'w', encoding='utf-8') as f:
        json.dump(cluster_json, f, ensure_ascii=False, indent=2)
    
    return df, cluster_json

# ==================== 3. 关联规则网络分析 ====================
def plot_error_behavior_network(df, metadata, output_prefix):
    # 准备关联数据：错误类型、规范不足（<2分）、是否有涂改
    edges = []
    nodes_set = set()
    
    error_types = ['E_DiscountPeriod', 'E_IRR_Interpolation', 'E_TimePoint']
    norm_items = ['规范_flowchart', '规范_formula', '规范_unit']
    
    # 计算共现关系（简化：在同一个学生中出现）
    for idx, row in df.iterrows():
        # 错误与规范不足的关联
        for err in error_types:
            if row[err] == 1:
                nodes_set.add((err, metadata['error_type_def'].get(err, err)))
                for norm in norm_items:
                    if row[norm] < 2:  # 规范不完整
                        norm_name = norm.replace('规范_', '规范不足_')
                        nodes_set.add((norm_name, norm_name))
                        edges.append((err, norm_name))
        
        # 错误与涂改的关联
        for err in error_types:
            if row[err] == 1 and row['是否有涂改'] == 1:
                nodes_set.add(('有涂改', '有涂改'))
                edges.append((err, '有涂改'))
    
    # 创建网络图
    G = nx.Graph()
    for node_id, node_label in nodes_set:
        G.add_node(node_id, label=node_label)
    
    # 计算边权重（共现次数）
    edge_weights = {}
    for edge in edges:
        edge_weights[edge] = edge_weights.get(edge, 0) + 1
    
    for (src, tgt), weight in edge_weights.items():
        G.add_edge(src, tgt, weight=weight)
    
    # 绘制网络图
    plt.figure(figsize=(10, 8))
    pos = nx.spring_layout(G, seed=42)
    
    # 节点颜色：错误类型红色，规范不足黄色，行为绿色
    node_colors = []
    for node in G.nodes():
        if node.startswith('E_'):
            node_colors.append('#ff6b6b')  # 红色
        elif '规范不足' in node:
            node_colors.append('#ffd93d')  # 黄色
        else:
            node_colors.append('#6bcf7f')  # 绿色
    
    nx.draw_networkx_nodes(G, pos, node_size=1500, node_color=node_colors, alpha=0.9)
    nx.draw_networkx_edges(G, pos, width=[G[u][v]['weight'] for u, v in G.edges()], 
                          alpha=0.5, edge_color='gray')
    nx.draw_networkx_labels(G, pos, font_size=10, font_family='sans-serif')
    
    edge_labels = {(u, v): f"×{d['weight']}" for u, v, d in G.edges(data=True)}
    nx.draw_networkx_edge_labels(G, pos, edge_labels=edge_labels, font_size=9)
    
    plt.title('错误类型-规范不足-行为特征关联网络图\n(连线数字表示共现学生数)', size=14)
    plt.axis('off')
    plt.tight_layout()
    plt.savefig(f'{output_prefix}_network.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # 输出网络数据
    network_json = {
        'nodes': [{'id': n[0], 'label': n[1], 'type': 'error' if n[0].startswith('E_') else 'norm' if '规范不足' in n[0] else 'behavior'} 
                  for n in nodes_set],
        'edges': [{'source': src, 'target': tgt, 'weight': w} for (src, tgt), w in edge_weights.items()]
    }
    with open(f'{output_prefix}_network_data.json', 'w', encoding='utf-8') as f:
        json.dump(network_json, f, ensure_ascii=False, indent=2)
    
    return network_json

# ==================== 4. 规范度-掌握度相关分析 ====================
def plot_norm_mastery_correlation(df, output_prefix):
    # 计算规范度总分与认知属性掌握总数的相关性
    corr_value = df['规范度总分'].corr(df['认知属性掌握总数'])
    
    plt.figure(figsize=(8, 6))
    scatter = plt.scatter(df['规范度总分'], df['认知属性掌握总数'], 
                         c=df['是否有涂改'], cmap='viridis', s=200, alpha=0.8,
                         edgecolors='k', linewidth=1)
    
    # 添加回归线
    z = np.polyfit(df['规范度总分'], df['认知属性掌握总数'], 1)
    p = np.poly1d(z)
    plt.plot(df['规范度总分'], p(df['规范度总分']), "r--", alpha=0.8, 
             label=f'线性拟合 (r={corr_value:.3f})')
    
    # 标注每个点
    for idx, row in df.iterrows():
        plt.annotate(idx, (row['规范度总分']+0.05, row['认知属性掌握总数']+0.05), 
                    fontsize=9)
    
    plt.colorbar(scatter, label='是否有涂改 (0=无, 1=有)')
    plt.xlabel('解题规范度总分 (0-6分)', fontsize=12)
    plt.ylabel('认知属性掌握总数 (0-5分)', fontsize=12)
    plt.title(f'解题规范度与知识掌握度的相关性分析\n(斯皮尔曼相关系数 r={corr_value:.3f})', size=14)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f'{output_prefix}_correlation.png', dpi=300)
    plt.show()
    
    # 输出相关数据
    corr_json = {
        'correlation_coefficient': round(corr_value, 4),
        'data_points': df[['规范度总分', '认知属性掌握总数', '是否有涂改']].round(3).to_dict(orient='index'),
        'regression_line': {
            'slope': float(z[0]),
            'intercept': float(z[1])
        }
    }
    with open(f'{output_prefix}_correlation_data.json', 'w', encoding='utf-8') as f:
        json.dump(corr_json, f, ensure_ascii=False, indent=2)
    
    return corr_json

# ==================== 5. 认知属性关联热力图 ====================
def plot_cognitive_attribute_heatmap(df, output_prefix):
    # 选择有足够数据的认知属性（排除缺失过多的）
    attr_cols = ['A1', 'A2', 'A3', 'A4', 'A5']
    # 只保留在至少4个学生中有数据的属性（此处A3,A4数据较少，但为了演示保留）
    attr_data = df[attr_cols].replace(-1, np.nan)
    
    # 计算Phi系数（二分类变量的相关性）
    from scipy.stats import chi2_contingency
    import itertools
    
    corr_matrix = pd.DataFrame(np.nan, index=attr_cols, columns=attr_cols)
    
    for attr1, attr2 in itertools.combinations(attr_cols, 2):
        # 仅使用两个属性都有有效数据的学生
        valid_data = attr_data[[attr1, attr2]].dropna()
        if len(valid_data) >= 3:  # 小样本要求
            # 创建列联表
            crosstab = pd.crosstab(valid_data[attr1] >= 0.5, valid_data[attr2] >= 0.5)
            if crosstab.shape == (2, 2):
                try:
                    chi2, _, _, _ = chi2_contingency(crosstab)
                    n = crosstab.sum().sum()
                    phi = np.sqrt(chi2 / n)
                    corr_matrix.loc[attr1, attr2] = phi
                    corr_matrix.loc[attr2, attr1] = phi
                except:
                    pass
    
    np.fill_diagonal(corr_matrix.values, 1.0)
    
    # 绘制热力图
    plt.figure(figsize=(8, 6))
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool), k=1)
    sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='coolwarm', 
                center=0, square=True, linewidths=1, 
                cbar_kws={'label': 'Phi相关系数'}, mask=mask)
    plt.title('认知属性间关联性热力图\n(基于二分类掌握状态，样本数有限)', size=14)
    plt.tight_layout()
    plt.savefig(f'{output_prefix}_heatmap.png', dpi=300)
    plt.show()
    
    # 输出热力图数据
    heatmap_json = {
        'correlation_matrix': corr_matrix.round(4).replace(np.nan, None).to_dict(),
        'note': '注意：A3、A4属性数据仅来自部分学生(S01-S04)，相关性解释需谨慎。'
    }
    with open(f'{output_prefix}_heatmap_data.json', 'w', encoding='utf-8') as f:
        json.dump(heatmap_json, f, ensure_ascii=False, indent=2)
    
    return heatmap_json

# ==================== 6. 生成教学干预策略表 ====================
def generate_intervention_table(df, cluster_json, network_json):
    """基于聚类和关联分析结果，生成初步的教学干预策略表"""
    
    interventions = []
    
    # 基于聚类结果
    for cluster_id, center in cluster_json['cluster_centers'].items():
        if center.get('A1', 0) < 0.5:
            interventions.append({
                '目标群体': f'Cluster {cluster_id} (资金时间价值薄弱)',
                '主要特征': f"A1掌握率低({center.get('A1', 0):.2f})，规范度{center.get('规范度总分', 0):.1f}",
                '干预策略': '1. 基础公式微课复习；2. 分步计算模板训练；3. 强调现金流量图时点标注'
            })
        elif center.get('规范度总分', 0) < 5:
            interventions.append({
                '目标群体': f'Cluster {cluster_id} (解题规范不足)',
                '主要特征': f"规范度较低({center.get('规范度总分', 0):.1f})，涂改较多({center.get('是否有涂改', 0):.2f})",
                '干预策略': '1. 规范化解题步骤示范；2. 同伴互评规范；3. 提供解题 checklist'
            })
    
    # 基于关联网络结果
    strong_edges = [e for e in network_json['edges'] if e['weight'] >= 2]
    for edge in strong_edges:
        if edge['source'].startswith('E_'):
            interventions.append({
                '目标群体': f'出现{edge["source"]}错误的学生',
                '主要特征': f"该错误与「{edge['target']}」强关联(共现{edge['weight']}次)",
                '干预策略': f'针对性强化训练：针对{edge["source"]}，重点纠正{edge["target"]}问题'
            })
    
    # 转换为DataFrame
    intervention_df = pd.DataFrame(interventions).drop_duplicates()
    return intervention_df

# ==================== 主程序 ====================
def main():
    # 1. 加载数据
    df, metadata = load_and_preprocess_data('student_diagnosis_data.json')
    print("数据加载完成。学生数:", len(df))
    print("\n数据预览:")
    print(df.head())
    
    output_prefix = 'analysis_output'
    
    # 2. 聚类分析
    print("\n正在进行聚类分析...")
    df_with_cluster, cluster_data = perform_clustering_and_plot(df, output_prefix)
    
    # 3. 关联网络分析
    print("正在进行关联网络分析...")
    network_data = plot_error_behavior_network(df_with_cluster, metadata, output_prefix)
    
    # 4. 相关性分析
    print("正在进行规范度-掌握度相关性分析...")
    corr_data = plot_norm_mastery_correlation(df_with_cluster, output_prefix)
    
    # 5. 认知属性热力图
    print("正在进行认知属性关联分析...")
    heatmap_data = plot_cognitive_attribute_heatmap(df_with_cluster, output_prefix)
    
    # 6. 生成干预策略表
    print("生成教学干预策略表...")
    intervention_df = generate_intervention_table(df_with_cluster, cluster_data, network_data)
    
    print("\n" + "="*50)
    print("分析完成！生成以下文件:")
    print(f"1. 图表文件: {output_prefix}_*.png")
    print(f"2. JSON数据文件: {output_prefix}_*.json")
    
    # 保存干预策略表
    intervention_df.to_csv(f'{output_prefix}_intervention_strategies.csv', index=False, encoding='utf-8-sig')
    print(f"3. 教学干预策略表: {output_prefix}_intervention_strategies.csv")
    
    print("\n关键发现摘要:")
    print(f"- 学生可聚类为 {len(cluster_data['cluster_centers'])} 个典型群体")
    print(f"- 规范度与掌握度相关系数: {corr_data['correlation_coefficient']:.3f}")
    print(f"- 发现 {len(network_data['edges'])} 组错误-行为关联")
    
    # 生成综合报告
    summary = {
        'sample_size': len(df),
        'clusters_identified': len(cluster_data['cluster_centers']),
        'norm_mastery_correlation': corr_data['correlation_coefficient'],
        'strong_associations_count': len([e for e in network_data['edges'] if e['weight'] >= 2]),
        'intervention_strategies_generated': len(intervention_df),
        'notes': [
            "此为小样本探索性分析，结果具有启发性但需扩大样本验证。",
            "A3、A4属性数据不完整，热力图结果需谨慎解读。",
            "关联规则基于共现统计，不代表因果关系。"
        ]
    }
    
    with open(f'{output_prefix}_summary.json', 'w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    
    print(f"\n综合分析摘要已保存至: {output_prefix}_summary.json")

if __name__ == '__main__':
    main()