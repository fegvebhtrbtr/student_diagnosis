import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# ==================== 加载数据 ====================
def load_data(filepath):
    with open(filepath, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    records = []
    for s in data['students']:
        record = {'ID': s['id']}
        # 认知属性（缺失填充为NaN）
        for attr in ['A1', 'A2', 'A3', 'A4', 'A5']:
            record[attr] = s['cognitive_attributes'].get(attr, np.nan)
        # 规范分项
        for norm, score in s['norm_scores'].items():
            record[f'norm_{norm}'] = score
        # 错误类型（二值）
        for err in ['E_DiscountPeriod', 'E_IRR_Interpolation', 'E_TimePoint']:
            record[err] = 1 if err in s['errors'] else 0
        # 行为特征
        record['has_correction'] = 1 if s['process_features']['has_correction'] else 0
        record['step_count'] = s['process_features']['step_count']
        record['confidence'] = s['process_features']['confidence']
        records.append(record)
    
    df = pd.DataFrame(records).set_index('ID')
    return df

# ==================== 1. 认知状态演进桑基图（模拟纵向数据）====================
def create_sankey_data():
    """由于当前数据为单一时点，我们模拟一个合理的状态转移示例用于方法论展示"""
    # 定义状态节点: 0:未掌握, 1:部分掌握, 2:掌握
    nodes = ['A1_未掌握', 'A1_部分掌握', 'A1_掌握',
             'A2_未掌握', 'A2_掌握',  # A2在学生中均为掌握，故不设部分掌握
             'A3_未掌握', 'A3_掌握']
    
    # 模拟从第一次作业到第二次作业的状态转移（基于观察的合理推测）
    links = {
        'source': [0, 0, 1, 2, 3, 5, 5],  # 源节点索引
        'target': [1, 2, 2, 2, 4, 6, 6],  # 目标节点索引
        'value':  [2, 1, 3, 4, 6, 2, 1]   # 转移学生数量（模拟值）
    }
    
    # 计算节点颜色（按属性分组）
    node_colors = []
    color_palette = plt.cm.Set2(np.linspace(0, 1, 8))
    for i, node in enumerate(nodes):
        if 'A1' in node:
            node_colors.append(color_palette[0])
        elif 'A2' in node:
            node_colors.append(color_palette[1])
        elif 'A3' in node:
            node_colors.append(color_palette[2])
    
    sankey_json = {
        'nodes': nodes,
        'links': links,
        'node_colors': [list(color) for color in node_colors],
        'note': '此为基于方法论的模拟数据，展示如何可视化认知状态转移。实际应用需纵向数据。'
    }
    return sankey_json

def plot_sankey_diagram(sankey_data, output_file):
    """使用Matplotlib的Sankey函数绘制简易桑基图（实际研究中建议使用plotly）"""
    from matplotlib.sankey import Sankey
    
    fig, ax = plt.subplots(figsize=(12, 8))
    sankey = Sankey(ax=ax, scale=0.01, offset=0.2)
    
    # 简化的桑基图示例（由于matplotlib sankey功能有限，这里展示基本原理）
    # 实际论文中建议使用plotly生成交互式桑基图
    nodes = sankey_data['nodes']
    links = sankey_data['links']
    
    # 为每个节点创建位置
    node_positions = {}
    for i, node in enumerate(nodes):
        attr = node.split('_')[0]
        if attr == 'A1':
            node_positions[i] = (0.1, 0.2 + i*0.1)
        elif attr == 'A2':
            node_positions[i] = (0.5, 0.3 + (i-3)*0.15)
        elif attr == 'A3':
            node_positions[i] = (0.9, 0.4 + (i-5)*0.2)
    
    # 绘制连接
    for src, tgt, val in zip(links['source'], links['target'], links['value']):
        ax.annotate('', 
                   xy=node_positions[tgt], 
                   xytext=node_positions[src],
                   arrowprops=dict(arrowstyle='->', 
                                  lw=val*0.5, 
                                  color='gray', 
                                  alpha=0.6,
                                  connectionstyle="arc3,rad=0.2"))
        # 在箭头中间添加流量值
        mid_x = (node_positions[src][0] + node_positions[tgt][0]) / 2
        mid_y = (node_positions[src][1] + node_positions[tgt][1]) / 2
        ax.text(mid_x, mid_y, str(val), fontsize=9, 
                bbox=dict(boxstyle='round,pad=0.3', facecolor='yellow', alpha=0.7))
    
    # 绘制节点
    for i, (node, color) in enumerate(zip(nodes, sankey_data['node_colors'])):
        ax.plot(node_positions[i][0], node_positions[i][1], 'o', 
                markersize=15, color=color, alpha=0.8)
        ax.text(node_positions[i][0], node_positions[i][1]-0.03, 
                node, fontsize=9, ha='center')
    
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_title('图2: 认知属性状态转移桑基图（模拟纵向数据）\n箭头宽度表示学生数量，展示从"未掌握"到"掌握"的典型路径', 
                 fontsize=14, pad=20)
    ax.axis('off')
    plt.tight_layout()
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    plt.show()
    
    # 保存桑基图数据
    with open(output_file.replace('.png', '_data.json'), 'w', encoding='utf-8') as f:
        json.dump(sankey_data, f, ensure_ascii=False, indent=2)

# ==================== 2. 多变量t-SNE降维散点图 ====================
def plot_tsne_visualization(df, output_file):
    """使用t-SNE将高维学生特征降维到2D空间"""
    # 选择所有学生都有的特征进行降维
    tsne_features = ['A1', 'A2', 'norm_flowchart', 'norm_formula', 'has_correction', 'step_count']
    tsne_df = df[tsne_features].fillna(df[tsne_features].mean())  # 用均值填充缺失
    
    # 标准化
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(tsne_df)
    
    # 执行t-SNE降维
    tsne = TSNE(n_components=2, random_state=42, perplexity=2, init='pca')
    X_tsne = tsne.fit_transform(X_scaled)
    
    # 根据A1掌握情况着色（或使用聚类标签）
    df_tsne = df.copy()
    df_tsne['tsne_x'] = X_tsne[:, 0]
    df_tsne['tsne_y'] = X_tsne[:, 1]
    
    # 创建基于错误类型的分类标签
    def get_error_profile(row):
        if row['E_DiscountPeriod'] == 1:
            return '期数错配型'
        elif row['E_IRR_Interpolation'] == 1:
            return '精度不足型'
        elif row['E_TimePoint'] == 1:
            return '时点错误型'
        else:
            return '无错误型'
    
    df_tsne['error_profile'] = df_tsne.apply(get_error_profile, axis=1)
    
    # 绘制t-SNE散点图
    plt.figure(figsize=(10, 8))
    scatter = plt.scatter(df_tsne['tsne_x'], df_tsne['tsne_y'], 
                         c=df_tsne['A1'],  # 用A1掌握程度着色
                         cmap='viridis', 
                         s=300, 
                         alpha=0.8,
                         edgecolors='k',
                         linewidth=1.5)
    
    # 添加学生ID标签
    for idx, row in df_tsne.iterrows():
        plt.annotate(idx, (row['tsne_x']+0.1, row['tsne_y']+0.1), 
                    fontsize=10, fontweight='bold')
    
    # 添加误差剖面标记
    profile_markers = {'期数错配型': 'X', '精度不足型': 's', 
                      '时点错误型': 'D', '无错误型': 'o'}
    for profile, marker in profile_markers.items():
        subset = df_tsne[df_tsne['error_profile'] == profile]
        if len(subset) > 0:
            plt.scatter(subset['tsne_x'], subset['tsne_y'], 
                       marker=marker, s=50, color='red', 
                       label=profile, alpha=0.6)
    
    plt.colorbar(scatter, label='A1: 资金时间价值掌握程度 (0=未掌握, 1=掌握)')
    plt.xlabel('t-SNE Component 1', fontsize=12)
    plt.ylabel('t-SNE Component 2', fontsize=12)
    plt.title('图3: 学生特征t-SNE降维可视化\n(基于认知属性、规范度与行为特征的二维投影)', 
              fontsize=14, pad=20)
    plt.legend(title='错误类型剖面')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_file, dpi=300)
    plt.show()
    
    # 保存t-SNE数据
    tsne_json = {
        'tsne_coordinates': df_tsne[['tsne_x', 'tsne_y']].round(4).to_dict(orient='index'),
        'feature_importances': dict(zip(tsne_features, 
                                       np.abs(np.corrcoef(X_scaled, X_tsne[:, 0])[0:len(tsne_features), -1]))),
        'error_profiles': df_tsne['error_profile'].to_dict(),
        'note': 't-SNE参数: perplexity=2, PCA初始化, 随机种子42'
    }
    
    with open(output_file.replace('.png', '_data.json'), 'w', encoding='utf-8') as f:
        json.dump(tsne_json, f, ensure_ascii=False, indent=2)
    
    return tsne_json

# ==================== 3. 规范-错误关联和弦图 ====================
def plot_chord_diagram(df, output_file):
    """创建规范维度与错误类型之间的关联和弦图"""
    # 计算规范不足（评分<2）与错误类型的共现矩阵
    norm_columns = ['norm_flowchart', 'norm_formula', 'norm_unit']
    error_columns = ['E_DiscountPeriod', 'E_IRR_Interpolation', 'E_TimePoint']
    
    # 创建规范不足标记
    norm_deficit = (df[norm_columns] < 2).astype(int)
    norm_deficit.columns = [col.replace('norm_', 'deficit_') for col in norm_columns]
    
    # 计算关联矩阵
    association_matrix = pd.DataFrame(index=norm_deficit.columns, columns=error_columns)
    for norm in norm_deficit.columns:
        for err in error_columns:
            # 计算Jaccard相似系数作为关联强度
            intersection = ((norm_deficit[norm] == 1) & (df[err] == 1)).sum()
            union = ((norm_deficit[norm] == 1) | (df[err] == 1)).sum()
            association_matrix.loc[norm, err] = intersection / union if union > 0 else 0
    
    association_matrix = association_matrix.astype(float)
    
    # 创建和弦图数据
    nodes = list(norm_deficit.columns) + list(error_columns)
    node_colors = plt.cm.tab20c(np.linspace(0, 1, len(nodes)))
    
    # 绘制和弦图（使用弦图简化表示）
    fig, ax = plt.subplots(figsize=(10, 8), subplot_kw=dict(polar=True))
    
    # 计算节点位置
    n_nodes = len(nodes)
    angles = np.linspace(0, 2 * np.pi, n_nodes, endpoint=False).tolist()
    
    # 绘制节点弧段
    for i, (node, angle) in enumerate(zip(nodes, angles)):
        # 绘制节点块
        radius = 1.0
        width = 2 * np.pi / n_nodes * 0.9
        ax.bar(angle, radius, width=width, bottom=0.8, 
               color=node_colors[i], edgecolor='white', 
               alpha=0.8, label=node)
        
        # 添加节点标签
        rotation = np.degrees(angle)
        if angle < np.pi:
            rotation -= 90
        else:
            rotation += 90
        ax.text(angle, 1.2, node.replace('deficit_', '规范不足_').replace('E_', ''), 
                rotation=rotation, ha='center', va='center', fontsize=10)
    
    # 绘制关联弦
    for i, norm in enumerate(norm_deficit.columns):
        for j, err in enumerate(error_columns):
            strength = association_matrix.loc[norm, err]
            if strength > 0:
                # 绘制连接弦
                start_angle = angles[i]
                end_angle = angles[len(norm_deficit.columns) + j]
                
                # 创建贝塞尔曲线表示连接
                t = np.linspace(0, 1, 50)
                curve_radius = 0.5 + strength * 0.3
                
                # 计算控制点
                theta = np.linspace(start_angle, end_angle, len(t))
                r = curve_radius * (1 + 0.2 * np.sin(np.pi * t))
                
                x = r * np.cos(theta)
                y = r * np.sin(theta)
                
                ax.plot(theta, r, color='gray', alpha=0.6 * strength, 
                       linewidth=strength * 5, solid_capstyle='round')
    
    ax.set_ylim(0, 1.5)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.spines.clear()
    plt.title('图4: 规范不足与错误类型关联和弦图\n弦的粗细表示Jaccard关联强度', fontsize=14, pad=20)
    plt.legend(bbox_to_anchor=(1.3, 1.0), title='图例')
    plt.tight_layout()
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    plt.show()
    
    # 保存和弦图数据
    chord_json = {
        'association_matrix': association_matrix.round(4).to_dict(),
        'nodes': nodes,
        'node_colors': [list(color) for color in node_colors],
        'note': '关联强度计算采用Jaccard相似系数：交集大小/并集大小'
    }
    
    with open(output_file.replace('.png', '_data.json'), 'w', encoding='utf-8') as f:
        json.dump(chord_json, f, ensure_ascii=False, indent=2)
    
    return chord_json

# ==================== 4. 个体-群体对比复合图 ====================
def plot_radar_box_composite(df, output_file):
    """创建雷达图与箱线图的复合图表，展示个体在群体中的位置"""
    # 选择完整的数据（A1-A5都有的学生）
    complete_data = df[['A1', 'A2', 'A3', 'A4', 'A5']].dropna()
    
    if len(complete_data) < 3:
        print("完整数据不足，无法生成复合图")
        return None
    
    # 创建图形和两个子图
    fig = plt.figure(figsize=(16, 8))
    
    # 子图1: 箱线图展示群体分布
    ax1 = plt.subplot(1, 2, 1)
    
    # 准备箱线图数据
    box_data = [complete_data[attr].dropna() for attr in ['A1', 'A2', 'A3', 'A4', 'A5']]
    box_positions = np.arange(1, len(box_data) + 1)
    
    # 绘制箱线图
    box_plot = ax1.boxplot(box_data, positions=box_positions, 
                          patch_artist=True,
                          widths=0.6,
                          showmeans=True,
                          meanprops={'marker': 'D', 'markerfacecolor': 'red', 'markersize': 8})
    
    # 设置箱线图颜色
    colors = plt.cm.Pastel1(np.linspace(0, 1, len(box_data)))
    for patch, color in zip(box_plot['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    
    # 添加个体数据点（抖动以避免重叠）
    for i, attr in enumerate(['A1', 'A2', 'A3', 'A4', 'A5']):
        y = complete_data[attr].values
        x = np.random.normal(box_positions[i], 0.05, size=len(y))
        ax1.scatter(x, y, alpha=0.6, s=60, edgecolors='k', linewidth=0.5)
    
    ax1.set_xticks(box_positions)
    ax1.set_xticklabels([f'A{i+1}\nn={len(complete_data[attr].dropna())}' 
                        for i, attr in enumerate(['A1', 'A2', 'A3', 'A4', 'A5'])],
                       fontsize=10)
    ax1.set_ylabel('掌握程度 (0=未掌握, 1=掌握)', fontsize=12)
    ax1.set_title('群体认知属性掌握分布', fontsize=13, pad=15)
    ax1.grid(True, alpha=0.3, linestyle='--')
    ax1.set_ylim(-0.1, 1.1)
    
    # 子图2: 雷达图展示典型个体
    ax2 = plt.subplot(1, 2, 2, projection='polar')
    
    # 选择两个典型个体：一个掌握良好(S02)，一个有待改进(S01)
    cases = {
        'S02 (掌握良好型)': df.loc['S02', ['A1', 'A2', 'A3', 'A4', 'A5']].fillna(0).tolist(),
        'S01 (期数错配型)': df.loc['S01', ['A1', 'A2', 'A3', 'A4', 'A5']].fillna(0).tolist()
    }
    
    # 雷达图角度
    attributes = ['A1:资金时间\n价值', 'A2:现金流\n量图', 'A3:NPV\n计算', 
                 'A4:IRR\n计算', 'A5:静态回收\n期计算']
    angles = np.linspace(0, 2 * np.pi, len(attributes), endpoint=False).tolist()
    angles += angles[:1]  # 闭合
    
    # 绘制每个案例
    colors = ['#2ca02c', '#d62728']
    line_styles = ['-', '--']
    
    for idx, (case_name, values) in enumerate(cases.items()):
        values += values[:1]  # 闭合
        ax2.plot(angles, values, line_styles[idx], linewidth=2.5, 
                label=case_name, color=colors[idx])
        ax2.fill(angles, values, alpha=0.1, color=colors[idx])
    
    # 设置雷达图参数
    ax2.set_xticks(angles[:-1])
    ax2.set_xticklabels(attributes, fontsize=10)
    ax2.set_ylim(0, 1)
    ax2.set_yticks([0, 0.5, 1])
    ax2.set_yticklabels(['未掌握', '部分', '掌握'], fontsize=9)
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc='upper right', bbox_to_anchor=(1.4, 1.0), fontsize=10)
    ax2.set_title('典型个体认知属性剖面雷达图', fontsize=13, pad=20)
    
    plt.suptitle('图5: 群体分布与个体剖面对比分析', fontsize=16, y=1.05)
    plt.tight_layout()
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    plt.show()
    
    # 保存复合图数据
    composite_json = {
        'boxplot_stats': {
            attr: {
                'mean': float(complete_data[attr].mean()),
                'median': float(complete_data[attr].median()),
                'q1': float(complete_data[attr].quantile(0.25)),
                'q3': float(complete_data[attr].quantile(0.75)),
                'min': float(complete_data[attr].min()),
                'max': float(complete_data[attr].max()),
                'n': int(complete_data[attr].count())
            } for attr in ['A1', 'A2', 'A3', 'A4', 'A5']
        },
        'individual_profiles': cases,
        'note': '基于完整数据的学生(S01-S04)分析。S09、S10因数据不完整未纳入箱线图。'
    }
    
    with open(output_file.replace('.png', '_data.json'), 'w', encoding='utf-8') as f:
        json.dump(composite_json, f, ensure_ascii=False, indent=2)
    
    return composite_json

# ==================== 主程序 ====================
def main():
    # 加载数据
    df = load_data('student_diagnosis_data.json')
    print(f"数据加载完成，共{len(df)}名学生")
    
    # 1. 生成桑基图（模拟纵向数据）
    print("生成认知状态演进桑基图...")
    sankey_data = create_sankey_data()
    plot_sankey_diagram(sankey_data, 'advanced_sankey.png')
    
    # 2. 生成t-SNE降维图
    print("生成t-SNE降维可视化图...")
    tsne_data = plot_tsne_visualization(df, 'advanced_tsne.png')
    
    # 3. 生成和弦图
    print("生成规范-错误关联和弦图...")
    chord_data = plot_chord_diagram(df, 'advanced_chord.png')
    
    # 4. 生成复合图
    print("生成个体-群体对比复合图...")
    composite_data = plot_radar_box_composite(df, 'advanced_composite.png')
    
    # 生成综合分析报告
    summary = {
        'analysis_summary': {
            'sankey_note': '桑基图展示了认知状态转移的理论框架，需纵向数据验证',
            'tsne_insight': f't-SNE揭示了{len(df)}名学生在高维空间中的分布结构',
            'chord_insight': '和弦图可视化规范不足与错误类型的复杂关联模式',
            'composite_insight': '复合图同时呈现群体统计特征与典型个体剖面'
        },
        'methodological_contribution': [
            '引入动态可视化（桑基图）展示学习路径理论模型',
            '应用非线性降维（t-SNE）揭示学生潜在分组结构',
            '使用和弦图表达多对多关联关系的强度与方向',
            '创新复合图表设计，整合群体统计与个体诊断'
        ],
        'recommendations_for_full_study': [
            '收集纵向数据以实证状态转移模型',
            '扩大样本量以增强统计结论的可靠性',
            '增加过程性数据采集（如时间戳、草图序列）',
            '设计对照组以验证干预措施的有效性'
        ]
    }
    
    with open('advanced_analysis_summary.json', 'w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    
    print("\n" + "="*60)
    print("高级分析完成！生成以下文件：")
    print("1. advanced_sankey.png        - 认知状态演进桑基图（模拟）")
    print("2. advanced_tsne.png          - t-SNE降维散点图")
    print("3. advanced_chord.png         - 规范-错误关联和弦图")
    print("4. advanced_composite.png     - 个体-群体对比复合图")
    print("5. *_data.json (4个文件)     - 各图表的源数据")
    print("6. advanced_analysis_summary.json - 综合分析报告")
    print("\n这些图表和数据分析方法可直接用于SCI论文的方法与结果部分。")

if __name__ == '__main__':
    main()