import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.manifold import TSNE
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import networkx as nx
import matplotlib.gridspec as gridspec
from scipy.stats import chi2_contingency
import warnings
warnings.filterwarnings('ignore')

# Set global font to English
plt.rcParams['font.sans-serif'] = ['Arial', 'Helvetica', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# ==================== Data Loading ====================
def load_data():
    """Load raw data from JSON format"""
    data = {
        "students": [
            {
                "id": "S01",
                "cognitive_attributes": {"A1": 0, "A2": 1, "A3": 0, "A4": 0, "A5": 1},
                "norm_scores": {"flowchart": 2, "formula": 1, "unit": 2},
                "errors": ["E_DiscountPeriod"],
                "process_features": {"step_count": 6, "has_correction": True, "deviation_rate_npv": 0.08, "confidence": 0.90}
            },
            {
                "id": "S02",
                "cognitive_attributes": {"A1": 1, "A2": 1, "A3": 1, "A4": 1, "A5": 1},
                "norm_scores": {"flowchart": 2, "formula": 2, "unit": 2},
                "errors": [],
                "process_features": {"step_count": 7, "has_correction": False, "deviation_rate_npv": 0.5, "confidence": 0.95}
            },
            {
                "id": "S03",
                "cognitive_attributes": {"A1": 0, "A2": 1, "A3": 0, "A4": 0, "A5": 1},
                "norm_scores": {"flowchart": 2, "formula": 1, "unit": 2},
                "errors": ["E_DiscountPeriod"],
                "process_features": {"step_count": 5, "has_correction": True, "deviation_rate_npv": 46.86, "confidence": 0.85}
            },
            {
                "id": "S04",
                "cognitive_attributes": {"A1": 1, "A2": 1, "A3": 1, "A4": 0, "A5": 1},
                "norm_scores": {"flowchart": 2, "formula": 1, "unit": 2},
                "errors": ["E_IRR_Interpolation"],
                "process_features": {"step_count": 6, "has_correction": True, "deviation_rate_irr": -0.62, "confidence": 0.90}
            },
            {
                "id": "S09",
                "cognitive_attributes": {"A1": 0.5, "A2": 1},
                "norm_scores": {"flowchart": 2, "formula": 1, "unit": 2},
                "errors": ["E_TimePoint"],
                "process_features": {"step_count": 3, "has_correction": True, "deviation_rate_pv": 5.15, "confidence": 0.88}
            },
            {
                "id": "S10",
                "cognitive_attributes": {"A1": 1, "A2": 1},
                "norm_scores": {"flowchart": 2, "formula": 2, "unit": 2},
                "errors": [],
                "process_features": {"step_count": 3, "has_correction": False, "deviation_rate_pv": 0.0, "confidence": 0.95}
            }
        ]
    }
    
    records = []
    for s in data['students']:
        record = {'ID': s['id']}
        for attr in ['A1', 'A2', 'A3', 'A4', 'A5']:
            record[attr] = s['cognitive_attributes'].get(attr, -1)
        for norm, score in s['norm_scores'].items():
            record[f'norm_{norm}'] = score
        for err in ['E_DiscountPeriod', 'E_IRR_Interpolation', 'E_TimePoint']:
            record[err] = 1 if err in s['errors'] else 0
        record['has_correction'] = 1 if s['process_features']['has_correction'] else 0
        record['step_count'] = s['process_features']['step_count']
        record['confidence'] = s['process_features']['confidence']
        
        record['norm_total'] = sum(s['norm_scores'].values())
        cognitive_values = [v for v in s['cognitive_attributes'].values() if isinstance(v, (int, float))]
        record['cognitive_total'] = sum(cognitive_values)
        
        records.append(record)
    
    df = pd.DataFrame(records).set_index('ID')
    return df

# ==================== 1. t-SNE Visualization ====================
def create_tsne_subplot(ax, df):
    tsne_features = ['A1', 'A2', 'norm_flowchart', 'norm_formula', 'has_correction', 'step_count']
    tsne_df = df[tsne_features].copy()
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(tsne_df)
    
    tsne = TSNE(n_components=2, random_state=42, perplexity=2, init='pca')
    X_tsne = tsne.fit_transform(X_scaled)
    
    df_tsne = df.copy()
    df_tsne['tsne_x'] = X_tsne[:, 0]
    df_tsne['tsne_y'] = X_tsne[:, 1]
    
    def get_error_profile(row):
        if row['E_DiscountPeriod'] == 1:
            return 'DiscountError'
        elif row['E_IRR_Interpolation'] == 1:
            return 'IRRError'
        elif row['E_TimePoint'] == 1:
            return 'TimepointError'
        else:
            return 'NoError'
    
    df_tsne['error_profile'] = df_tsne.apply(get_error_profile, axis=1)
    
    scatter = ax.scatter(df_tsne['tsne_x'], df_tsne['tsne_y'], 
                        c=df_tsne['A1'], cmap='viridis', 
                        s=150, alpha=0.8, edgecolors='k', linewidth=1)
    
    for idx, row in df_tsne.iterrows():
        ax.text(row['tsne_x']+0.2, row['tsne_y']+0.2, idx, 
                fontsize=8, fontweight='bold', alpha=0.8)
    
    profile_markers = {'DiscountError': 'X', 'IRRError': 's', 
                      'TimepointError': 'D', 'NoError': 'o'}
    colors = {'DiscountError': 'red', 'IRRError': 'blue', 
             'TimepointError': 'green', 'NoError': 'gray'}
    
    for profile, marker in profile_markers.items():
        subset = df_tsne[df_tsne['error_profile'] == profile]
        if len(subset) > 0:
            ax.scatter(subset['tsne_x'], subset['tsne_y'], 
                      marker=marker, s=40, color=colors[profile], 
                      label=profile, alpha=0.6)
    
    ax.set_xlabel('t-SNE Component 1', fontsize=9)
    ax.set_ylabel('t-SNE Component 2', fontsize=9)
    ax.set_title('A: t-SNE Visualization\n(Student Feature Projection)', fontsize=10, pad=10)
    ax.grid(True, alpha=0.2, linestyle='--')
    ax.legend(title='Error Type', fontsize=7, title_fontsize=8, loc='upper right')
    
    return ax

# ==================== 2. Clustering Radar Chart ====================
def create_radar_subplot(ax, df):
    cluster_features = ['A1', 'A2', 'norm_total', 'has_correction', 'step_count']
    X = df[cluster_features].fillna(0)
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    n_clusters = min(3, len(df)-1)
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    clusters = kmeans.fit_predict(X_scaled)
    
    cluster_df_with_labels = X.copy()
    cluster_df_with_labels['Cluster'] = clusters
    cluster_means = cluster_df_with_labels.groupby('Cluster')[cluster_features].mean()
    
    angles = np.linspace(0, 2 * np.pi, len(cluster_features), endpoint=False).tolist()
    angles += angles[:1]
    
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c']
    
    for idx, (cluster, row) in enumerate(cluster_means.iterrows()):
        values = row.tolist()
        values += values[:1]
        ax.plot(angles, values, 'o-', linewidth=1.5, label=f'Cluster {cluster}', color=colors[idx])
        ax.fill(angles, values, alpha=0.1, color=colors[idx])
    
    ax.set_xticks(angles[:-1])
    feature_labels = ['A1', 'A2', 'Norm', 'Correction', 'Steps']
    ax.set_xticklabels(feature_labels, fontsize=8)
    ax.set_ylim(0, max(cluster_means.max()) * 1.2)
    ax.set_title('B: Student Clusters Radar Chart', fontsize=10, pad=20)
    ax.legend(loc='upper right', fontsize=7, bbox_to_anchor=(1.3, 1.0))
    
    return ax

# ==================== 3. Heatmap (Fixed Version) ====================
def create_heatmap_subplot(ax, df):
    attr_cols = ['A1', 'A2', 'A3', 'A4', 'A5']
    attr_data = df[attr_cols].replace(-1, np.nan)
    
    corr_matrix = pd.DataFrame(np.zeros((len(attr_cols), len(attr_cols))), 
                               index=attr_cols, columns=attr_cols)
    
    for i, attr1 in enumerate(attr_cols):
        for j, attr2 in enumerate(attr_cols):
            if i <= j:
                valid_data = attr_data[[attr1, attr2]].dropna()
                if len(valid_data) >= 3:
                    try:
                        crosstab = pd.crosstab(
                            valid_data[attr1] >= 0.5, 
                            valid_data[attr2] >= 0.5
                        )
                        
                        if crosstab.shape == (2, 2):
                            chi2, _, _, _ = chi2_contingency(crosstab)
                            n = crosstab.sum().sum()
                            phi = np.sqrt(chi2 / n)
                            corr_matrix.loc[attr1, attr2] = phi
                            corr_matrix.loc[attr2, attr1] = phi
                    except Exception:
                        corr_matrix.loc[attr1, attr2] = 0
                        corr_matrix.loc[attr2, attr1] = 0
    
    np.fill_diagonal(corr_matrix.values, 1.0)
    
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool), k=1)
    sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='coolwarm', 
                center=0, square=True, linewidths=0.5, 
                cbar_kws={'label': 'Phi Correlation'}, mask=mask, ax=ax,
                annot_kws={'size': 8})
    
    ax.set_title('C: Cognitive Attribute Correlation', fontsize=10, pad=10)
    
    return ax

# ==================== 4. Network Graph ====================
def create_network_subplot(ax, df):
    edges = []
    nodes_set = set()
    
    error_types = ['E_DiscountPeriod', 'E_IRR_Interpolation', 'E_TimePoint']
    norm_items = ['norm_flowchart', 'norm_formula', 'norm_unit']
    
    for idx, row in df.iterrows():
        for err in error_types:
            if row[err] == 1:
                nodes_set.add((err, err))
                for norm in norm_items:
                    if row[norm] < 2:
                        norm_name = f"Low{norm.split('_')[1].title()}"
                        nodes_set.add((norm_name, norm_name))
                        edges.append((err, norm_name))
        
        for err in error_types:
            if row[err] == 1 and row['has_correction'] == 1:
                nodes_set.add(('Correction', 'Correction'))
                edges.append((err, 'Correction'))
    
    G = nx.Graph()
    for node_id, node_label in nodes_set:
        G.add_node(node_id, label=node_label)
    
    edge_weights = {}
    for edge in edges:
        edge_weights[edge] = edge_weights.get(edge, 0) + 1
    
    for (src, tgt), weight in edge_weights.items():
        G.add_edge(src, tgt, weight=weight)
    
    if len(G.nodes()) > 0:
        pos = nx.spring_layout(G, seed=42)
        
        node_colors = []
        for node in G.nodes():
            if node.startswith('E_'):
                node_colors.append('#ff6b6b')
            elif node.startswith('Low'):
                node_colors.append('#ffd93d')
            else:
                node_colors.append('#6bcf7f')
        
        nx.draw_networkx_nodes(G, pos, node_size=800, node_color=node_colors, 
                              alpha=0.9, ax=ax)
        
        edge_widths = [G[u][v]['weight'] * 0.8 for u, v in G.edges()]
        nx.draw_networkx_edges(G, pos, width=edge_widths, 
                              alpha=0.5, edge_color='gray', ax=ax)
        
        nx.draw_networkx_labels(G, pos, font_size=8, font_family='sans-serif', ax=ax)
        
        edge_labels = {(u, v): f"{d['weight']}" for u, v, d in G.edges(data=True)}
        nx.draw_networkx_edge_labels(G, pos, edge_labels=edge_labels, 
                                    font_size=7, ax=ax)
    
    ax.set_title('D: Error-Norm-Behavior Association', fontsize=10, pad=10)
    ax.axis('off')
    
    return ax

# ==================== Main Function: Generate Composite Figure ====================
def create_composite_figure():
    df = load_data()
    print(f"Data loaded: {len(df)} students")
    
    fig = plt.figure(figsize=(14, 10))
    
    gs = gridspec.GridSpec(2, 2, figure=fig, wspace=0.25, hspace=0.3)
    
    ax1 = fig.add_subplot(gs[0, 0])
    create_tsne_subplot(ax1, df)
    
    ax2 = fig.add_subplot(gs[0, 1], projection='polar')
    create_radar_subplot(ax2, df)
    
    ax3 = fig.add_subplot(gs[1, 0])
    create_heatmap_subplot(ax3, df)
    
    ax4 = fig.add_subplot(gs[1, 1])
    create_network_subplot(ax4, df)
    
    fig.suptitle('Comprehensive Analysis of Engineering Economics Student Performance', 
                 fontsize=14, fontweight='bold', y=0.98)
    
    fig.text(0.5, 0.94, 'Multi-dimensional visualization of cognitive attributes, error patterns, and behavioral features', 
             ha='center', fontsize=10, style='italic', alpha=0.7)
    
    fig.text(0.02, 0.02, f'Data: {len(df)} students | Note: A3/A4 missing for S09-S10', 
             fontsize=8, style='italic', alpha=0.7)
    
    plt.tight_layout(rect=[0, 0.02, 1, 0.93])
    plt.savefig('composite_analysis.png', dpi=300, bbox_inches='tight')
    plt.savefig('composite_analysis.pdf', dpi=300, bbox_inches='tight')
    
    plt.show()
    
    print("Composite figure saved as 'composite_analysis.png' and 'composite_analysis.pdf'")
    
    summary = {
        "total_students": len(df),
        "missing_values_analysis": {
            "A1": f"{df['A1'].ne(-1).sum()}/{len(df)} complete",
            "A2": f"{df['A2'].ne(-1).sum()}/{len(df)} complete",
            "A3": f"{df['A3'].ne(-1).sum()}/{len(df)} complete (missing in S09-S10)",
            "A4": f"{df['A4'].ne(-1).sum()}/{len(df)} complete (missing in S09-S10)",
            "A5": f"{df['A5'].ne(-1).sum()}/{len(df)} complete"
        },
        "error_distribution": {
            "E_DiscountPeriod": int(df['E_DiscountPeriod'].sum()),
            "E_IRR_Interpolation": int(df['E_IRR_Interpolation'].sum()),
            "E_TimePoint": int(df['E_TimePoint'].sum()),
            "NoError": int((df[['E_DiscountPeriod', 'E_IRR_Interpolation', 'E_TimePoint']].sum(axis=1) == 0).sum())
        },
        "norm_scores_summary": {
            "flowchart_mean": float(df['norm_flowchart'].mean()),
            "formula_mean": float(df['norm_formula'].mean()),
            "unit_mean": float(df['norm_unit'].mean())
        }
    }
    
    with open('composite_analysis_summary.json', 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2)
    
    print("Analysis summary saved as 'composite_analysis_summary.json'")
    
    return fig

# ==================== Program Entry ====================
if __name__ == '__main__':
    required_libraries = ['pandas', 'numpy', 'matplotlib', 'seaborn', 'sklearn', 'networkx', 'scipy']
    
    missing_libs = []
    for lib in required_libraries:
        try:
            __import__(lib)
        except ImportError:
            missing_libs.append(lib)
    
    if missing_libs:
        print(f"Missing required libraries: {', '.join(missing_libs)}")
        print("Please install them using: pip install " + " ".join(missing_libs))
    else:
        print("All required libraries are available.")
        print("Generating composite figure...")
        create_composite_figure()