import matplotlib.pyplot as plt

def plot_hits_curve(x_values, hits_single, hits_multi, x_label='X-axis', title='Random Dataset', save_path=None):
    
    plt.figure(figsize=(8,5))
    plt.plot(x_values, hits_single, '-o', color='red', label='Hits@5')
    plt.plot(x_values, hits_multi, '-s', color='blue', label='Recall@5')

    # Labels and title
    plt.xlabel(x_label, fontsize=12)
    plt.ylabel('Value (%)', fontsize=12)
    plt.title(title, fontsize=14)

    # Y-axis range tight around min/max
    y_min = min(min(hits_single), min(hits_multi)) - 0.05
    y_max = max(max(hits_single), max(hits_multi)) + 0.05
    plt.ylim(y_min, y_max)

    plt.xticks(x_values)
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.legend()
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300)
    
    plt.show()

beam_width = [1, 3, 5, 7, 9, 11, 13, 15, 17, 19]
hits_single = [0.4500, 0.4000, 0.4000, 0.4000, 0.5000, 0.5000, 0.5500, 0.5500, 0.5500, 0.5500]
hits_multi  = [0.4167, 0.4417, 0.4250, 0.4500, 0.5000, 0.5167, 0.5667, 0.5667, 0.5417, 0.5417]

plot_hits_curve(beam_width, hits_single, hits_multi, x_label='Beam Width', title='Random Dataset - Beam Width', save_path="./plot/random_beam_width.png")

gnn_alpha = [0, 0.1, 0.2, 0.3, 0.4, 0.5]
hits_single = [0.4500, 0.5500, 0.5500, 0.5500, 0.5500, 0.5500]
hits_multi  = [0.5167, 0.5417, 0.5417, 0.5667, 0.5667, 0.5667]

plot_hits_curve(gnn_alpha, hits_single, hits_multi, x_label='GNN Alpha', title='Random Dataset - GNN Affect', save_path="./plot/random_gnn_alpha.png")

penalty = [0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
hits_single = [0.5500, 0.5500, 0.5500, 0.5500, 0.5500, 0.5500, 0.5000]  # replace 0.0 with actual if missing
hits_multi  = [0.5250, 0.5417, 0.5417, 0.5667, 0.5667, 0.5250, 0.4750]

plot_hits_curve(penalty, hits_single, hits_multi, x_label='Penalty Rate', title='Random Dataset - Penalty Effect', save_path="./plot/random_penalty_effect.png")

# -----------------------------
# Beam Width - High Frequency
beam_width = [1, 3, 5, 7, 10, 13, 15, 17, 19]
hits_single = [0.4000, 0.5000, 0.5000, 0.5000, 0.5000, 0.5500, 0.5500, 0.5500, 0.5500]
hits_multi  = [0.5000, 0.5917, 0.5917, 0.5917, 0.5917, 0.5917, 0.6083, 0.6083, 0.6083]

plot_hits_curve(beam_width, hits_single, hits_multi, x_label='Beam Width', title='High Frequency Dataset - Beam Width', save_path="./plot/high_freq_beam_width.png")


# -----------------------------
# GNN Affect - High Frequency
gnn_alpha = [0, 0.1, 0.2, 0.3, 0.4, 0.5]
hits_single = [0.5000, 0.5200, 0.5200, 0.5200, 0.5500, 0.5500]
hits_multi  = [0.5917, 0.5917, 0.6083, 0.6083, 0.6083, 0.6083]

plot_hits_curve(gnn_alpha, hits_single, hits_multi, x_label='GNN Alpha', title='High Frequency Dataset - GNN Affect', save_path="./plot/high_freq_gnn_alpha.png")


# -----------------------------
# Penalty Effect - High Frequency
penalty = [0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
hits_single = [0.5500, 0.5500, 0.5500, 0.5000, 0.5000, 0.5000, 0.4500]
hits_multi  = [0.6083, 0.6083, 0.6083, 0.6083, 0.5917, 0.5917, 0.5667]

plot_hits_curve(penalty, hits_single, hits_multi, x_label='Penalty Rate', title='High Frequency Dataset - Penalty Effect', save_path="./plot/high_freq_penalty_effect.png")
