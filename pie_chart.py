import matplotlib.pyplot as plt
import numpy as np

# 数据
labels = ['Concert Event', 'Drama Show', 'Entertainment Act']
durations = [3221, 1566, 1684]
colors = ['#1a86a3', '#46acca', '#9bcfe8']
total = sum(durations)

# 图形
fig, ax = plt.subplots(figsize=(8, 8))
wedges, _ = ax.pie(durations, colors=colors, startangle=100)

for i, wedge in enumerate(wedges):
    angle = (wedge.theta2 + wedge.theta1) / 2
    x = np.cos(np.deg2rad(angle))
    y = np.sin(np.deg2rad(angle))

    # 针对每一类单独设置位置
    label_radii = [0.55, 0.55, 0.6]
    percent_radii = [0.5, 0.55, 0.55]

    ax.text(x * label_radii[i], y * label_radii[i] + 0.02, labels[i],
            ha='center', va='bottom', fontsize=20, weight='bold', color='black')

    percent = f"{durations[i]/total*100:.1f}%"
    ax.text(x * percent_radii[i], y * percent_radii[i] - 0.02, percent,
            ha='center', va='top', fontsize=14, color='black')

ax.axis('equal')
plt.tight_layout()
plt.savefig('pie_chart_labels_with_percentage.png', dpi=300, bbox_inches='tight')
plt.close()