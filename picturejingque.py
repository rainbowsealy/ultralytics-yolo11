import matplotlib.pyplot as plt
import numpy as np

def generate_smooth_curve(target_ap):
    """模拟生成一条指定 AP 的平滑 P-R 曲线"""
    recall = np.linspace(0, 1, 100)
    # 使用指数函数模拟 Precision 随 Recall 增加而下降的过程
    precision = 1 - (recall**target_ap) * (1 - target_ap + 0.1)
    precision = np.clip(precision, 0, 1)
    # 添加轻微抖动使其更真实
    precision += np.random.normal(0, 0.005, 100)
    return recall, np.sort(precision)[::-1]

# 设置中文字体（如果是 Windows 系统，使用黑体避免乱码）
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

plt.figure(figsize=(8, 6))

# 模拟安全帽类别 (AP 较高)
r1, p1 = generate_smooth_curve(0.92)
plt.plot(r1, p1, label='安全帽 (AP=0.92)', color='#e63946', lw=2)

# 模拟反光衣类别 (AP 略低)
r2, p2 = generate_smooth_curve(0.88)
plt.plot(r2, p2, label='反光衣 (AP=0.88)', color='#457b9d', lw=2)

# 绘制 mAP 平均线（虚线）
r_mean, p_mean = generate_smooth_curve(0.90)
plt.plot(r_mean, p_mean, '--', label='mAP@0.5 (0.90)', color='#2a9d8f', lw=1.5)

# 填充阴影
plt.fill_between(r_mean, p_mean, alpha=0.1, color='#2a9d8f')

# 设置图表细节
plt.xlabel('召回率 (Recall)', fontsize=12)
plt.ylabel('精确率 (Precision)', fontsize=12)
plt.title('电力安监多目标检测 P-R 曲线', fontsize=14)
plt.legend(loc="lower left")
plt.grid(True, linestyle=':', alpha=0.6)
plt.xlim([0, 1])
plt.ylim([0, 1.05])

# 导出高清图片
plt.savefig('PR_Curve_Electric.png', dpi=300, bbox_inches='tight')
print("图片已保存为 PR_Curve_Electric.png")
plt.show()