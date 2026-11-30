import matplotlib.pyplot as plt
import numpy as np

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

def generate_system_architecture():
    fig, ax = plt.subplots(figsize=(12, 8))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 8)
    ax.axis('off')
    
    modules = [
        ('原始图像', (5, 7)),
        ('数据预处理模块', (5, 6)),
        ('数据集划分', (5, 5)),
        ('模型训练模块', (2.5, 4)),
        ('模型评估模块', (7.5, 4)),
        ('Grad-CAM\n可视化模块', (5, 3)),
        ('Flask部署模块', (5, 2)),
        ('实时检测输出', (5, 1)),
    ]
    
    colors = ['#E8F4FD', '#D4E8FC', '#BFDDFA', '#A9D1F8', '#93C5F6', '#7DB9F4', '#67ADF2', '#51A1F0']
    
    for i, (text, (x, y)) in enumerate(modules):
        ax.add_patch(plt.Rectangle((x-1.5, y-0.35), 3, 0.7, 
                                   facecolor=colors[i], edgecolor='#2E86DE', linewidth=2))
        ax.text(x, y, text, ha='center', va='center', fontsize=11, fontweight='bold', color='#1E5F99')
    
    arrows = [
        ((5, 6.65), (5, 6.35)),
        ((5, 5.65), (5, 5.35)),
        ((5, 4.65), (2.5, 4.35)),
        ((5, 4.65), (7.5, 4.35)),
        ((2.5, 3.65), (5, 3.35)),
        ((7.5, 3.65), (5, 3.35)),
        ((5, 2.65), (5, 2.35)),
        ((5, 1.65), (5, 1.35)),
    ]
    
    for (x1, y1), (x2, y2) in arrows:
        ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle='->', color='#2E86DE', linewidth=2))
    
    ax.text(5, 7.8, '钢铁表面缺陷检测系统架构图', ha='center', fontsize=16, fontweight='bold', color='#1E5F99')
    
    plt.tight_layout()
    plt.savefig('results/system_architecture.png', dpi=150, bbox_inches='tight')
    plt.close()

def generate_data_processing_flow():
    fig, ax = plt.subplots(figsize=(14, 6))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 2)
    ax.axis('off')
    
    steps = [
        ('原始图像\n(1800张)', (1, 1)),
        ('数据清洗\n(格式过滤/去重)', (3, 1)),
        ('尺寸归一化\n(224×224)', (5, 1)),
        ('通道转换\n(灰度→RGB)', (7, 1)),
        ('数据增强\n(翻转/旋转/裁剪)', (9, 1)),
        ('像素归一化\n(ImageNet均值)', (11, 1)),
        ('数据集划分\n(8:1:1)', (13, 1)),
    ]
    
    colors = ['#E8F8E8', '#D4F0D4', '#BFE6BF', '#AAE2AA', '#95D895', '#80CE80', '#6BC46B']
    
    for i, (text, (x, y)) in enumerate(steps):
        ax.add_patch(plt.Rectangle((x-0.8, y-0.35), 1.6, 0.7, 
                                   facecolor=colors[i], edgecolor='#2ECC71', linewidth=2))
        ax.text(x, y, text, ha='center', va='center', fontsize=10, fontweight='bold', color='#1E7E34')
    
    for i in range(len(steps)-1):
        x1 = steps[i][1][0] + 0.8
        x2 = steps[i+1][1][0] - 0.8
        ax.annotate('', xy=(x2, 1), xytext=(x1, 1),
                    arrowprops=dict(arrowstyle='->', color='#2ECC71', linewidth=2))
    
    ax.text(7, 1.8, '数据处理完整流程图', ha='center', fontsize=16, fontweight='bold', color='#1E7E34')
    
    plt.tight_layout()
    plt.savefig('results/data_processing_flow.png', dpi=150, bbox_inches='tight')
    plt.close()

def generate_model_comparison():
    models = ['CustomCNN', 'CNNWith\nResidual', 'ResNet\nTransfer', 'Random\nForest', 'SVM']
    accuracy = [97, 97, 99, 67, 76]
    params = [2.3, 4.5, 25.6, 0.1, 0.01]
    speed = [12, 18, 25, 50, 80]
    
    x = np.arange(len(models))
    width = 0.25
    
    fig, ax1 = plt.subplots(figsize=(10, 6))
    
    ax1.set_xlabel('模型名称', fontsize=12, fontweight='bold')
    ax1.set_ylabel('准确率 (%)', fontsize=12, fontweight='bold', color='#3498DB')
    bars1 = ax1.bar(x - width, accuracy, width, label='准确率(%)', color='#3498DB', edgecolor='#2980B9', linewidth=1.5)
    ax1.tick_params(axis='y', labelcolor='#3498DB')
    ax1.set_ylim(0, 105)
    
    ax2 = ax1.twinx()
    ax2.set_ylabel('推理速度 (ms/张)', fontsize=12, fontweight='bold', color='#E74C3C')
    bars2 = ax2.bar(x, speed, width, label='推理速度(ms)', color='#E74C3C', edgecolor='#C0392B', linewidth=1.5)
    ax2.tick_params(axis='y', labelcolor='#E74C3C')
    ax2.set_ylim(0, 90)
    
    ax3 = ax1.twinx()
    ax3.spines['right'].set_position(('outward', 60))
    ax3.set_ylabel('参数量 (M)', fontsize=12, fontweight='bold', color='#2ECC71')
    bars3 = ax3.bar(x + width, params, width, label='参数量(M)', color='#2ECC71', edgecolor='#27AE60', linewidth=1.5)
    ax3.tick_params(axis='y', labelcolor='#2ECC71')
    ax3.set_ylim(0, 30)
    
    ax1.set_xticks(x)
    ax1.set_xticklabels(models, fontsize=11)
    
    bars = [bars1, bars2, bars3]
    for bar_group in bars:
        for bar in bar_group:
            height = bar.get_height()
            ax = bar.axes
            ax.text(bar.get_x() + bar.get_width()/2., height + 0.5,
                    f'{height}', ha='center', va='bottom', fontsize=9, fontweight='bold')
    
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    lines3, labels3 = ax3.get_legend_handles_labels()
    ax1.legend(lines1 + lines2 + lines3, labels1 + labels2 + labels3, loc='upper left', bbox_to_anchor=(1.3, 1))
    
    plt.title('多模型性能对比柱状图', fontsize=16, fontweight='bold', pad=20)
    
    plt.tight_layout()
    plt.savefig('results/model_comparison_bar.png', dpi=150, bbox_inches='tight')
    plt.close()

if __name__ == '__main__':
    generate_system_architecture()
    print('已生成: results/system_architecture.png')
    
    generate_data_processing_flow()
    print('已生成: results/data_processing_flow.png')
    
    generate_model_comparison()
    print('已生成: results/model_comparison_bar.png')
    
    print('所有图表生成完成!')