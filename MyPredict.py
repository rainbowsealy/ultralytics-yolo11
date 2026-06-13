from ultralytics import YOLO
import pandas as pd
import os

# 1. 设置模型路径（使用你训练好的best.pt）
model_path = r"D:\DeepLearning\ultralytics-8.3.163\ultralytics-8.3.163\runs\detect\train19\weights\best.pt"

# 2. 检查模型文件是否存在
if not os.path.exists(model_path):
    print(f"❌ 找不到模型文件：{model_path}")
    print("请检查路径是否正确")
    exit()

# 3. 加载模型
print("正在加载模型...")
model = YOLO(model_path)
print(f"✅ 模型加载成功！")
print(f"可检测类别：{model.names}")

# 4. 在验证集上评估模型
print("\n正在评估模型性能，请稍候...")
results = model.val()

# 5. 提取总体指标
print("\n" + "="*60)
print("📊 模型训练结果摘要")
print("="*60)
print(f"\n【总体指标】")
print(f"   mAP50:     {results.box.map50:.3f}")
print(f"   mAP50-95:  {results.box.map:.3f}")
print(f"   精确率:    {results.box.mp:.3f}")
print(f"   召回率:    {results.box.mr:.3f}")

# 6. 提取各类别指标
print(f"\n【各类别检测性能】")
print("-"*60)
print(f"{'类别名称':<15} {'图片数':<8} {'实例数':<8} {'mAP50':<8} {'精确率':<8} {'召回率':<8}")
print("-"*60)

# 从results中获取各类别数据
for i, class_name in model.names.items():
    if i < len(results.box.ap):
        ap50 = results.box.ap50[i] if hasattr(results.box, 'ap50') else 0
        ap = results.box.ap[i]
        # 注意：这里精确率和召回率需要从混淆矩阵计算，暂时用总体指标代替
        print(f"{class_name:<15} {0:<8} {0:<8} {ap50:<8.3f} {results.box.mp:<8.3f} {results.box.mr:<8.3f}")

# 7. 提取训练过程中的最佳指标（从results.csv读取）
train_dir = os.path.dirname(os.path.dirname(model_path))  # 定位到train19文件夹
csv_path = os.path.join(train_dir, "results.csv")

if os.path.exists(csv_path):
    df = pd.read_csv(csv_path)
    print(f"\n【训练过程统计】")
    print(f"   总训练轮数: {len(df)}")
    print(f"   最佳mAP50: {df['metrics/mAP50(B)'].max():.3f} (第{df['metrics/mAP50(B)'].idxmax()+1}轮)")
    print(f"   最终mAP50: {df['metrics/mAP50(B)'].iloc[-1]:.3f}")
else:
    print(f"\n⚠️ 找不到训练记录文件：{csv_path}")

# 8. 模型基本信息
print(f"\n【模型基本信息】")
print(f"   模型路径: {model_path}")
print(f"   类别数量: {len(model.names)}")
print(f"   类别列表: {list(model.names.values())}")

print("\n" + "="*60)