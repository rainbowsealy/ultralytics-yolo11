from ultralytics import YOLO

# 1. 加载你练好的模型
model = YOLO(r"runs\detect\train22\weights\best.pt")

# 2. 导出 ONNX (确保开启 simplify)
# 这一步会生成 best.onnx
model.export(format="onnx", imgsz=640, opset=13, simplify=True)