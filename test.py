from ultralytics import YOLO
import cv2
import time
import pandas as pd
from datetime import datetime
import os


class PerformanceDemo:
    def __init__(self, model_path):
        """初始化性能演示器"""
        self.model = YOLO(model_path)
        self.class_names = self.model.names

        # 性能数据记录
        self.performance_data = []
        self.frame_count = 0
        self.start_time = None

        # 创建保存目录
        self.save_dir = "performance_results"
        if not os.path.exists(self.save_dir):
            os.makedirs(self.save_dir)

    def run(self):
        """运行实时检测性能演示"""
        # 打开摄像头
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("❌ 无法打开摄像头")
            return

        # 设置摄像头参数
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

        print("=" * 60)
        print("实时检测性能演示")
        print("=" * 60)
        print("按 'q' 退出")
        print("按 's' 保存当前性能截图")
        print("按 'p' 打印性能统计")
        print("-" * 60)

        # 性能计算变量
        fps_counter = 0
        fps_start_time = time.time()
        fps = 0

        # 统计变量
        total_inference_time = 0
        total_preprocess_time = 0
        total_postprocess_time = 0

        while True:
            # 读取一帧
            ret, frame = cap.read()
            if not ret:
                break

            self.frame_count += 1
            fps_counter += 1

            # 计算FPS
            if time.time() - fps_start_time >= 1.0:
                fps = fps_counter
                fps_counter = 0
                fps_start_time = time.time()

            # 模型推理（记录各阶段时间）
            start_total = time.time()

            start_pre = time.time()
            # 推理时会自动包含预处理
            results = self.model(frame, imgsz=320, conf=0.5, verbose=False)
            pre_time = (time.time() - start_pre) * 1000

            # 提取推理时间和后处理时间
            if hasattr(results[0], 'speed'):
                inference_time = results[0].speed['inference']  # 毫秒
                postprocess_time = results[0].speed['postprocess']  # 毫秒
            else:
                # 如果没有speed属性，估算
                inference_time = (time.time() - start_pre) * 1000
                postprocess_time = 0

            total_time = (time.time() - start_total) * 1000

            # 累计时间（用于计算平均值）
            total_inference_time += inference_time
            total_preprocess_time += pre_time
            total_postprocess_time += postprocess_time

            # 记录性能数据
            self.performance_data.append({
                'frame': self.frame_count,
                'fps': fps,
                'preprocess_ms': round(pre_time, 2),
                'inference_ms': round(inference_time, 2),
                'postprocess_ms': round(postprocess_time, 2),
                'total_ms': round(total_time, 2),
                'detections': len(results[0].boxes)
            })

            # 绘制检测结果
            annotated_frame = results[0].plot()

            # 添加性能信息到画面（全部用英文）
            # 背景条（让文字更清晰）
            overlay = annotated_frame.copy()
            cv2.rectangle(overlay, (10, 10), (280, 160), (0, 0, 0), -1)
            cv2.addWeighted(overlay, 0.6, annotated_frame, 0.4, 0, annotated_frame)

            # 性能指标文字（全英文）
            cv2.putText(annotated_frame, f"FPS: {fps}", (20, 35),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            cv2.putText(annotated_frame, f"Pre: {pre_time:.1f}ms", (20, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            cv2.putText(annotated_frame, f"Inf: {inference_time:.1f}ms", (20, 85),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
            cv2.putText(annotated_frame, f"Post: {postprocess_time:.1f}ms", (20, 110),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            cv2.putText(annotated_frame, f"Total: {total_time:.1f}ms", (20, 135),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            cv2.putText(annotated_frame, f"Objects: {len(results[0].boxes)}", (20, 160),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

            # 显示画面
            cv2.imshow('Real-time Detection Performance', annotated_frame)

            # 按键处理
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('s'):
                # 保存截图
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                filename = f"{self.save_dir}/performance_{timestamp}.jpg"
                cv2.imwrite(filename, annotated_frame)
                print(f"✅ 截图已保存: {filename}")
            elif key == ord('p'):
                self.print_statistics()

        # 释放资源
        cap.release()
        cv2.destroyAllWindows()

        # 保存性能数据
        self.save_performance_data()
        self.print_statistics()

    def print_statistics(self):
        """打印性能统计"""
        if not self.performance_data:
            return

        df = pd.DataFrame(self.performance_data)

        print("\n" + "=" * 60)
        print("📊 实时检测性能统计")
        print("=" * 60)
        print(f"总检测帧数: {len(df)}")
        print(f"\n【各阶段耗时统计】(毫秒)")
        print(
            f"  预处理:  平均 {df['preprocess_ms'].mean():.2f}ms | 最快 {df['preprocess_ms'].min():.2f}ms | 最慢 {df['preprocess_ms'].max():.2f}ms")
        print(
            f"  推理:    平均 {df['inference_ms'].mean():.2f}ms | 最快 {df['inference_ms'].min():.2f}ms | 最慢 {df['inference_ms'].max():.2f}ms")
        print(
            f"  后处理:  平均 {df['postprocess_ms'].mean():.2f}ms | 最快 {df['postprocess_ms'].min():.2f}ms | 最慢 {df['postprocess_ms'].max():.2f}ms")
        print(
            f"  总耗时:  平均 {df['total_ms'].mean():.2f}ms | 最快 {df['total_ms'].min():.2f}ms | 最慢 {df['total_ms'].max():.2f}ms")
        print(f"\n【FPS统计】")
        print(f"  平均 FPS: {df['fps'].mean():.1f}")
        print(f"  最高 FPS: {df['fps'].max():.0f}")
        print(f"  最低 FPS: {df['fps'].min():.0f}")
        print(f"\n【检测能力】")
        print(f"  平均每帧目标数: {df['detections'].mean():.1f} 个")
        print(f"  最多目标数: {df['detections'].max()} 个")
        print("=" * 60)

    def save_performance_data(self):
        """保存性能数据到文件"""
        if not self.performance_data:
            return

        # 保存CSV
        df = pd.DataFrame(self.performance_data)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        csv_path = f"{self.save_dir}/performance_data_{timestamp}.csv"
        df.to_csv(csv_path, index=False)
        print(f"\n📁 性能数据已保存至: {csv_path}")

        # 保存统计摘要
        stats_path = f"{self.save_dir}/performance_summary_{timestamp}.txt"
        with open(stats_path, 'w', encoding='utf-8') as f:
            f.write("实时检测性能统计摘要\n")
            f.write("=" * 50 + "\n")
            f.write(f"总检测帧数: {len(df)}\n\n")
            f.write(f"预处理: 平均 {df['preprocess_ms'].mean():.2f}ms\n")
            f.write(f"推理:   平均 {df['inference_ms'].mean():.2f}ms\n")
            f.write(f"后处理: 平均 {df['postprocess_ms'].mean():.2f}ms\n")
            f.write(f"总耗时: 平均 {df['total_ms'].mean():.2f}ms\n")
            f.write(f"平均FPS: {df['fps'].mean():.1f}\n")
        print(f"📁 统计摘要已保存至: {stats_path}")


if __name__ == '__main__':
    # 设置模型路径
    model_path = r"D:\DeepLearning\ultralytics-8.3.163\ultralytics-8.3.163\runs\detect\train19\weights\best.pt"

    # 运行性能演示
    demo = PerformanceDemo(model_path)
    demo.run()