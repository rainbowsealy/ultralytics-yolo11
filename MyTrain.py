# 向量化过滤（核心创新点）
scores_matrix = preds[:, 4:]  # 提取类别分数
max_scores = np.max(scores_matrix, axis=1)  # 最高分
class_ids = np.argmax(scores_matrix, axis=1)  # 对应类别
mask = max_scores > CONF_THRES  # 布尔掩码过滤

# 坐标映射 + NMS去重
for i in range(len(v_preds)):
    cx, cy, w, h = v_preds[i, 0:4]
    x = int((cx - w / 2) * w_orig / 640)
    y = int((cy - h / 2) * h_orig / 640)

indices = cv2.dnn.NMSBoxes(final_boxes, final_scores, CONF_THRES, NMS_THRES)
