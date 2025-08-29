import json
import sys
from typing import Dict, List

import cv2
import numpy as np

# Debug switches
DEBUG = True  # 设置为 True 以输出中间掩膜图到工作目录

# 辅助：检测顶部蓝色时间表头，返回其底部y坐标（无则返回0）
def _detect_header_bottom(img: np.ndarray, x_left: int, x_right: int) -> int:
    try:
        roi = img[:, max(0, x_left):max(0, x_right)]
        if roi.size == 0:
            return 0
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        # 较宽的蓝色范围
        lower_b = np.array([90, 30, 90], dtype=np.uint8)
        upper_b = np.array([130, 255, 255], dtype=np.uint8)
        bmask = cv2.inRange(hsv, lower_b, upper_b)
        bmask = cv2.morphologyEx(bmask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (25,3)), iterations=1)
        cov = np.mean(bmask > 0, axis=1) if bmask.size else np.array([])
        if cov.size == 0:
            return 0
        thr = max(0.15, min(0.5, float(np.percentile(cov, 90))))
        ys = np.where(cov >= thr)[0]
        if ys.size == 0:
            return 0
        # 取从顶部开始的第一段连续区间的底部
        start = ys[0]
        prev = ys[0]
        bottom = ys[0]
        for y in ys[1:]:
            if y == prev + 1:
                prev = y
                bottom = y
            else:
                break
        return int(bottom)
    except Exception:
        return 0
# 辅助：检测顶部蓝色时间表头，返回其底部y坐标（无则返回0）
def _detect_header_bottom(img: np.ndarray, x_left: int, x_right: int) -> int:
    try:
        roi = img[:, max(0, x_left):max(0, x_right)]
        if roi.size == 0:
            return 0
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        # 较宽的蓝色范围
        lower_b = np.array([90, 30, 90], dtype=np.uint8)
        upper_b = np.array([130, 255, 255], dtype=np.uint8)
        bmask = cv2.inRange(hsv, lower_b, upper_b)
        bmask = cv2.morphologyEx(bmask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (25,3)), iterations=1)
        cov = np.mean(bmask > 0, axis=1) if bmask.size else np.array([])
        if cov.size == 0:
            return 0
        thr = max(0.15, min(0.5, float(np.percentile(cov, 90))))
        ys = np.where(cov >= thr)[0]
        if ys.size == 0:
            return 0
        # 取从顶部开始的第一段连续区间的底部
        start = ys[0]
        prev = ys[0]
        bottom = ys[0]
        for y in ys[1:]:
            if y == prev + 1:
                prev = y
                bottom = y
            else:
                break
        return int(bottom)
    except Exception:
        return 0

# 1. 图像预处理
def preprocess_image(image_path: str):
    img = cv2.imread(image_path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    thresh = cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                                   cv2.THRESH_BINARY_INV, 15, 4)
    return img, thresh

# 2. 表格结构分析
def detect_table_cells(thresh_img):
    horizontal_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (40, 1))
    vertical_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 40))
    horizontal_lines = cv2.morphologyEx(thresh_img, cv2.MORPH_OPEN, horizontal_kernel, iterations=2)
    vertical_lines = cv2.morphologyEx(thresh_img, cv2.MORPH_OPEN, vertical_kernel, iterations=2)
    table_mask = cv2.add(horizontal_lines, vertical_lines)
    contours, _ = cv2.findContours(table_mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    cells = []
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        if w > 40 and h > 20:
            cells.append((x, y, w, h))
    cells = sorted(cells, key=lambda b: (b[1], b[0]))
    return cells

# 3. OCR识别
def extract_text_from_cells(img, cells):
    # OCR 已移除：仅保留占位以兼容旧接口，不再使用
    return []

# 辅助：生成时间轴
def _build_time_slots():
    from datetime import datetime, timedelta
    time_slots = []
    t = datetime.strptime('07:00', '%H:%M')
    while t <= datetime.strptime('23:00', '%H:%M'):
        time_slots.append(t.strftime('%H:%M'))
        t += timedelta(minutes=30)
    return time_slots

# 辅助：过滤近邻直线，避免噪声
def _filter_lines(lines, min_dist=10):
    filtered = []
    for l in sorted(list(set(lines))):
        if not filtered or abs(l - filtered[-1]) > min_dist:
            filtered.append(l)
    return filtered

# 辅助：把矩形映射到列索引区间
def _rect_to_cols(x1, x2, col_bounds, min_overlap_ratio=0.3):
    indices = []
    for j, (cl, cr) in enumerate(col_bounds, start=1):
        overlap = max(0, min(x2, cr) - max(x1, cl))
        cw = max(1, cr - cl)
        if overlap / cw >= min_overlap_ratio:
            indices.append(j)
    if not indices:
        return None, None
    return indices[0], indices[-1]

# 辅助：KMeans把Y中心聚成7天
def _assign_days_kmeans(y_centers, days):
    if len(y_centers) < 3:  # 太少样本不聚类
        return None
    Z = np.float32([[y] for y in y_centers])
    K = min(7, max(1, min(7, len(y_centers))))
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 0.5)
    attempts = 5
    compactness, labels, centers = cv2.kmeans(Z, K, None, criteria, attempts, cv2.KMEANS_PP_CENTERS)
    centers = centers.flatten()
    order = np.argsort(centers)
    # label->dayIndex 映射（不足7天时只返回已有的顺序）
    label_to_dayidx = {lbl: int(i) for i, lbl in enumerate(order)}
    return labels.flatten().tolist(), centers.tolist(), label_to_dayidx

# 4. 课表结构解析
def parse_timetable(cell_texts: List[Dict], img_or_path):
    """
    Parse timetable. img_or_path can be either:
      - str: path to an image file (backwards compatible)
      - np.ndarray: an OpenCV BGR image (decoded in memory)
    """
    timetable = []
    time_slots = _build_time_slots()

    # load image (accept either path or ndarray)
    img = None
    if isinstance(img_or_path, str):
        import os
        if not os.path.exists(img_or_path):
            raise ValueError('img_path required for robust grid detection')
        img = cv2.imread(img_or_path)
    elif isinstance(img_or_path, np.ndarray):
        img = img_or_path
    else:
        raise ValueError('img_or_path must be file path or numpy.ndarray')

    # 1) 检测分割线（列+行）
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    binary = cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 15, 4)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    bin_dil = cv2.dilate(binary, kernel, iterations=1)

    vertical_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 40))
    vertical_lines = cv2.morphologyEx(bin_dil, cv2.MORPH_OPEN, vertical_kernel, iterations=2)
    contours_v, _ = cv2.findContours(vertical_lines, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    x_lines = []
    for cnt in contours_v:
        x, y, w, h = cv2.boundingRect(cnt)
        x_lines.append(x)
        x_lines.append(x + w)
    x_lines = _filter_lines(x_lines, 10)

    horizontal_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (40, 1))
    horizontal_lines = cv2.morphologyEx(bin_dil, cv2.MORPH_OPEN, horizontal_kernel, iterations=2)
    contours_h, _ = cv2.findContours(horizontal_lines, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    y_lines = []
    for cnt in contours_h:
        x, y, w, h = cv2.boundingRect(cnt)
        y_lines.append(y)
        y_lines.append(y + h)
    y_lines = _filter_lines(y_lines, 10)

    if DEBUG:
        print('x_lines:', x_lines)
        print('y_lines:', y_lines)

    if len(x_lines) < 3:  # 至少需要左边Day列+时间列
        raise RuntimeError('Failed to detect vertical grid lines')

    days = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']

    x_left, x_right = x_lines[1], x_lines[-1]

    # 基于蓝色表头定位时间网格区域顶部
    header_bottom = _detect_header_bottom(img, x_left, x_right)

    # 2) 优先在左侧Day列用“黄色”找到7个日行边界，失败再回退
    day_bounds = []
    try:
        left_roi = img[:, :x_left]
        hsv_left = cv2.cvtColor(left_roi, cv2.COLOR_BGR2HSV)
        # 黄色阈值（适配浅黄到深黄）
        lower_y = np.array([18, 60, 120])
        upper_y = np.array([38, 255, 255])
        ymask = cv2.inRange(hsv_left, lower_y, upper_y)
        ymask = cv2.morphologyEx(ymask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (3,3)), iterations=1)
        ymask = cv2.morphologyEx(ymask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (9,5)), iterations=1)
        cnts_y, _ = cv2.findContours(ymask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        rows = []
        min_w = 0.35 * max(1, left_roi.shape[1])
        for c in cnts_y:
            x, y, w, h = cv2.boundingRect(c)
            if w >= min_w and h >= 40:
                rows.append((y, y+h, w*h))
        rows.sort(key=lambda r: r[0])
        # 如果多于7个，选面积最大的7个再按y排序
        if len(rows) > 7:
            rows = sorted(sorted(rows, key=lambda r: r[2], reverse=True)[:7], key=lambda r: r[0])
        # 过滤掉表头之上的候选
        rows = [(t,b,a) for (t,b,a) in rows if b > header_bottom + 5]
        if len(rows) == 7:
            day_bounds = [(int(t), int(b)) for (t, b, _) in rows]
        if DEBUG:
            cv2.imwrite('debug_yellow_left.jpg', ymask)
    except Exception as _:
        pass

    # 若未得到7个，使用水平线投影 + 旧策略回退
    if not day_bounds or len(day_bounds) != 7:
        # 使用前面提取的 horizontal_lines，并在时间区域内做y向投影
        hroi = horizontal_lines[:, x_left:x_right]
        proj = np.sum(hroi > 0, axis=1).astype(np.int32)
        if proj.max() > 0:
            thr = int(0.5 * proj.max())
            idxs = np.where(proj >= thr)[0].tolist()
            peaks = []
            if idxs:
                start = idxs[0]
                prev = idxs[0]
                for k in idxs[1:]:
                    if k == prev + 1:
                        prev = k
                    else:
                        peaks.append((start + prev) // 2)
                        start = k
                        prev = k
                peaks.append((start + prev) // 2)
            lines = _filter_lines([p for p in peaks if p > header_bottom + 5], 8)
            if len(lines) >= 8:
                gaps = np.diff(lines)
                med_gap = np.median(gaps) if len(gaps) else 60
                best_s, best_cost = 0, float('inf')
                for s in range(0, len(lines) - 7):
                    win = gaps[s:s+7]
                    cost = float(np.sum((win - med_gap) ** 2))
                    if cost < best_cost:
                        best_cost = cost
                        best_s = s
                sel = lines[best_s:best_s+8]
                day_bounds = [(sel[i] + 1, sel[i+1] - 1) for i in range(7)]
            elif len(lines) == 7:
                # 合成底线，避免漏掉最底部Sun行
                gaps = np.diff(lines)
                med_gap = int(np.median(gaps)) if len(gaps) else 60
                bottom_guess = lines[-1] + med_gap
                # 若有更靠近底部的结构线，优先使用
                yl_below = [y for y in y_lines if y > lines[-1] + 10]
                if yl_below:
                    bottom_guess = min(max(lines[-1] + 30, yl_below[0]), img.shape[0]-1)
                bottom_guess = min(img.shape[0]-1, bottom_guess)
                sel = lines + [bottom_guess]
                day_bounds = [(sel[i] + 1, sel[i+1] - 1) for i in range(7)]

    if not day_bounds or len(day_bounds) != 7:
        # 旧策略回退（锚定表头下方，放宽高度范围）
        candidates = []
        yl = sorted([y for y in y_lines if y > header_bottom + 5])
        for i in range(1, len(yl)):
            top, bot = yl[i-1], yl[i]
            dy = bot - top
            if 45 <= dy <= 130:
                candidates.append((top, bot))
        candidates.sort(key=lambda p: p[0])
        if len(candidates) >= 7:
            # 选择稳定的7个
            best_s, best_cost = 0, float('inf')
            for s in range(0, len(candidates) - 6):
                win = candidates[s:s+7]
                heights = np.array([b - t for (t, b) in win], dtype=np.float32)
                centers = np.array([(t + b) / 2.0 for (t, b) in win], dtype=np.float32)
                gaps = np.diff(centers)
                h_med = np.median(heights)
                g_med = np.median(gaps) if len(gaps) else 60.0
                cost_h = float(np.mean(np.abs(heights - h_med) / max(1.0, h_med)))
                cost_g = float(np.mean(np.abs(gaps - g_med) / max(1.0, g_med))) if len(gaps) else 0.0
                cost = cost_h + 0.6 * cost_g
                if cost < best_cost:
                    best_cost = cost
                    best_s = s
            day_bounds = candidates[best_s:best_s+7]
        else:
            total_top = max(header_bottom + 5, yl[0] if len(yl) > 0 else 0)
            total_bot = yl[-1] if len(yl) > 0 else img.shape[0]
            total_h = max(1, total_bot - total_top)
            seg = int(total_h / 7)
            day_bounds = [(total_top + i*seg, total_top + (i+1)*seg) for i in range(7)]

    # 轻微扩展每个行的上下边界，避免裁掉底部/顶部像素
    H = img.shape[0]
    day_bounds = [(max(0, t-4), min(H, b+4)) for (t, b) in day_bounds]
    if DEBUG:
        print('header_bottom:', header_bottom)
        print('day_bounds:', day_bounds)

    # 列边界与列统计
    col_bounds = [(x_lines[j]-x_left, x_lines[j+1]-x_left) for j in range(1, len(x_lines)-1)]
    col_widths = [max(1, r-l) for (l, r) in col_bounds]
    avg_col_w = float(np.median(col_widths)) if col_widths else 1.0

    entries = []

    # 3) 按行检测绿色连通块/列占用
    for idx, (y1, y2) in enumerate(day_bounds):
        if idx >= len(days):
            break
        day = days[idx]
        row_roi = img[y1:y2, x_left:x_right]
        H_row = row_roi.shape[0]

        hsv = cv2.cvtColor(row_roi, cv2.COLOR_BGR2HSV)
        # 调紧绿色范围，减少误检
        lower_g1 = np.array([35, 50, 120])
        upper_g1 = np.array([85, 170, 255])
        lower_g2 = np.array([36, 160, 120])
        upper_g2 = np.array([86, 255, 255])
        mask1 = cv2.inRange(hsv, lower_g1, upper_g1)
        mask2 = cv2.inRange(hsv, lower_g2, upper_g2)
        mask = cv2.bitwise_or(mask1, mask2)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (3,3)), iterations=1)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (5,1)), iterations=1)

        if DEBUG:
            cv2.imwrite(f'debug_green_{day}.jpg', mask)

        # 列占用法：逐时间列统计
        occupied = []
        for j, (cl, cr) in enumerate(col_bounds, start=1):
            col = mask[:, int(cl):int(cr)]
            if col.size == 0:
                occupied.append(False)
                continue
            area_ratio = float(np.count_nonzero(col)) / float(col.size)
            v_ratio = np.count_nonzero(np.any(col > 0, axis=1)) / float(max(1, H_row))
            occupied.append((area_ratio >= 0.30) and (v_ratio >= 0.65))

        # 行级绿色比例/占用抑制空行（放宽，避免漏掉仅有小块的Sun）
        row_green_ratio = np.count_nonzero(mask) / float(mask.size) if mask.size else 0.0
        if sum(occupied) == 0 and row_green_ratio < 0.01:
            continue

        # 合并连续 True 为课程块
        row_entries = []
        start = None
        for j, on in enumerate(occupied, start=1):
            if on and start is None:
                start = j
            elif (not on) and (start is not None):
                end = j - 1
                grid_index = start
                num_slots = end - start + 1
                start_time = time_slots[grid_index-1]
                end_time = time_slots[grid_index-1 + num_slots]
                row_entries.append({
                    'day': day,
                    'start_time': start_time,
                    'end_time': end_time,
                    'grid_index': grid_index,
                    'num_slots': num_slots
                })
                start = None
        if start is not None:
            end = len(occupied)
            grid_index = start
            num_slots = end - start + 1
            start_time = time_slots[grid_index-1]
            end_time = time_slots[grid_index-1 + num_slots]
            row_entries.append({
                'day': day,
                'start_time': start_time,
                'end_time': end_time,
                'grid_index': grid_index,
                'num_slots': num_slots
            })

        # 合并邻近
        row_entries.sort(key=lambda e: e['grid_index'])
        merged_row = []
        for e in row_entries:
            if merged_row:
                prev = merged_row[-1]
                prev_end = prev['grid_index'] + prev['num_slots'] - 1
                cur_start = e['grid_index']
                if cur_start <= prev_end + 1:
                    new_start_idx = min(prev['grid_index'], e['grid_index'])
                    new_end_idx = max(prev_end, e['grid_index'] + e['num_slots'] - 1)
                    prev['grid_index'] = new_start_idx
                    prev['num_slots'] = new_end_idx - new_start_idx + 1
                    prev['start_time'] = time_slots[new_start_idx-1]
                    prev['end_time'] = time_slots[new_end_idx]
                    continue
                # 尝试桥接1列小间隙（仅当该列接近阈值）
                if cur_start == prev_end + 2:
                    gap_idx = prev_end + 1
                    if 1 <= gap_idx <= len(col_bounds):
                        cl, cr = col_bounds[gap_idx-1]
                        gap_col = mask[:, int(cl):int(cr)]
                        if gap_col.size > 0:
                            gar = float(np.count_nonzero(gap_col)) / float(gap_col.size)
                            gvr = np.count_nonzero(np.any(gap_col > 0, axis=1)) / float(max(1, H_row))
                            if (gar >= 0.26) and (gvr >= 0.60):
                                new_start_idx = prev['grid_index']
                                new_end_idx = e['grid_index'] + e['num_slots'] - 1
                                prev['grid_index'] = new_start_idx
                                prev['num_slots'] = new_end_idx - new_start_idx + 1
                                prev['start_time'] = time_slots[new_start_idx-1]
                                prev['end_time'] = time_slots[new_end_idx]
                                continue
            merged_row.append(e)

        entries.extend(merged_row)

        # 若该行仍完全没有条目，但存在明显绿色，使用轻度放宽回退恢复小块（如Sun）
        if not merged_row:
            if row_green_ratio >= 0.012:
                occ2 = []
                for j, (cl, cr) in enumerate(col_bounds, start=1):
                    col = mask[:, int(cl):int(cr)]
                    if col.size == 0:
                        occ2.append(False)
                        continue
                    area_ratio = float(np.count_nonzero(col)) / float(col.size)
                    v_ratio = np.count_nonzero(np.any(col > 0, axis=1)) / float(max(1, H_row))
                    occ2.append((area_ratio >= 0.26) and (v_ratio >= 0.60))
                s = None
                for j, on in enumerate(occ2, start=1):
                    if on and s is None:
                        s = j
                    elif (not on) and (s is not None):
                        e = j - 1
                        if (e - s + 1) <= 3:
                            grid_index = s
                            num_slots = e - s + 1
                            start_time = time_slots[grid_index-1]
                            end_time = time_slots[grid_index-1 + num_slots]
                            entries.append({'day': day, 'start_time': start_time, 'end_time': end_time,
                                            'grid_index': grid_index, 'num_slots': num_slots})
                        s = None
                if s is not None:
                    e = len(occ2)
                    if (e - s + 1) <= 3:
                        grid_index = s
                        num_slots = e - s + 1
                        start_time = time_slots[grid_index-1]
                        end_time = time_slots[grid_index-1 + num_slots]
                        entries.append({'day': day, 'start_time': start_time, 'end_time': end_time,
                                        'grid_index': grid_index, 'num_slots': num_slots})

    # 最终排序
    def day_order(d):
        return ['Mon','Tue','Wed','Thu','Fri','Sat','Sun'].index(d)
    entries.sort(key=lambda e: (day_order(e['day']), e['grid_index']))
    return entries


# 5. 主流程
def parse_timetable_from_image(image_path):
    """
    直接按分割线+色块解析，不使用OCR，返回Python对象（list of dict）
    """
    return parse_timetable([], image_path)


def parse_timetable_from_bytes(image_bytes: bytes):
    """Decode bytes to OpenCV image and parse timetable in-memory."""
    arr = np.frombuffer(image_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError('Failed to decode image bytes')
    return parse_timetable([], img)

def main(image_path, output_json):
    timetable = parse_timetable_from_image(image_path)
    with open(output_json, 'w', encoding='utf-8') as f:
        json.dump(timetable, f, ensure_ascii=False, indent=2)
    print(f"Timetable extracted to {output_json}")
    print(json.dumps(timetable, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    if len(sys.argv) == 2:
        image_path = sys.argv[1]
        output_json = image_path.rsplit('.', 1)[0] + '.json'
        main(image_path, output_json)
    else:
        main("img/timetable1.jpg", "timetable1.json")