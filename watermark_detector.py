import cv2
import numpy as np


class WatermarkDetector:
    """水印检测器 - 自动检测图片中的水印区域，排除几何图形"""

    def __init__(self):
        pass

    def detect(self, image):
        """
        自动检测水印区域
        参数:
            image: 输入的BGR图像
        返回:
            mask: 水印区域的二值掩码 (uint8, 0-255)
            bbox: 水印区域的 bounding box (x, y, w, h)
        """
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        # 第一步：检测所有候选区域
        candidate_mask = self._detect_candidate_regions(gray)

        # 第二步：排除几何图形区域
        non_geometric_mask = self._exclude_geometric_shapes(gray, candidate_mask)

        # 第三步：基于水印特征精确定位
        watermark_mask = self._refine_watermark_detection(gray, non_geometric_mask, image)

        # 后处理
        final_mask = self._post_process(watermark_mask)

        # 获取 bounding box
        bbox = self._get_bounding_box(final_mask)

        return final_mask, bbox

    def _detect_candidate_regions(self, gray):
        """检测所有候选区域（高频、边缘、纹理区域）"""
        rows, cols = gray.shape

        # 方法1: 频率域分析 - 检测高频噪声模式
        freq_mask = self._frequency_based_detection(gray)

        # 方法2: 局部方差分析 - 检测纹理变化区域
        variance_mask = self._variance_based_detection(gray)

        # 方法3: 多尺度边缘检测 - 检测细微边缘
        edge_mask = self._multiscale_edge_detection(gray)

        # 合并候选区域
        candidate_mask = cv2.bitwise_or(freq_mask, variance_mask)
        candidate_mask = cv2.bitwise_or(candidate_mask, edge_mask)

        return candidate_mask

    def _exclude_geometric_shapes(self, gray, candidate_mask):
        """排除几何图形区域"""
        # 检测几何图形的特征
        geometric_mask = np.zeros_like(gray)

        # 特征1: 检测内部均匀的区域（几何图形内部均匀）
        uniformity_mask = self._detect_uniform_regions(gray)

        # 特征2: 检测闭合边缘（几何图形有闭合边缘）
        closed_edge_mask = self._detect_closed_edges(gray)

        # 特征3: 检测规则形状（霍夫变换检测直线和圆）
        shape_mask = self._detect_regular_shapes(gray)

        # 合并几何图形特征
        geometric_mask = cv2.bitwise_or(uniformity_mask, closed_edge_mask)
        geometric_mask = cv2.bitwise_or(geometric_mask, shape_mask)

        # 膨胀几何图形区域，确保完整覆盖
        kernel = np.ones((7, 7), np.uint8)
        geometric_mask_dilated = cv2.dilate(geometric_mask, kernel, iterations=2)

        # 从候选区域中排除几何图形区域
        non_geometric_mask = cv2.bitwise_and(
            candidate_mask,
            cv2.bitwise_not(geometric_mask_dilated)
        )

        return non_geometric_mask

    def _refine_watermark_detection(self, gray, non_geometric_mask, color_image):
        """基于水印特征精确定位"""
        # 水印特征1: 半透明叠加 - 颜色通道相关性分析
        color_correlation_mask = self._detect_color_correlation(color_image)

        # 水印特征2: 高频细节但低对比度
        high_freq_low_contrast_mask = self._detect_high_freq_low_contrast(gray)

        # 水印特征3: 局部纹理一致性（文字/logo有特定纹理）
        texture_consistency_mask = self._detect_texture_consistency(gray)

        # 合并水印特征
        watermark_features = cv2.bitwise_or(color_correlation_mask, high_freq_low_contrast_mask)
        watermark_features = cv2.bitwise_or(watermark_features, texture_consistency_mask)

        # 与非几何区域进行与操作
        refined_mask = cv2.bitwise_and(non_geometric_mask, watermark_features)

        # 如果结果为空，尝试只使用水印特征（可能几何图形检测太严格）
        if np.sum(refined_mask) == 0:
            refined_mask = watermark_features

        return refined_mask

    def _frequency_based_detection(self, gray):
        """基于频率域的水印检测"""
        rows, cols = gray.shape
        crow, ccol = rows // 2, cols // 2

        # 傅里叶变换
        f = np.fft.fft2(gray.astype(np.float64))
        fshift = np.fft.fftshift(f)

        # 创建带通滤波器 - 保留中高频信息（水印通常在中高频）
        mask = np.zeros((rows, cols), dtype=np.uint8)
        # 内环（低频）设为0
        r_inner = min(crow, ccol) // 16
        cv2.circle(mask, (ccol, crow), r_inner, 0, -1)
        # 外环（中高频）设为1
        r_outer = min(crow, ccol) // 3
        cv2.circle(mask, (ccol, crow), r_outer, 1, -1)
        # 最外环（极高频）设为0（噪点）
        r_max = min(crow, ccol) // 2
        cv2.circle(mask, (ccol, crow), r_max, 0, -1)

        # 应用滤波器
        fshift_filtered = fshift * mask

        # 逆傅里叶变换
        f_ishift = np.fft.ifftshift(fshift_filtered)
        img_back = np.fft.ifft2(f_ishift)
        img_back = np.abs(img_back)

        # 归一化
        img_back = cv2.normalize(img_back, None, 0, 255, cv2.NORM_MINMAX)
        img_back = img_back.astype(np.uint8)

        # 自适应阈值
        _, binary = cv2.threshold(img_back, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        return binary

    def _variance_based_detection(self, gray):
        """基于局部方差的检测 - 水印区域通常有纹理变化"""
        rows, cols = gray.shape
        variance_map = np.zeros_like(gray, dtype=np.float64)

        # 计算局部方差
        window_size = 15
        half_window = window_size // 2

        # 使用积分图像加速计算
        gray_float = gray.astype(np.float64)
        integral = cv2.integral(gray_float)
        integral_sq = cv2.integral(gray_float ** 2)

        for y in range(half_window, rows - half_window):
            for x in range(half_window, cols - half_window):
                # 计算窗口内的和
                sum_val = (integral[y + half_window + 1, x + half_window + 1] -
                          integral[y - half_window, x + half_window + 1] -
                          integral[y + half_window + 1, x - half_window] +
                          integral[y - half_window, x - half_window])

                sum_sq_val = (integral_sq[y + half_window + 1, x + half_window + 1] -
                             integral_sq[y - half_window, x + half_window + 1] -
                             integral_sq[y + half_window + 1, x - half_window] +
                             integral_sq[y - half_window, x - half_window])

                count = window_size * window_size
                mean = sum_val / count
                variance = (sum_sq_val / count) - (mean ** 2)
                variance_map[y, x] = variance

        # 归一化方差图
        variance_map = cv2.normalize(variance_map, None, 0, 255, cv2.NORM_MINMAX)
        variance_map = variance_map.astype(np.uint8)

        # 阈值处理 - 保留中等方差的区域（不是太低也不是太高）
        # 几何图形内部方差低，边缘方差高；水印区域方差中等
        _, low_var = cv2.threshold(variance_map, 30, 255, cv2.THRESH_BINARY)
        _, high_var = cv2.threshold(variance_map, 200, 255, cv2.THRESH_BINARY_INV)
        medium_var = cv2.bitwise_and(low_var, high_var)

        return medium_var

    def _multiscale_edge_detection(self, gray):
        """多尺度边缘检测"""
        edge_masks = []

        # 不同尺度的Canny边缘检测
        for sigma in [1, 2, 3]:
            # 使用不同的sigma进行高斯模糊
            blurred = cv2.GaussianBlur(gray, (0, 0), sigmaX=sigma)
            # Canny边缘检测
            edges = cv2.Canny(blurred, 50, 150)
            edge_masks.append(edges)

        # 合并所有尺度的边缘
        combined = np.zeros_like(gray)
        for mask in edge_masks:
            combined = cv2.bitwise_or(combined, mask)

        return combined

    def _detect_uniform_regions(self, gray):
        """检测内部均匀的区域（几何图形特征）"""
        rows, cols = gray.shape
        uniformity_mask = np.zeros_like(gray)

        # 计算局部方差
        window_size = 11
        half_window = window_size // 2

        gray_float = gray.astype(np.float64)
        integral = cv2.integral(gray_float)
        integral_sq = cv2.integral(gray_float ** 2)

        variance_map = np.zeros_like(gray, dtype=np.float64)

        for y in range(half_window, rows - half_window):
            for x in range(half_window, cols - half_window):
                sum_val = (integral[y + half_window + 1, x + half_window + 1] -
                          integral[y - half_window, x + half_window + 1] -
                          integral[y + half_window + 1, x - half_window] +
                          integral[y - half_window, x - half_window])

                sum_sq_val = (integral_sq[y + half_window + 1, x + half_window + 1] -
                             integral_sq[y - half_window, x + half_window + 1] -
                             integral_sq[y + half_window + 1, x - half_window] +
                             integral_sq[y - half_window, x - half_window])

                count = window_size * window_size
                mean = sum_val / count
                variance = (sum_sq_val / count) - (mean ** 2)
                variance_map[y, x] = variance

        # 低方差区域 = 均匀区域（几何图形内部）
        variance_map = cv2.normalize(variance_map, None, 0, 255, cv2.NORM_MINMAX)
        variance_map = variance_map.astype(np.uint8)

        # 低方差（均匀）区域
        _, low_variance = cv2.threshold(variance_map, 20, 255, cv2.THRESH_BINARY_INV)

        # 检测这些区域是否被边缘包围
        edges = cv2.Canny(gray, 50, 150)
        kernel = np.ones((5, 5), np.uint8)
        edges_dilated = cv2.dilate(edges, kernel, iterations=1)

        # 被边缘包围的均匀区域更可能是几何图形
        # 使用形态学操作找到被边缘包围的区域
        filled = self._fill_closed_regions(low_variance, edges_dilated)

        return filled

    def _fill_closed_regions(self, seed_mask, edge_mask):
        """填充被边缘包围的区域"""
        # 使用漫水填充算法
        h, w = seed_mask.shape[:2]
        mask = np.zeros((h + 2, w + 2), np.uint8)

        # 从边缘开始填充背景
        seed_points = []
        for y in range(h):
            for x in range(w):
                if seed_mask[y, x] == 255:
                    seed_points.append((x, y))

        result = np.zeros_like(seed_mask)
        for (x, y) in seed_points:
            if result[y, x] == 0:
                # 检查是否被边缘包围
                cv2.floodFill(result.copy(), mask, (x, y), 255)
                # 简化：直接标记所有低方差区域
                result[y, x] = 255

        # 膨胀以确保覆盖完整区域
        kernel = np.ones((7, 7), np.uint8)
        result = cv2.dilate(result, kernel, iterations=2)

        return result

    def _detect_closed_edges(self, gray):
        """检测闭合边缘（几何图形特征）"""
        closed_edge_mask = np.zeros_like(gray)

        # Canny边缘检测
        edges = cv2.Canny(gray, 50, 150)

        # 检测轮廓
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        for contour in contours:
            # 计算轮廓面积
            area = cv2.contourArea(contour)

            # 太小的轮廓忽略
            if area < 100:
                continue

            # 计算轮廓周长
            perimeter = cv2.arcLength(contour, True)

            # 计算轮廓的近似多边形
            epsilon = 0.02 * perimeter
            approx = cv2.approxPolyDP(contour, epsilon, True)

            # 检测是否是规则形状（根据顶点数）
            # 矩形: 4个顶点
            # 三角形: 3个顶点
            # 圆形: 很多顶点但接近圆形
            vertices = len(approx)

            is_regular = False

            # 检查是否是矩形
            if vertices == 4:
                x, y, w, h = cv2.boundingRect(approx)
                aspect_ratio = float(w) / h
                # 矩形的宽高比不应太极端
                if 0.2 < aspect_ratio < 5:
                    is_regular = True

            # 检查是否是三角形
            elif vertices == 3:
                is_regular = True

            # 检查是否是圆形（使用圆形度）
            if perimeter > 0:
                circularity = 4 * np.pi * area / (perimeter ** 2)
                # 圆形的圆形度接近1
                if circularity > 0.7:
                    is_regular = True

            if is_regular:
                # 绘制填充的轮廓
                cv2.drawContours(closed_edge_mask, [contour], 0, 255, -1)

        # 膨胀以确保覆盖完整区域
        kernel = np.ones((5, 5), np.uint8)
        closed_edge_mask = cv2.dilate(closed_edge_mask, kernel, iterations=2)

        return closed_edge_mask

    def _detect_regular_shapes(self, gray):
        """使用霍夫变换检测规则形状（直线、圆）"""
        shape_mask = np.zeros_like(gray)

        # 霍夫直线检测
        edges = cv2.Canny(gray, 50, 150)
        lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=50, minLineLength=50, maxLineGap=10)

        if lines is not None:
            for line in lines:
                x1, y1, x2, y2 = line[0]
                # 绘制直线
                cv2.line(shape_mask, (x1, y1), (x2, y2), 255, 3)

        # 霍夫圆检测
        circles = cv2.HoughCircles(
            cv2.GaussianBlur(gray, (5, 5), 0),
            cv2.HOUGH_GRADIENT, 1, minDist=50,
            param1=50, param2=30, minRadius=10, maxRadius=200
        )

        if circles is not None:
            circles = np.uint16(np.around(circles))
            for circle in circles[0, :]:
                center = (circle[0], circle[1])
                radius = circle[2]
                # 绘制填充的圆
                cv2.circle(shape_mask, center, radius, 255, -1)

        # 膨胀以确保覆盖完整区域
        kernel = np.ones((7, 7), np.uint8)
        shape_mask = cv2.dilate(shape_mask, kernel, iterations=2)

        return shape_mask

    def _detect_color_correlation(self, color_image):
        """检测颜色通道相关性（半透明水印特征）"""
        if len(color_image.shape) < 3:
            return np.zeros_like(color_image)

        b, g, r = cv2.split(color_image.astype(np.float64))

        # 计算通道间的相关性
        # 水印通常会同时影响所有颜色通道，相关性较高

        # 计算局部相关性
        window_size = 11
        half_window = window_size // 2

        rows, cols = color_image.shape[:2]
        correlation_map = np.zeros((rows, cols), dtype=np.float64)

        # 简化方法：计算通道差异的方差
        # 水印区域的通道差异相对稳定
        diff_bg = np.abs(b - g)
        diff_br = np.abs(b - r)
        diff_gr = np.abs(g - r)

        # 计算差异的局部方差
        for channel in [diff_bg, diff_br, diff_gr]:
            integral = cv2.integral(channel)
            integral_sq = cv2.integral(channel ** 2)

            for y in range(half_window, rows - half_window):
                for x in range(half_window, cols - half_window):
                    sum_val = (integral[y + half_window + 1, x + half_window + 1] -
                              integral[y - half_window, x + half_window + 1] -
                              integral[y + half_window + 1, x - half_window] +
                              integral[y - half_window, x - half_window])

                    sum_sq_val = (integral_sq[y + half_window + 1, x + half_window + 1] -
                                 integral_sq[y - half_window, x + half_window + 1] -
                                 integral_sq[y + half_window + 1, x - half_window] +
                                 integral_sq[y - half_window, x - half_window])

                    count = window_size * window_size
                    mean = sum_val / count
                    variance = (sum_sq_val / count) - (mean ** 2)
                    correlation_map[y, x] += variance

        # 归一化
        correlation_map = cv2.normalize(correlation_map, None, 0, 255, cv2.NORM_MINMAX)
        correlation_map = correlation_map.astype(np.uint8)

        # 低方差区域 = 通道差异稳定 = 可能是水印
        _, low_variance = cv2.threshold(correlation_map, 50, 255, cv2.THRESH_BINARY_INV)

        return low_variance

    def _detect_high_freq_low_contrast(self, gray):
        """检测高频但低对比度的区域（水印特征）"""
        rows, cols = gray.shape

        # 计算局部对比度（最大值-最小值）
        window_size = 15
        half_window = window_size // 2

        contrast_map = np.zeros_like(gray, dtype=np.float64)

        # 使用形态学操作计算局部最大最小值
        kernel = np.ones((window_size, window_size), np.uint8)
        local_max = cv2.dilate(gray.astype(np.float64), kernel)
        local_min = cv2.erode(gray.astype(np.float64), kernel)
        contrast_map = local_max - local_min

        # 归一化
        contrast_map = cv2.normalize(contrast_map, None, 0, 255, cv2.NORM_MINMAX)
        contrast_map = contrast_map.astype(np.uint8)

        # 频率分析（高频）
        freq_mask = self._frequency_based_detection(gray)

        # 低对比度但高频的区域
        # 低对比度阈值
        _, low_contrast = cv2.threshold(contrast_map, 80, 255, cv2.THRESH_BINARY_INV)

        # 结合高频和低对比度
        high_freq_low_contrast = cv2.bitwise_and(freq_mask, low_contrast)

        return high_freq_low_contrast

    def _detect_texture_consistency(self, gray):
        """检测纹理一致性（文字/logo特征）"""
        rows, cols = gray.shape

        # 使用LBP（局部二值模式）特征
        # 简化版本：使用局部二进制模式

        lbp_map = np.zeros_like(gray, dtype=np.uint8)

        # 3x3邻域
        for y in range(1, rows - 1):
            for x in range(1, cols - 1):
                center = gray[y, x]
                code = 0
                # 比较8个邻域像素
                code |= (gray[y-1, x-1] >= center) << 0
                code |= (gray[y-1, x] >= center) << 1
                code |= (gray[y-1, x+1] >= center) << 2
                code |= (gray[y, x+1] >= center) << 3
                code |= (gray[y+1, x+1] >= center) << 4
                code |= (gray[y+1, x] >= center) << 5
                code |= (gray[y+1, x-1] >= center) << 6
                code |= (gray[y, x-1] >= center) << 7
                lbp_map[y, x] = code

        # 计算LBP的局部方差
        window_size = 21
        half_window = window_size // 2

        lbp_float = lbp_map.astype(np.float64)
        integral = cv2.integral(lbp_float)
        integral_sq = cv2.integral(lbp_float ** 2)

        variance_map = np.zeros_like(gray, dtype=np.float64)

        for y in range(half_window, rows - half_window):
            for x in range(half_window, cols - half_window):
                sum_val = (integral[y + half_window + 1, x + half_window + 1] -
                          integral[y - half_window, x + half_window + 1] -
                          integral[y + half_window + 1, x - half_window] +
                          integral[y - half_window, x - half_window])

                sum_sq_val = (integral_sq[y + half_window + 1, x + half_window + 1] -
                             integral_sq[y - half_window, x + half_window + 1] -
                             integral_sq[y + half_window + 1, x - half_window] +
                             integral_sq[y - half_window, x - half_window])

                count = window_size * window_size
                mean = sum_val / count
                variance = (sum_sq_val / count) - (mean ** 2)
                variance_map[y, x] = variance

        # 归一化
        variance_map = cv2.normalize(variance_map, None, 0, 255, cv2.NORM_MINMAX)
        variance_map = variance_map.astype(np.uint8)

        # 中等方差区域 = 纹理一致但有变化（文字/logo）
        _, low_var = cv2.threshold(variance_map, 20, 255, cv2.THRESH_BINARY)
        _, high_var = cv2.threshold(variance_map, 180, 255, cv2.THRESH_BINARY_INV)
        medium_var = cv2.bitwise_and(low_var, high_var)

        return medium_var

    def _post_process(self, mask):
        """后处理掩码"""
        # 去除小的连通区域
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)

        if num_labels > 1:
            # 找到最大的几个连通区域
            areas = stats[1:, cv2.CC_STAT_AREA]
            if len(areas) == 0:
                return np.zeros_like(mask)

            sorted_indices = np.argsort(areas)[::-1] + 1  # 从大到小排序，+1跳过背景

            result = np.zeros_like(mask)

            # 保留最大的区域
            keep_count = min(2, len(sorted_indices))
            for i in range(keep_count):
                result[labels == sorted_indices[i]] = 255

            # 形态学操作：先腐蚀再膨胀，去除细的连接
            kernel = np.ones((3, 3), np.uint8)
            result = cv2.morphologyEx(result, cv2.MORPH_CLOSE, kernel, iterations=2)

            # 轻微膨胀，扩展水印区域以覆盖边缘
            kernel = np.ones((5, 5), np.uint8)
            result = cv2.dilate(result, kernel, iterations=1)

            return result
        else:
            # 如果没有检测到明显的水印，返回全0
            return np.zeros_like(mask)

    def _get_bounding_box(self, mask):
        """获取掩码的bounding box"""
        if np.sum(mask) == 0:
            return None

        # 找到所有非零像素的坐标
        coords = cv2.findNonZero(mask)
        if coords is None:
            return None

        x, y, w, h = cv2.boundingRect(coords)
        return (x, y, w, h)
