import cv2
import numpy as np


class WatermarkDetector:
    """水印检测器 - 简单高效的水印检测，排除几何图形"""

    def __init__(self, debug=False):
        self.debug = debug
        self.debug_images = {}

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
        h, w = gray.shape[:2]

        if self.debug:
            print(f"图像尺寸: {w}x{h}")
            self.debug_images['gray'] = gray.copy()

        # 第一步：检测所有高频/边缘区域（候选区域）
        candidate_mask = self._detect_candidates(gray)
        if self.debug:
            self.debug_images['candidates'] = candidate_mask.copy()
            print(f"候选区域像素数: {np.sum(candidate_mask > 0)}")

        # 第二步：排除几何图形区域
        non_geometric_mask = self._exclude_geometric(gray, candidate_mask, image)
        if self.debug:
            self.debug_images['non_geometric'] = non_geometric_mask.copy()
            print(f"排除几何图形后像素数: {np.sum(non_geometric_mask > 0)}")

        # 第三步：精确定位水印区域
        watermark_mask = self._refine_watermark(gray, non_geometric_mask, image)
        if self.debug:
            self.debug_images['watermark'] = watermark_mask.copy()
            print(f"最终水印区域像素数: {np.sum(watermark_mask > 0)}")

        # 后处理
        final_mask = self._post_process(watermark_mask, h, w)
        if self.debug:
            self.debug_images['final'] = final_mask.copy()
            print(f"后处理后像素数: {np.sum(final_mask > 0)}")

        # 获取 bounding box
        bbox = self._get_bounding_box(final_mask)

        return final_mask, bbox

    def _detect_candidates(self, gray):
        """检测候选区域：高频、边缘、纹理区域"""
        h, w = gray.shape[:2]
        candidate_mask = np.zeros((h, w), dtype=np.uint8)

        # 方法1: 多尺度边缘检测
        for sigma in [1, 2]:
            blurred = cv2.GaussianBlur(gray, (0, 0), sigmaX=sigma)
            edges = cv2.Canny(blurred, 30, 100)
            candidate_mask = cv2.bitwise_or(candidate_mask, edges)

        # 方法2: 频率域检测（中高频）
        freq_mask = self._frequency_detection(gray)
        candidate_mask = cv2.bitwise_or(candidate_mask, freq_mask)

        # 方法3: 局部方差检测（纹理区域）
        variance_mask = self._variance_detection(gray)
        candidate_mask = cv2.bitwise_or(candidate_mask, variance_mask)

        return candidate_mask

    def _frequency_detection(self, gray):
        """频率域检测 - 检测中高频区域"""
        h, w = gray.shape[:2]

        # 确保尺寸是偶数
        h_even = h if h % 2 == 0 else h - 1
        w_even = w if w % 2 == 0 else w - 1
        gray_cropped = gray[:h_even, :w_even]

        # 傅里叶变换
        f = np.fft.fft2(gray_cropped.astype(np.float64))
        fshift = np.fft.fftshift(f)

        # 创建带通滤波器
        crow, ccol = h_even // 2, w_even // 2
        mask = np.zeros((h_even, w_even), dtype=np.uint8)

        # 保留中高频
        r_inner = min(crow, ccol) // 20  # 更小的内圆
        r_outer = min(crow, ccol) // 3   # 中高频范围

        cv2.circle(mask, (ccol, crow), r_outer, 1, -1)
        cv2.circle(mask, (ccol, crow), r_inner, 0, -1)

        # 应用滤波器
        fshift_filtered = fshift * mask

        # 逆变换
        f_ishift = np.fft.ifftshift(fshift_filtered)
        img_back = np.fft.ifft2(f_ishift)
        img_back = np.abs(img_back)

        # 归一化
        img_back = cv2.normalize(img_back, None, 0, 255, cv2.NORM_MINMAX)
        img_back = img_back.astype(np.uint8)

        # 填充回原始尺寸
        result = np.zeros((h, w), dtype=np.uint8)
        result[:h_even, :w_even] = img_back

        # 阈值
        _, binary = cv2.threshold(result, 30, 255, cv2.THRESH_BINARY)

        return binary

    def _variance_detection(self, gray):
        """局部方差检测 - 使用快速方法"""
        h, w = gray.shape[:2]

        # 使用不同大小的窗口计算方差
        variance_map = np.zeros((h, w), dtype=np.float64)

        # 方法：使用形态学操作近似方差
        # 局部最大值 - 局部最小值 作为对比度的近似
        for kernel_size in [7, 15]:
            kernel = np.ones((kernel_size, kernel_size), np.uint8)
            local_max = cv2.dilate(gray.astype(np.float64), kernel)
            local_min = cv2.erode(gray.astype(np.float64), kernel)
            contrast = local_max - local_min
            variance_map = np.maximum(variance_map, contrast)

        # 归一化
        variance_map = cv2.normalize(variance_map, None, 0, 255, cv2.NORM_MINMAX)
        variance_map = variance_map.astype(np.uint8)

        # 中等方差区域（不是太低也不是太高）
        # 低方差：均匀区域（几何图形内部）
        # 高方差：强边缘（几何图形边缘）
        # 中等方差：纹理区域（可能是水印）
        _, low_var = cv2.threshold(variance_map, 15, 255, cv2.THRESH_BINARY)
        _, high_var = cv2.threshold(variance_map, 150, 255, cv2.THRESH_BINARY_INV)
        medium_var = cv2.bitwise_and(low_var, high_var)

        return medium_var

    def _exclude_geometric(self, gray, candidate_mask, color_image):
        """排除几何图形区域"""
        h, w = gray.shape[:2]
        geometric_mask = np.zeros((h, w), dtype=np.uint8)

        # 特征1: 内部均匀区域（几何图形内部）
        uniform_mask = self._detect_uniform_areas(gray)
        geometric_mask = cv2.bitwise_or(geometric_mask, uniform_mask)
        if self.debug:
            self.debug_images['uniform'] = uniform_mask.copy()
            print(f"  均匀区域像素数: {np.sum(uniform_mask > 0)}")

        # 特征2: 高对比度边缘（几何图形边缘）
        high_contrast_mask = self._detect_high_contrast_edges(gray)
        geometric_mask = cv2.bitwise_or(geometric_mask, high_contrast_mask)
        if self.debug:
            self.debug_images['high_contrast'] = high_contrast_mask.copy()
            print(f"  高对比度边缘像素数: {np.sum(high_contrast_mask > 0)}")

        # 特征3: 规则形状（霍夫变换）
        regular_shape_mask = self._detect_regular_shapes(gray)
        geometric_mask = cv2.bitwise_or(geometric_mask, regular_shape_mask)
        if self.debug:
            self.debug_images['regular_shapes'] = regular_shape_mask.copy()
            print(f"  规则形状像素数: {np.sum(regular_shape_mask > 0)}")

        # 膨胀几何图形区域，确保完整覆盖
        kernel = np.ones((9, 9), np.uint8)
        geometric_mask_dilated = cv2.dilate(geometric_mask, kernel, iterations=2)

        # 从候选区域中排除几何图形
        non_geometric = cv2.bitwise_and(
            candidate_mask,
            cv2.bitwise_not(geometric_mask_dilated)
        )

        # 也可以选择：只排除"明显是几何图形"的区域
        # 如果排除后没有候选了，就使用原始候选（可能几何图形检测太严格）
        if np.sum(non_geometric) == 0:
            if self.debug:
                print("  警告：排除几何图形后没有候选区域，使用原始候选区域")
            return candidate_mask

        return non_geometric

    def _detect_uniform_areas(self, gray):
        """检测内部均匀区域"""
        h, w = gray.shape[:2]

        # 计算局部方差
        window_size = 11
        kernel = np.ones((window_size, window_size), np.uint8)

        # 使用形态学操作近似
        local_max = cv2.dilate(gray.astype(np.float64), kernel)
        local_min = cv2.erode(gray.astype(np.float64), kernel)
        contrast = local_max - local_min

        # 低对比度 = 均匀区域
        _, low_contrast = cv2.threshold(contrast.astype(np.uint8), 15, 255, cv2.THRESH_BINARY_INV)

        # 只保留"被边缘包围"的均匀区域
        # 检测边缘
        edges = cv2.Canny(gray, 50, 150)
        kernel_edge = np.ones((5, 5), np.uint8)
        edges_dilated = cv2.dilate(edges, kernel_edge, iterations=1)

        # 找到连通的均匀区域
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
            low_contrast, connectivity=8
        )

        uniform_mask = np.zeros((h, w), dtype=np.uint8)

        for i in range(1, num_labels):
            area = stats[i, cv2.CC_STAT_AREA]

            # 太小的区域忽略
            if area < 200:
                continue

            # 检查这个区域是否靠近边缘
            region_mask = (labels == i).astype(np.uint8) * 255
            edge_overlap = cv2.bitwise_and(region_mask, edges_dilated)

            # 如果区域有一定的大小，并且与边缘有重叠，可能是几何图形内部
            if area > 500 or np.sum(edge_overlap > 0) > 0:
                uniform_mask[labels == i] = 255

        return uniform_mask

    def _detect_high_contrast_edges(self, gray):
        """检测高对比度边缘（几何图形的边缘）"""
        h, w = gray.shape[:2]

        # 计算梯度幅值
        grad_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        grad_magnitude = np.sqrt(grad_x ** 2 + grad_y ** 2)

        # 归一化
        grad_magnitude = cv2.normalize(grad_magnitude, None, 0, 255, cv2.NORM_MINMAX)
        grad_magnitude = grad_magnitude.astype(np.uint8)

        # 高梯度 = 高对比度边缘
        _, high_grad = cv2.threshold(grad_magnitude, 100, 255, cv2.THRESH_BINARY)

        # 检查这些边缘是否形成闭合轮廓
        contours, _ = cv2.findContours(high_grad, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        high_contrast_mask = np.zeros((h, w), dtype=np.uint8)

        for contour in contours:
            area = cv2.contourArea(contour)
            if area < 100:
                continue

            perimeter = cv2.arcLength(contour, True)
            if perimeter == 0:
                continue

            # 计算圆形度
            circularity = 4 * np.pi * area / (perimeter ** 2)

            # 计算近似多边形
            epsilon = 0.02 * perimeter
            approx = cv2.approxPolyDP(contour, epsilon, True)
            vertices = len(approx)

            # 规则形状的特征：
            # 1. 圆形度高（圆形）
            # 2. 顶点数少（三角形3，矩形4）
            is_regular = False

            if circularity > 0.6:  # 接近圆形
                is_regular = True
            elif 3 <= vertices <= 6:  # 多边形
                # 检查宽高比是否合理
                x, y, bw, bh = cv2.boundingRect(approx)
                aspect_ratio = float(bw) / bh
                if 0.2 < aspect_ratio < 5:
                    is_regular = True

            if is_regular:
                # 绘制轮廓及其内部
                cv2.drawContours(high_contrast_mask, [contour], 0, 255, -1)
                cv2.drawContours(high_contrast_mask, [contour], 0, 255, 3)

        return high_contrast_mask

    def _detect_regular_shapes(self, gray):
        """使用霍夫变换检测规则形状"""
        h, w = gray.shape[:2]
        shape_mask = np.zeros((h, w), dtype=np.uint8)

        # 霍夫直线检测
        edges = cv2.Canny(gray, 50, 150)

        # 检测直线
        lines = cv2.HoughLinesP(
            edges, 1, np.pi / 180,
            threshold=50, minLineLength=40, maxLineGap=10
        )

        line_points = []
        if lines is not None:
            for line in lines:
                x1, y1, x2, y2 = line[0]
                line_points.append((x1, y1))
                line_points.append((x2, y2))
                # 绘制较粗的线
                cv2.line(shape_mask, (x1, y1), (x2, y2), 255, 5)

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
                cv2.circle(shape_mask, center, radius + 5, 255, 5)

        return shape_mask

    def _refine_watermark(self, gray, non_geometric_mask, color_image):
        """基于水印特征精确定位"""
        h, w = gray.shape[:2]
        watermark_features = np.zeros((h, w), dtype=np.uint8)

        # 特征1: 颜色通道相关性（半透明水印）
        color_correlation = self._detect_color_correlation(color_image)
        watermark_features = cv2.bitwise_or(watermark_features, color_correlation)
        if self.debug:
            self.debug_images['color_correlation'] = color_correlation.copy()
            print(f"  颜色相关区域像素数: {np.sum(color_correlation > 0)}")

        # 特征2: 高频但低对比度（水印特征）
        high_freq_low_contrast = self._detect_high_freq_low_contrast(gray)
        watermark_features = cv2.bitwise_or(watermark_features, high_freq_low_contrast)
        if self.debug:
            self.debug_images['high_freq_low_contrast'] = high_freq_low_contrast.copy()
            print(f"  高频低对比度区域像素数: {np.sum(high_freq_low_contrast > 0)}")

        # 特征3: 边缘密度（文字/logo有密集边缘）
        edge_density = self._detect_edge_density(gray)
        watermark_features = cv2.bitwise_or(watermark_features, edge_density)
        if self.debug:
            self.debug_images['edge_density'] = edge_density.copy()
            print(f"  边缘密度区域像素数: {np.sum(edge_density > 0)}")

        # 与非几何区域结合
        refined = cv2.bitwise_and(non_geometric_mask, watermark_features)

        # 如果结果为空，尝试只用水印特征
        if np.sum(refined) == 0:
            if self.debug:
                print("  警告：结合后为空，使用水印特征")
            return watermark_features

        return refined

    def _detect_color_correlation(self, color_image):
        """检测颜色通道相关性（半透明水印）"""
        if len(color_image.shape) < 3:
            return np.zeros_like(color_image)

        h, w = color_image.shape[:2]

        b, g, r = cv2.split(color_image.astype(np.float64))

        # 计算通道差异
        diff_bg = np.abs(b - g)
        diff_br = np.abs(b - r)
        diff_gr = np.abs(g - r)

        # 平均差异
        avg_diff = (diff_bg + diff_br + diff_gr) / 3

        # 归一化
        avg_diff = cv2.normalize(avg_diff, None, 0, 255, cv2.NORM_MINMAX)
        avg_diff = avg_diff.astype(np.uint8)

        # 低差异 = 通道相关性高 = 可能是半透明水印
        _, low_diff = cv2.threshold(avg_diff, 50, 255, cv2.THRESH_BINARY_INV)

        return low_diff

    def _detect_high_freq_low_contrast(self, gray):
        """检测高频但低对比度的区域"""
        h, w = gray.shape[:2]

        # 频率域检测（高频）
        freq_mask = self._frequency_detection(gray)

        # 局部对比度
        window_size = 15
        kernel = np.ones((window_size, window_size), np.uint8)
        local_max = cv2.dilate(gray.astype(np.float64), kernel)
        local_min = cv2.erode(gray.astype(np.float64), kernel)
        contrast = local_max - local_min

        contrast = cv2.normalize(contrast, None, 0, 255, cv2.NORM_MINMAX)
        contrast = contrast.astype(np.uint8)

        # 低对比度
        _, low_contrast = cv2.threshold(contrast, 80, 255, cv2.THRESH_BINARY_INV)

        # 结合高频和低对比度
        result = cv2.bitwise_and(freq_mask, low_contrast)

        return result

    def _detect_edge_density(self, gray):
        """检测边缘密度（文字/logo有密集边缘）"""
        h, w = gray.shape[:2]

        # 多尺度边缘检测
        all_edges = np.zeros((h, w), dtype=np.uint8)
        for sigma in [0.5, 1, 1.5]:
            blurred = cv2.GaussianBlur(gray, (0, 0), sigmaX=sigma)
            edges = cv2.Canny(blurred, 20, 80)
            all_edges = cv2.bitwise_or(all_edges, edges)

        # 计算局部边缘密度
        window_size = 21
        half_window = window_size // 2

        # 使用积分图像快速计算
        integral = cv2.integral(all_edges.astype(np.float64))

        density_map = np.zeros((h, w), dtype=np.float64)

        for y in range(half_window, h - half_window):
            for x in range(half_window, w - half_window):
                count = (integral[y + half_window + 1, x + half_window + 1] -
                        integral[y - half_window, x + half_window + 1] -
                        integral[y + half_window + 1, x - half_window] +
                        integral[y - half_window, x - half_window])

                density = count / (window_size * window_size)
                density_map[y, x] = density

        # 归一化
        density_map = cv2.normalize(density_map, None, 0, 255, cv2.NORM_MINMAX)
        density_map = density_map.astype(np.uint8)

        # 中等密度区域（不是太稀疏也不是太密集）
        _, low_density = cv2.threshold(density_map, 20, 255, cv2.THRESH_BINARY)
        _, high_density = cv2.threshold(density_map, 200, 255, cv2.THRESH_BINARY_INV)
        medium_density = cv2.bitwise_and(low_density, high_density)

        return medium_density

    def _post_process(self, mask, h, w):
        """后处理掩码"""
        if np.sum(mask) == 0:
            return np.zeros((h, w), dtype=np.uint8)

        # 去除小的噪点
        kernel = np.ones((3, 3), np.uint8)
        cleaned = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)

        # 检测连通区域
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
            cleaned, connectivity=8
        )

        if num_labels <= 1:
            return np.zeros((h, w), dtype=np.uint8)

        # 计算图像总面积
        total_area = h * w

        # 过滤掉太大或太小的区域
        result = np.zeros((h, w), dtype=np.uint8)

        # 收集所有有效区域
        valid_regions = []
        for i in range(1, num_labels):
            area = stats[i, cv2.CC_STAT_AREA]

            # 区域大小限制：
            # - 不能太小（小于100像素，可能是噪点）
            # - 不能太大（超过图像的1/3，可能是背景或几何图形）
            if 100 < area < total_area / 3:
                valid_regions.append((i, area))

        if not valid_regions:
            # 如果没有符合条件的区域，尝试放宽条件
            for i in range(1, num_labels):
                area = stats[i, cv2.CC_STAT_AREA]
                if 50 < area < total_area / 2:
                    valid_regions.append((i, area))

        # 按面积排序
        valid_regions.sort(key=lambda x: x[1], reverse=True)

        # 保留最大的几个区域（最多2个）
        keep_count = min(2, len(valid_regions))
        for i in range(keep_count):
            label_idx, _ = valid_regions[i]
            result[labels == label_idx] = 255

        # 轻微膨胀，连接相邻区域
        kernel = np.ones((5, 5), np.uint8)
        result = cv2.dilate(result, kernel, iterations=1)

        # 闭运算，填充小孔洞
        result = cv2.morphologyEx(result, cv2.MORPH_CLOSE, kernel, iterations=1)

        return result

    def _get_bounding_box(self, mask):
        """获取掩码的bounding box"""
        if np.sum(mask) == 0:
            return None

        coords = cv2.findNonZero(mask)
        if coords is None:
            return None

        x, y, w, h = cv2.boundingRect(coords)
        return (x, y, w, h)

    def get_debug_images(self):
        """获取调试图像"""
        return self.debug_images
