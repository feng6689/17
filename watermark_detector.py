import cv2
import numpy as np


class WatermarkDetector:
    """水印检测器 - 自动检测图片中的水印区域"""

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

        # 方法1: 频率域分析 - 检测高频噪声模式
        freq_mask = self._frequency_based_detection(gray)

        # 方法2: 梯度分析 - 检测边缘和纹理模式
        grad_mask = self._gradient_based_detection(gray)

        # 方法3: 形态学分析 - 检测规则模式
        morph_mask = self._morphology_based_detection(gray)

        # 合并所有检测结果
        combined_mask = cv2.bitwise_or(freq_mask, grad_mask)
        combined_mask = cv2.bitwise_or(combined_mask, morph_mask)

        # 后处理 - 去除小的噪点，填充孔洞
        combined_mask = self._post_process(combined_mask)

        # 获取 bounding box
        bbox = self._get_bounding_box(combined_mask)

        return combined_mask, bbox

    def _frequency_based_detection(self, gray):
        """基于频率域的水印检测"""
        rows, cols = gray.shape
        crow, ccol = rows // 2, cols // 2

        # 傅里叶变换
        f = np.fft.fft2(gray.astype(np.float64))
        fshift = np.fft.fftshift(f)

        # 创建带阻滤波器 - 去除直流分量，保留高频信息
        mask = np.ones((rows, cols), dtype=np.uint8)
        # 中心区域（低频）设为0
        r = min(crow, ccol) // 8
        cv2.circle(mask, (ccol, crow), r, 0, -1)

        # 应用滤波器
        fshift_filtered = fshift * mask

        # 逆傅里叶变换
        f_ishift = np.fft.ifftshift(fshift_filtered)
        img_back = np.fft.ifft2(f_ishift)
        img_back = np.abs(img_back)

        # 归一化
        img_back = cv2.normalize(img_back, None, 0, 255, cv2.NORM_MINMAX)
        img_back = img_back.astype(np.uint8)

        # 阈值处理
        _, binary = cv2.threshold(img_back, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        return binary

    def _gradient_based_detection(self, gray):
        """基于梯度的水印检测"""
        # 计算梯度
        grad_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)

        # 计算梯度幅值
        grad_magnitude = np.sqrt(grad_x ** 2 + grad_y ** 2)
        grad_magnitude = cv2.normalize(grad_magnitude, None, 0, 255, cv2.NORM_MINMAX)
        grad_magnitude = grad_magnitude.astype(np.uint8)

        # 计算梯度方向
        grad_angle = np.arctan2(grad_y, grad_x) * 180 / np.pi
        grad_angle = (grad_angle + 360) % 360

        # 分析梯度方向的一致性 - 水印可能有特定的方向模式
        # 创建方向一致性掩码
        angle_mask = np.zeros_like(gray)

        # 分块分析
        block_size = 16
        for y in range(0, gray.shape[0] - block_size, block_size // 2):
            for x in range(0, gray.shape[1] - block_size, block_size // 2):
                block_angle = grad_angle[y:y + block_size, x:x + block_size]
                block_grad = grad_magnitude[y:y + block_size, x:x + block_size]

                # 只考虑有显著梯度的区域
                strong_grad_mask = block_grad > 30
                if np.sum(strong_grad_mask) > 0:
                    strong_angles = block_angle[strong_grad_mask]

                    # 计算角度方差
                    angle_var = np.var(strong_angles)

                    # 如果角度方差较小（方向一致）或者较大（杂乱），可能是水印
                    if angle_var < 1000 or angle_var > 10000:
                        angle_mask[y:y + block_size, x:x + block_size] = 255

        # 组合梯度幅值和方向分析
        _, grad_binary = cv2.threshold(grad_magnitude, 30, 255, cv2.THRESH_BINARY)
        combined = cv2.bitwise_and(grad_binary, angle_mask)

        return combined

    def _morphology_based_detection(self, gray):
        """基于形态学的水印检测"""
        # 自适应阈值
        binary = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV, 11, 2
        )

        # 形态学操作 - 检测小的连通区域
        kernel = np.ones((3, 3), np.uint8)

        # 开运算去除小噪点
        opened = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=1)

        # 闭运算填充孔洞
        closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel, iterations=2)

        # 检测连通区域
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(closed, connectivity=8)

        morph_mask = np.zeros_like(gray)

        # 过滤掉太大或太小的区域
        for i in range(1, num_labels):
            area = stats[i, cv2.CC_STAT_AREA]
            # 水印区域通常是中等大小
            if 100 < area < 5000:
                morph_mask[labels == i] = 255

        return morph_mask

    def _post_process(self, mask):
        """后处理掩码"""
        # 去除小的连通区域
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)

        if num_labels > 1:
            # 找到最大的几个连通区域
            areas = stats[1:, cv2.CC_STAT_AREA]
            sorted_indices = np.argsort(areas)[::-1] + 1  # 从大到小排序，+1跳过背景

            result = np.zeros_like(mask)

            # 保留前几个最大的区域（最多3个）
            keep_count = min(3, len(sorted_indices))
            for i in range(keep_count):
                result[labels == sorted_indices[i]] = 255

            # 形态学膨胀，扩展水印区域
            kernel = np.ones((5, 5), np.uint8)
            result = cv2.dilate(result, kernel, iterations=2)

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
