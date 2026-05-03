import cv2
import numpy as np


class WatermarkRemover:
    """水印去除器 - 使用OpenCV的inpaint方法"""

    def __init__(self, method='telea'):
        """
        初始化水印去除器
        参数:
            method: inpaint方法，可选 'telea' 或 'ns'
                - 'telea': 基于快速行进法 (Fast Marching Method)
                - 'ns': 基于Navier-Stokes方程
        """
        self.method = method
        if method == 'telea':
            self.inpaint_method = cv2.INPAINT_TELEA
        elif method == 'ns':
            self.inpaint_method = cv2.INPAINT_NS
        else:
            raise ValueError("method must be 'telea' or 'ns'")

    def remove(self, image, mask, inpaint_radius=3):
        """
        去除水印
        参数:
            image: 输入的BGR图像
            mask: 水印区域的二值掩码 (uint8, 0-255)
            inpaint_radius: inpaint的半径，默认为3
        返回:
            inpainted_image: 修复后的图像
        """
        # 确保掩码是单通道uint8类型
        if len(mask.shape) == 3:
            mask = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)

        # 确保掩码值为0或255
        _, mask_binary = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)

        # 预处理掩码 - 稍微膨胀以覆盖水印边界
        kernel = np.ones((3, 3), np.uint8)
        mask_dilated = cv2.dilate(mask_binary, kernel, iterations=1)

        # 执行inpaint
        inpainted = cv2.inpaint(
            image,
            mask_dilated,
            inpaintRadius=inpaint_radius,
            flags=self.inpaint_method
        )

        return inpainted

    def remove_with_multiple_radii(self, image, mask, radii=[3, 5, 7]):
        """
        使用不同半径进行多次inpaint，返回最佳结果
        参数:
            image: 输入的BGR图像
            mask: 水印区域的二值掩码
            radii: 半径列表
        返回:
            best_result: 最佳修复结果
            results: 所有半径的修复结果字典
        """
        results = {}
        for radius in radii:
            results[radius] = self.remove(image, mask, radius)

        # 简单策略：返回半径为5的结果作为默认最佳
        # 实际应用中可以根据图像质量评估选择最佳
        best_radius = 5 if 5 in radii else radii[0]
        return results[best_radius], results
