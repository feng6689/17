import cv2
import numpy as np


class Visualizer:
    """可视化器 - 保存中间步骤的可视化结果"""

    def __init__(self):
        pass

    def save_mask(self, mask, output_path):
        """
        保存水印mask图像
        参数:
            mask: 水印区域的二值掩码
            output_path: 输出文件路径
        """
        # 确保掩码是单通道
        if len(mask.shape) == 3:
            mask_gray = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)
        else:
            mask_gray = mask

        # 确保掩码值为0或255
        _, mask_binary = cv2.threshold(mask_gray, 127, 255, cv2.THRESH_BINARY)

        # 保存为PNG
        cv2.imwrite(output_path, mask_binary)

    def save_bbox_image(self, image, bbox, output_path, color=(0, 0, 255), thickness=2):
        """
        在原图上用红色框框出水印区域并保存
        参数:
            image: 原始BGR图像
            bbox: bounding box (x, y, w, h)
            output_path: 输出文件路径
            color: 框的颜色，默认红色 (0, 0, 255)
            thickness: 框的线宽
        """
        # 创建图像副本
        image_with_bbox = image.copy()

        if bbox is not None:
            x, y, w, h = bbox
            # 绘制矩形框
            cv2.rectangle(
                image_with_bbox,
                (x, y),
                (x + w, y + h),
                color,
                thickness
            )

            # 添加标签
            label = "Watermark"
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 0.7
            font_thickness = 2

            # 计算文本大小
            (text_width, text_height), _ = cv2.getTextSize(
                label, font, font_scale, font_thickness
            )

            # 绘制标签背景
            cv2.rectangle(
                image_with_bbox,
                (x, y - text_height - 10),
                (x + text_width + 10, y - 5),
                color,
                -1
            )

            # 绘制标签文本
            cv2.putText(
                image_with_bbox,
                label,
                (x + 5, y - 10),
                font,
                font_scale,
                (255, 255, 255),  # 白色文本
                font_thickness
            )

        # 保存图像
        cv2.imwrite(output_path, image_with_bbox)

    def overlay_mask_on_image(self, image, mask, output_path, alpha=0.5, color=(0, 0, 255)):
        """
        将mask叠加在原图上，用于可视化
        参数:
            image: 原始BGR图像
            mask: 水印区域的二值掩码
            output_path: 输出文件路径
            alpha: 透明度
            color: 叠加颜色
        """
        # 确保掩码是单通道
        if len(mask.shape) == 3:
            mask_gray = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)
        else:
            mask_gray = mask

        # 创建彩色掩码
        mask_color = np.zeros_like(image)
        mask_color[mask_gray > 127] = color

        # 叠加图像
        overlay = cv2.addWeighted(mask_color, alpha, image, 1 - alpha, 0)

        # 保存
        cv2.imwrite(output_path, overlay)

    def create_comparison_image(self, original, inpainted, output_path, mask=None):
        """
        创建对比图像，左右分别显示原图和修复后的图像
        参数:
            original: 原始图像
            inpainted: 修复后的图像
            output_path: 输出文件路径
            mask: 水印掩码（可选，用于在原图上标记）
        """
        # 确保两张图像大小相同
        if original.shape != inpainted.shape:
            # 调整大小
            inpainted = cv2.resize(inpainted, (original.shape[1], original.shape[0]))

        # 如果有掩码，在原图上叠加
        if mask is not None:
            if len(mask.shape) == 3:
                mask_gray = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)
            else:
                mask_gray = mask

            # 创建红色叠加
            mask_color = np.zeros_like(original)
            mask_color[mask_gray > 127] = (0, 0, 255)
            original_with_overlay = cv2.addWeighted(mask_color, 0.3, original, 0.7, 0)
        else:
            original_with_overlay = original

        # 添加标签
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 1
        font_thickness = 2
        label_color = (255, 255, 255)
        bg_color = (0, 0, 0)

        # 在原图上添加标签
        original_label = "Original (with watermark)"
        (text_width, text_height), _ = cv2.getTextSize(
            original_label, font, font_scale, font_thickness
        )

        # 绘制标签背景
        cv2.rectangle(
            original_with_overlay,
            (10, 10),
            (10 + text_width + 20, 10 + text_height + 20),
            bg_color,
            -1
        )

        # 绘制标签文本
        cv2.putText(
            original_with_overlay,
            original_label,
            (20, 10 + text_height + 10),
            font,
            font_scale,
            label_color,
            font_thickness
        )

        # 在修复图上添加标签
        inpainted_label = "Inpainted (watermark removed)"
        (text_width, text_height), _ = cv2.getTextSize(
            inpainted_label, font, font_scale, font_thickness
        )

        # 绘制标签背景
        cv2.rectangle(
            inpainted,
            (10, 10),
            (10 + text_width + 20, 10 + text_height + 20),
            bg_color,
            -1
        )

        # 绘制标签文本
        cv2.putText(
            inpainted,
            inpainted_label,
            (20, 10 + text_height + 10),
            font,
            font_scale,
            label_color,
            font_thickness
        )

        # 水平拼接
        comparison = np.hstack([original_with_overlay, inpainted])

        # 保存
        cv2.imwrite(output_path, comparison)
