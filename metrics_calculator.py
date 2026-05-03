import cv2
import numpy as np


class MetricsCalculator:
    """指标计算器 - 计算PSNR和SSIM"""

    def __init__(self):
        pass

    def calculate_psnr(self, img1, img2, mask=None):
        """
        计算PSNR (Peak Signal-to-Noise Ratio)
        参数:
            img1: 第一张图像 (BGR)
            img2: 第二张图像 (BGR)
            mask: 掩码，只计算掩码为0的区域（非水印区域）
        返回:
            psnr: PSNR值 (dB)
        """
        # 确保图像尺寸相同
        if img1.shape != img2.shape:
            raise ValueError("Images must have the same dimensions")

        # 转换为float64以避免精度损失
        img1_float = img1.astype(np.float64)
        img2_float = img2.astype(np.float64)

        # 计算均方误差
        mse = np.mean((img1_float - img2_float) ** 2)

        # 如果提供了掩码，只计算非掩码区域
        if mask is not None:
            # 确保掩码是单通道
            if len(mask.shape) == 3:
                mask_gray = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)
            else:
                mask_gray = mask

            # 创建非水印区域的掩码（mask值为0的区域）
            non_watermark_mask = (mask_gray == 0)

            # 如果没有非水印区域，返回None
            if np.sum(non_watermark_mask) == 0:
                return None

            # 扩展到3通道
            if len(img1.shape) == 3:
                non_watermark_mask_3d = np.stack([non_watermark_mask] * 3, axis=2)
            else:
                non_watermark_mask_3d = non_watermark_mask

            # 只计算非水印区域的MSE
            diff = (img1_float - img2_float) ** 2
            masked_diff = diff * non_watermark_mask_3d
            mse = np.sum(masked_diff) / np.sum(non_watermark_mask_3d)

        if mse == 0:
            return float('inf')

        # 计算PSNR
        max_pixel = 255.0
        psnr = 10 * np.log10((max_pixel ** 2) / mse)

        return psnr

    def calculate_ssim(self, img1, img2, mask=None):
        """
        计算SSIM (Structural Similarity Index)
        参数:
            img1: 第一张图像 (BGR)
            img2: 第二张图像 (BGR)
            mask: 掩码，只计算掩码为0的区域（非水印区域）
        返回:
            ssim: SSIM值 (0-1之间)
        """
        # 确保图像尺寸相同
        if img1.shape != img2.shape:
            raise ValueError("Images must have the same dimensions")

        # 转换为灰度图
        if len(img1.shape) == 3:
            img1_gray = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
            img2_gray = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)
        else:
            img1_gray = img1
            img2_gray = img2

        # 转换为float64
        img1_float = img1_gray.astype(np.float64)
        img2_float = img2_gray.astype(np.float64)

        # SSIM参数
        C1 = (0.01 * 255) ** 2
        C2 = (0.03 * 255) ** 2

        # 计算均值
        mu1 = cv2.GaussianBlur(img1_float, (11, 11), 1.5)
        mu2 = cv2.GaussianBlur(img2_float, (11, 11), 1.5)

        # 计算方差和协方差
        mu1_sq = mu1 * mu1
        mu2_sq = mu2 * mu2
        mu1_mu2 = mu1 * mu2

        sigma1_sq = cv2.GaussianBlur(img1_float * img1_float, (11, 11), 1.5) - mu1_sq
        sigma2_sq = cv2.GaussianBlur(img2_float * img2_float, (11, 11), 1.5) - mu2_sq
        sigma12 = cv2.GaussianBlur(img1_float * img2_float, (11, 11), 1.5) - mu1_mu2

        # 计算SSIM
        ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / \
                   ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))

        # 如果提供了掩码，只计算非水印区域
        if mask is not None:
            if len(mask.shape) == 3:
                mask_gray = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)
            else:
                mask_gray = mask

            non_watermark_mask = (mask_gray == 0)

            if np.sum(non_watermark_mask) == 0:
                return None

            # 应用掩码
            masked_ssim = ssim_map * non_watermark_mask
            ssim = np.sum(masked_ssim) / np.sum(non_watermark_mask)
        else:
            ssim = np.mean(ssim_map)

        return ssim

    def calculate_all(self, original_image, inpainted_image, mask=None):
        """
        计算所有指标
        参数:
            original_image: 原始图像
            inpainted_image: 修复后的图像
            mask: 水印掩码
        返回:
            字典包含PSNR和SSIM
        """
        psnr = self.calculate_psnr(original_image, inpainted_image, mask)
        ssim = self.calculate_ssim(original_image, inpainted_image, mask)

        return {
            'psnr': psnr,
            'ssim': ssim
        }

    def write_metrics_to_file(self, metrics, file_path):
        """
        将指标写入文件
        参数:
            metrics: 包含psnr和ssim的字典
            file_path: 输出文件路径
        """
        with open(file_path, 'w', encoding='utf-8') as f:
            f.write("图像修复质量评估指标\n")
            f.write("=" * 40 + "\n\n")
            f.write(f"PSNR (峰值信噪比): {metrics['psnr']:.4f} dB\n")
            f.write(f"SSIM (结构相似性): {metrics['ssim']:.6f}\n")
            f.write("\n")
            f.write("指标说明:\n")
            f.write("- PSNR: 值越大表示图像质量越好，通常 > 30dB 表示良好\n")
            f.write("- SSIM: 范围在0-1之间，越接近1表示图像越相似\n")
            f.write("- 注意：此处计算的是非水印区域的指标，用于验证修复算法是否在非水印区域引入了不必要的变化\n")
