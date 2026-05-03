import cv2
import numpy as np
import os
import sys

from watermark_detector import WatermarkDetector
from watermark_remover import WatermarkRemover
from metrics_calculator import MetricsCalculator
from visualizer import Visualizer


def main():
    """主函数 - 统一调用所有模块完成水印去除"""
    # 输入输出文件路径
    input_image_path = '1.jpg'
    output_inpainted_path = '2.jpg'
    output_mask_path = '3.png'
    output_bbox_path = '4.jpg'
    output_metrics_path = '1.txt'

    # 检查输入文件是否存在
    if not os.path.exists(input_image_path):
        print(f"错误: 输入文件 {input_image_path} 不存在!")
        sys.exit(1)

    print("=" * 50)
    print("自动水印去除程序")
    print("=" * 50)

    # 1. 读取输入图像
    print(f"\n[1/6] 读取输入图像: {input_image_path}")
    image = cv2.imread(input_image_path)
    if image is None:
        print(f"错误: 无法读取图像 {input_image_path}")
        sys.exit(1)
    print(f"    图像尺寸: {image.shape[1]} x {image.shape[0]}")

    # 2. 检测水印区域
    print("\n[2/6] 自动检测水印区域...")
    detector = WatermarkDetector()
    mask, bbox = detector.detect(image)

    # 检查是否检测到水印
    if np.sum(mask) == 0:
        print("警告: 未检测到明显的水印区域!")
        print("尝试使用自适应方法...")
        # 如果没有检测到水印，使用整幅图像的高频区域作为备选
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        mask = cv2.bitwise_not(mask)
        # 稍微膨胀
        kernel = np.ones((5, 5), np.uint8)
        mask = cv2.dilate(mask, kernel, iterations=1)
        # 重新计算bbox
        coords = cv2.findNonZero(mask)
        if coords is not None:
            bbox = cv2.boundingRect(coords)
        else:
            bbox = (0, 0, image.shape[1], image.shape[0])

    print(f"    水印区域掩码已生成")
    if bbox:
        print(f"    水印边界框: x={bbox[0]}, y={bbox[1]}, w={bbox[2]}, h={bbox[3]}")

    # 3. 可视化并保存中间结果
    print("\n[3/6] 保存可视化中间结果...")
    visualizer = Visualizer()

    # 保存水印mask
    visualizer.save_mask(mask, output_mask_path)
    print(f"    水印掩码已保存: {output_mask_path}")

    # 保存带红色框的原图
    visualizer.save_bbox_image(image, bbox, output_bbox_path)
    print(f"    边界框图像已保存: {output_bbox_path}")

    # 4. 去除水印
    print("\n[4/6] 使用inpaint方法去除水印...")
    remover = WatermarkRemover(method='telea')  # 使用Telea方法
    inpainted_image = remover.remove(image, mask, inpaint_radius=5)
    print(f"    水印去除完成")

    # 5. 保存修复后的图像
    print(f"\n[5/6] 保存修复后的图像...")
    cv2.imwrite(output_inpainted_path, inpainted_image)
    print(f"    修复后的图像已保存: {output_inpainted_path}")

    # 6. 计算并保存质量指标
    print("\n[6/6] 计算并保存质量指标...")
    calculator = MetricsCalculator()

    # 计算非水印区域的PSNR和SSIM
    # 这里比较的是原图和修复后图像在非水印区域的差异
    # 用于验证修复算法是否在非水印区域引入了不必要的变化
    metrics = calculator.calculate_all(image, inpainted_image, mask)

    print(f"    PSNR (非水印区域): {metrics['psnr']:.4f} dB")
    print(f"    SSIM (非水印区域): {metrics['ssim']:.6f}")

    # 写入文件
    calculator.write_metrics_to_file(metrics, output_metrics_path)
    print(f"    指标已保存: {output_metrics_path}")

    print("\n" + "=" * 50)
    print("处理完成!")
    print("=" * 50)
    print("\n生成的文件:")
    print(f"  - {output_inpainted_path}: 去除水印后的图像")
    print(f"  - {output_mask_path}: 水印区域掩码")
    print(f"  - {output_bbox_path}: 标有水印边界框的原图")
    print(f"  - {output_metrics_path}: 质量评估指标")


if __name__ == "__main__":
    main()
