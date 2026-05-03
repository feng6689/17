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
    debug_dir = 'debug_output'

    # 检查输入文件是否存在
    if not os.path.exists(input_image_path):
        print(f"错误: 输入文件 {input_image_path} 不存在!")
        sys.exit(1)

    print("=" * 50)
    print("自动水印去除程序")
    print("=" * 50)

    # 创建调试输出目录
    if not os.path.exists(debug_dir):
        os.makedirs(debug_dir)

    # 1. 读取输入图像
    print(f"\n[1/6] 读取输入图像: {input_image_path}")
    image = cv2.imread(input_image_path)
    if image is None:
        print(f"错误: 无法读取图像 {input_image_path}")
        sys.exit(1)
    h, w = image.shape[:2]
    total_pixels = h * w
    print(f"    图像尺寸: {w} x {h} = {total_pixels} 像素")

    # 2. 检测水印区域（启用调试模式）
    print("\n[2/6] 自动检测水印区域...")
    detector = WatermarkDetector(debug=True)
    mask, bbox = detector.detect(image)

    # 获取调试图像并保存
    debug_images = detector.get_debug_images()
    for name, debug_img in debug_images.items():
        cv2.imwrite(os.path.join(debug_dir, f'{name}.png'), debug_img)
    print(f"    调试图像已保存到: {debug_dir}/")

    # 检查掩码大小
    mask_pixels = np.sum(mask > 0)
    mask_ratio = mask_pixels / total_pixels
    print(f"    掩码像素数: {mask_pixels} ({mask_ratio*100:.2f}%)")

    # 保护措施：如果掩码太大（超过图像的1/4），缩小它
    MAX_MASK_RATIO = 0.25  # 最大允许掩码占图像的25%

    if mask_ratio > MAX_MASK_RATIO:
        print(f"    警告: 掩码过大 ({mask_ratio*100:.2f}% > {MAX_MASK_RATIO*100}%)")
        print("    正在缩小掩码...")

        # 方法1: 尝试只保留最大的连通区域
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
            mask, connectivity=8
        )

        if num_labels > 1:
            # 找到最大的区域（排除背景）
            areas = stats[1:, cv2.CC_STAT_AREA]
            if len(areas) > 0:
                largest_idx = np.argmax(areas) + 1
                largest_area = stats[largest_idx, cv2.CC_STAT_AREA]
                largest_ratio = largest_area / total_pixels

                if largest_ratio <= MAX_MASK_RATIO:
                    # 只保留最大的区域
                    new_mask = np.zeros_like(mask)
                    new_mask[labels == largest_idx] = 255
                    mask = new_mask
                    print(f"    已缩小到最大区域: {largest_area} 像素 ({largest_ratio*100:.2f}%)")
                else:
                    # 即使最大的区域也太大，尝试收缩
                    print(f"    最大区域仍然过大: {largest_ratio*100:.2f}%")
                    print("    正在收缩掩码...")

                    # 多次腐蚀
                    kernel = np.ones((5, 5), np.uint8)
                    iterations = 0
                    while np.sum(mask > 0) / total_pixels > MAX_MASK_RATIO and iterations < 10:
                        mask = cv2.erode(mask, kernel, iterations=1)
                        iterations += 1

                    print(f"    已收缩 {iterations} 次")
                    print(f"    最终掩码: {np.sum(mask > 0)} 像素")

        # 如果掩码仍然太大，使用空掩码
        if np.sum(mask > 0) / total_pixels > MAX_MASK_RATIO:
            print("    警告: 无法将掩码缩小到合理范围")
            print("    请检查图像或调整阈值参数")
            # 这时候可以选择：
            # 1. 使用空掩码（不修复任何区域）
            # 2. 提示用户手动选择区域
            # 这里选择使用空掩码，避免破坏整个图像
            mask = np.zeros_like(mask)
            print("    已将掩码置空，不进行修复")

    # 重新计算bbox
    if np.sum(mask) > 0:
        coords = cv2.findNonZero(mask)
        if coords is not None:
            bbox = cv2.boundingRect(coords)
        else:
            bbox = None
    else:
        bbox = None

    print(f"    最终水印区域掩码已生成")
    if bbox:
        print(f"    水印边界框: x={bbox[0]}, y={bbox[1]}, w={bbox[2]}, h={bbox[3]}")
    else:
        print(f"    警告: 未检测到有效水印区域")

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

    if np.sum(mask) > 0:
        remover = WatermarkRemover(method='telea')
        inpainted_image = remover.remove(image, mask, inpaint_radius=3)  # 减小修复半径
        print(f"    水印去除完成")
    else:
        # 如果没有检测到水印，直接使用原图
        print("    警告: 未检测到水印区域，跳过修复步骤")
        inpainted_image = image.copy()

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

    if metrics['psnr'] is not None:
        print(f"    PSNR (非水印区域): {metrics['psnr']:.4f} dB")
    else:
        print(f"    PSNR (非水印区域): 无法计算（无非水印区域）")

    if metrics['ssim'] is not None:
        print(f"    SSIM (非水印区域): {metrics['ssim']:.6f}")
    else:
        print(f"    SSIM (非水印区域): 无法计算（无非水印区域）")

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
    print(f"  - {debug_dir}/: 调试中间结果")


if __name__ == "__main__":
    main()
