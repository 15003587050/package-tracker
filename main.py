#!/usr/bin/env python3
"""
快递追踪系统 - 实时包裹检测
命令行入口点，用于实时摄像头追踪
"""

import argparse
import sys
from pathlib import Path

from src.tracker import RealtimePackageTracker


def parse_arguments():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(
        description="使用计算机视觉技术实时查找快递包裹",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
使用示例：
  # 使用默认摄像头查找快递号 10-1-2015
  python main.py --target-id "10-1-2015"
  
  # 使用不同的摄像头和模型
  python main.py --target-id "SF123456" --camera 1 --model "yolov8s.pt"
  
  # 调整匹配灵敏度
  python main.py --target-id "10-1-2015" --match-threshold 0.55
  
  # 显示调试信息
  python main.py --target-id "10-1-2015" --verbose
        """,
    )

    parser.add_argument(
        "--target-id",
        type=str,
        required=True,
        help="要查找的目标快递号 (例如: '10-1-2015')",
    )

    parser.add_argument(
        "--camera",
        type=int,
        default=0,
        help="摄像头设备ID (默认: 0 表示内置摄像头)",
    )

    parser.add_argument(
        "--model",
        type=str,
        default="yolov8n.pt",
        help="检测模型名称 (默认: yolov8n.pt)",
    )

    parser.add_argument(
        "--confidence",
        type=float,
        default=0.3,
        help="检测置信度阈值 (0-1, 默认: 0.3)",
    )

    parser.add_argument(
        "--match-threshold",
        type=float,
        default=0.65,
        help="OCR匹配阈值 (0-1, 默认: 0.65)",
    )

    parser.add_argument(
        "--verbose",
        action="store_true",
        help="显示调试信息",
    )

    parser.add_argument(
        "--no-gpu",
        action="store_true",
        help="强制使用CPU模式（禁用GPU）",
    )

    parser.add_argument(
        "--config",
        type=str,
        default="config.yaml",
        help="配置文件路径",
    )

    return parser.parse_args()


def main():
    """主函数入口"""
    args = parse_arguments()

    print("\n" + "=" * 60)
    print("🎁 快递追踪系统 - 实时检测")
    print("=" * 60)
    print(f"目标快递号: {args.target_id}")
    print(f"摄像头设备: {args.camera}")
    print(f"检测模型: {args.model}")
    print(f"检测置信度: {args.confidence}")
    print(f"匹配阈值: {args.match_threshold}")
    print("=" * 60 + "\n")

    try:
        # 创建追踪器
        tracker = RealtimePackageTracker(
            target_id=args.target_id,
            camera_id=args.camera,
            model_name=args.model,
            confidence_threshold=args.confidence,
            match_threshold=args.match_threshold,
            verbose=args.verbose,
            use_gpu=not args.no_gpu,
        )

        # 运行追踪
        print("正在启动实时追踪...\n")
        tracker.run()

        print("\n✅ 追踪完成")
        return 0

    except KeyboardInterrupt:
        print("\n⏸️  用户中断追踪")
        return 1
    except Exception as e:
        print(f"\n❌ 错误: {e}")
        if args.verbose:
            import traceback
            traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
