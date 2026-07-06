"""
快递追踪系统 - 核心追踪模块
处理检测、OCR识别、匹配和实时处理
"""

import cv2
import numpy as np
import supervision as sv
from pathlib import Path
from typing import Optional, List, Tuple, Dict
from threading import Thread
import queue
import time

try:
    from ultralytics import YOLO
except ImportError:
    print("警告: 未安装ultralytics。请使用以下命令安装: pip install ultralytics")
    YOLO = None

try:
    from paddleocr import PaddleOCR
except ImportError:
    print("警告: 未安装paddleocr。请使用以下命令安装: pip install paddleocr")
    PaddleOCR = None


class PackageDetector:
    """包裹检测器 - 使用YOLO进行目标检测"""

    def __init__(self, model_name: str = "yolov8n.pt", use_gpu: bool = False):
        """初始化检测器"""
        if YOLO is None:
            raise ImportError("需要安装ultralytics。请使用: pip install ultralytics")

        print(f"正在加载检测模型: {model_name}...")
        device = "cuda" if use_gpu else "cpu"
        self.model = YOLO(model_name)
        self.device = device

    def detect(self, frame: np.ndarray, confidence: float = 0.3) -> sv.Detections:
        """检测帧中的所有包裹"""
        results = self.model(frame, conf=confidence, verbose=False, device=self.device)[0]
        detections = sv.Detections.from_ultralytics(results)
        return detections


class PackageOCR:
    """文字识别引擎 - 使用PaddleOCR从包裹提取文字"""

    def __init__(self, language: str = "ch", use_gpu: bool = False):
        """初始化OCR引擎"""
        if PaddleOCR is None:
            raise ImportError("需要安装paddleocr。请使用: pip install paddleocr")

        print(f"正在加载OCR模型 (语言: {language})...")
        self.ocr = PaddleOCR(use_angle_cls=True, lang=language)
        self.use_gpu = use_gpu

    def extract_text(self, frame: np.ndarray, box: List[float], margin: int = 10) -> str:
        """从感兴趣区域(ROI)提取文字"""
        x1, y1, x2, y2 = map(int, box)
        # 扩大搜索范围以提高识别准确率
        x1 = max(0, x1 - margin)
        y1 = max(0, y1 - margin)
        x2 = min(frame.shape[1], x2 + margin)
        y2 = min(frame.shape[0], y2 + margin)

        roi = frame[y1:y2, x1:x2]
        if roi.size == 0:
            return ""

        # 调用PaddleOCR进行识别
        result = self.ocr.ocr(roi, cls=True)
        text = ""
        if result and result[0]:
            for line in result[0]:
                text += line[1][0]  # 提取识别的文字

        return text.strip()


class PackageMatcher:
    """快递号匹配器 - 使用模糊匹配找出目标包裹"""

    @staticmethod
    def match(target: str, text: str, threshold: float = 0.65) -> Tuple[bool, float]:
        """匹配目标快递号与OCR识别的文字"""
        # 使用Supervision内置的编辑距离函数
        similarity = sv.fuzzy_match_index(target, text)
        matched = similarity >= threshold
        return matched, similarity

    @staticmethod
    def preprocess(text: str) -> str:
        """预处理文字用于匹配"""
        # 移除空格和换行符
        text = text.replace(" ", "").replace("\n", "")
        return text


class PackageTracker:
    """包裹追踪器基类 - 用于处理文件（视频/图像）"""

    def __init__(
        self,
        target_id: str,
        model_name: str = "yolov8n.pt",
        use_gpu: bool = False,
    ):
        """初始化追踪器"""
        self.target_id = target_id
        self.detector = PackageDetector(model_name, use_gpu)
        self.ocr = PackageOCR(use_gpu=use_gpu)
        self.matcher = PackageMatcher()
        # 使用ByteTrack进行多目标追踪
        self.tracker = sv.ByteTrack()

    def process_frame(
        self,
        frame: np.ndarray,
        confidence_threshold: float = 0.3,
        match_threshold: float = 0.65,
    ) -> Tuple[np.ndarray, List[Dict]]:
        """处理单帧图像"""
        # 步骤1: 检测包裹
        detections = self.detector.detect(frame, confidence=confidence_threshold)

        if len(detections) == 0:
            return frame, []

        # 步骤2: 应用追踪器保持包裹ID连贯
        detections = self.tracker.update_with_detections(detections)

        # 步骤3: 提取文字并匹配
        matched_indices = []
        recognized_texts = []

        for idx, box in enumerate(detections.xyxy):
            # 从包裹区域提取文字
            text = self.ocr.extract_text(frame, box)
            text = self.matcher.preprocess(text)
            recognized_texts.append(text)

            # 进行模糊匹配
            matched, similarity = self.matcher.match(self.target_id, text, match_threshold)
            if matched:
                matched_indices.append(idx)

        # 步骤4: 可视化标注
        annotated_frame = self._annotate_frame(
            frame, detections, matched_indices, recognized_texts
        )

        # 构建结果
        results = [
            {
                "index": idx,
                "box": detections.xyxy[idx],
                "text": recognized_texts[idx],
                "tracker_id": detections.tracker_id[idx]
                if detections.tracker_id is not None
                else None,
                "matched": idx in matched_indices,
            }
            for idx in range(len(detections))
        ]

        return annotated_frame, results

    def _annotate_frame(
        self,
        frame: np.ndarray,
        detections: sv.Detections,
        matched_indices: List[int],
        texts: List[str],
    ) -> np.ndarray:
        """标注帧图像"""
        annotated = frame.copy()

        # 分离匹配和未匹配的检测
        if matched_indices:
            matched_mask = np.zeros(len(detections), dtype=bool)
            matched_mask[matched_indices] = True
            matched_dets = detections[matched_mask]
            unmatched_dets = detections[~matched_mask]
        else:
            matched_dets = sv.Detections.empty()
            unmatched_dets = detections

        # 绘制未匹配的包裹（灰色细框）
        if len(unmatched_dets) > 0:
            box_annotator = sv.BoxAnnotator(
                color=sv.Color.from_rgb((128, 128, 128)), thickness=1
            )
            annotated = box_annotator.annotate(annotated, unmatched_dets)

        # 绘制匹配的包裹（绿色加粗框）
        if len(matched_dets) > 0:
            box_annotator = sv.BoxAnnotator(color=sv.Color.GREEN, thickness=4)
            annotated = box_annotator.annotate(annotated, matched_dets)

            # 添加"已匹配"标签
            labels = [f"✓ {self.target_id}"] * len(matched_dets)
            label_annotator = sv.LabelAnnotator(
                text_color=sv.Color.WHITE,
                text_scale=0.8,
                text_thickness=2,
                background_color=sv.Color.GREEN,
            )
            annotated = label_annotator.annotate(annotated, matched_dets, labels)

        # 绘制识别的文字标签
        text_labels = [
            f"{"✓" if i in matched_indices else "✗"} {texts[i]}"
            for i in range(len(detections))
        ]
        label_annotator_text = sv.LabelAnnotator(
            text_scale=0.6,
            text_thickness=1,
            background_color=sv.Color.from_rgb((180, 180, 180)),
        )
        annotated = label_annotator_text.annotate(annotated, detections, text_labels)

        return annotated

    def process_video(
        self,
        input_path: str,
        output_path: Optional[str] = None,
        confidence_threshold: float = 0.3,
        match_threshold: float = 0.65,
    ):
        """处理视频文件"""
        cap = cv2.VideoCapture(input_path)
        if not cap.isOpened():
            print(f"无法打开视频: {input_path}")
            return

        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        if output_path is None:
            output_path = str(Path(input_path).stem) + "_tracked.mp4"

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

        frame_count = 0
        matched_frames = []

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame_count += 1
            print(f"处理第 {frame_count} 帧...", end="\r")

            annotated, results = self.process_frame(
                frame, confidence_threshold, match_threshold
            )
            out.write(annotated)

            # 记录找到目标的帧
            if any(r["matched"] for r in results):
                matched_frames.append(frame_count)

        cap.release()
        out.release()
        print(f"\n✓ 输出已保存到: {output_path}")
        print(f"匹配的帧: {matched_frames}")

    def process_image(
        self,
        input_path: str,
        output_path: Optional[str] = None,
        confidence_threshold: float = 0.3,
        match_threshold: float = 0.65,
    ):
        """处理单张图像"""
        frame = cv2.imread(input_path)
        if frame is None:
            print(f"无法打开图像: {input_path}")
            return

        annotated, results = self.process_frame(
            frame, confidence_threshold, match_threshold
        )

        if output_path is None:
            output_path = str(Path(input_path).stem) + "_tracked.jpg"

        cv2.imwrite(output_path, annotated)
        print(f"✓ 输出已保存到: {output_path}")


class RealtimePackageTracker(PackageTracker):
    """实时快递追踪器 - 使用摄像头进行实时处理"""

    def __init__(
        self,
        target_id: str,
        camera_id: int = 0,
        model_name: str = "yolov8n.pt",
        confidence_threshold: float = 0.3,
        match_threshold: float = 0.65,
        verbose: bool = False,
        use_gpu: bool = False,
    ):
        """初始化实时追踪器"""
        super().__init__(target_id, model_name, use_gpu)
        self.camera_id = camera_id
        self.confidence_threshold = confidence_threshold
        self.match_threshold = match_threshold
        self.verbose = verbose
        self.running = True

        # 异步OCR的队列系统
        self.ocr_queue = queue.Queue(maxsize=5)
        self.results_queue = queue.Queue()

    def ocr_worker(self):
        """后台OCR处理线程"""
        while self.running:
            try:
                frame, boxes, indices = self.ocr_queue.get(timeout=1)
                texts = []
                for idx in indices:
                    # 从包裹区域提取文字
                    text = self.ocr.extract_text(frame, boxes[idx])
                    texts.append(self.matcher.preprocess(text))
                # 将结果放入结果队列
                self.results_queue.put((indices, texts))
            except queue.Empty:
                continue

    def process_frame_async(
        self, frame: np.ndarray
    ) -> Tuple[np.ndarray, List[int], Dict[int, str]]:
        """使用异步OCR处理帧"""
        # 检测包裹
        detections = self.detector.detect(frame, self.confidence_threshold)

        if len(detections) == 0:
            return frame, [], {}

        # 应用追踪
        detections = self.tracker.update_with_detections(detections)

        # 将OCR任务提交到后台线程（不阻塞主线程）
        try:
            self.ocr_queue.put_nowait(
                (frame.copy(), detections.xyxy, range(len(detections)))
            )
        except queue.Full:
            pass  # 队列满则跳过本帧的OCR

        # 获取上一帧的OCR结果
        matched_indices = []
        recognized_texts = {}

        try:
            indices, texts = self.results_queue.get_nowait()
            for idx, text in zip(indices, texts):
                recognized_texts[idx] = text
                # 进行模糊匹配
                matched, _ = self.matcher.match(
                    self.target_id, text, self.match_threshold
                )
                if matched:
                    matched_indices.append(idx)
        except queue.Empty:
            pass

        # 标注画面
        annotated = self._annotate_frame_with_dict(
            frame, detections, matched_indices, recognized_texts
        )

        return annotated, matched_indices, recognized_texts

    def _annotate_frame_with_dict(
        self,
        frame: np.ndarray,
        detections: sv.Detections,
        matched_indices: List[int],
        texts_dict: Dict[int, str],
    ) -> np.ndarray:
        """用文字字典标注画面"""
        annotated = frame.copy()

        # 分离匹配和未匹配的检测
        if matched_indices:
            matched_mask = np.zeros(len(detections), dtype=bool)
            matched_mask[matched_indices] = True
            matched_dets = detections[matched_mask]
            unmatched_dets = detections[~matched_mask]
        else:
            matched_dets = sv.Detections.empty()
            unmatched_dets = detections

        # 绘制未匹配的包裹
        if len(unmatched_dets) > 0:
            box_annotator = sv.BoxAnnotator(
                color=sv.Color.from_rgb((128, 128, 128)), thickness=1
            )
            annotated = box_annotator.annotate(annotated, unmatched_dets)

        # 绘制匹配的包裹
        if len(matched_dets) > 0:
            box_annotator = sv.BoxAnnotator(color=sv.Color.GREEN, thickness=4)
            annotated = box_annotator.annotate(annotated, matched_dets)

            labels = [f"✓ {self.target_id}"] * len(matched_dets)
            label_annotator = sv.LabelAnnotator(
                text_color=sv.Color.WHITE,
                text_scale=0.8,
                text_thickness=2,
                background_color=sv.Color.GREEN,
            )
            annotated = label_annotator.annotate(annotated, matched_dets, labels)

        # 绘制识别的文字标签
        if texts_dict:
            text_labels = []
            for i in range(len(detections)):
                if i in texts_dict:
                    is_matched = i in matched_indices
                    prefix = "✓" if is_matched else "✗"
                    text_labels.append(f"{prefix} {texts_dict[i]}")
                else:
                    text_labels.append("...")

            label_annotator_text = sv.LabelAnnotator(
                text_scale=0.5,
                text_thickness=1,
                background_color=sv.Color.from_rgb((180, 180, 180)),
            )
            annotated = label_annotator_text.annotate(annotated, detections, text_labels)

        return annotated

    def run(self):
        """运行实时追踪主循环"""
        # 打开摄像头
        cap = cv2.VideoCapture(self.camera_id)
        if not cap.isOpened():
            print(f"❌ 无法打开摄像头 {self.camera_id}")
            return

        # 设置摄像头参数（提高性能）
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        cap.set(cv2.CAP_PROP_FPS, 30)

        # 启动后台OCR线程
        ocr_thread = Thread(target=self.ocr_worker, daemon=True)
        ocr_thread.start()

        print("✅ 摄像头已打开")
        print(f"🔍 搜索目标: {self.target_id}")
        print("按 'q' 退出，按 'space' 暂停\n")

        fps_counter = 0
        start_time = time.time()

        while self.running:
            ret, frame = cap.read()
            if not ret:
                print("❌ 读取帧失败")
                break

            # 处理帧（使用异步OCR）
            annotated, matched, texts = self.process_frame_async(frame)

            # 计算FPS
            fps_counter += 1
            elapsed = time.time() - start_time
            if elapsed >= 1.0:
                fps = fps_counter / elapsed
                fps_counter = 0
                start_time = time.time()
            else:
                fps = fps_counter / elapsed

            # 显示FPS和目标信息
            cv2.putText(
                annotated,
                f"FPS: {fps:.1f} | 目标: {self.target_id}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2,
            )

            # 显示帮助信息
            cv2.putText(
                annotated,
                "按 'q' 退出, 'space' 暂停",
                (10, annotated.shape[0] - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (200, 200, 200),
                1,
            )

            # 显示结果
            cv2.imshow(f"快递追踪系统 - 目标: {self.target_id}", annotated)

            # 处理键盘输入
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                print("\n✅ 正在退出...")
                break
            elif key == ord(" "):
                print("⏸ 已暂停")
                cv2.waitKey(0)

        # 清理资源
        self.running = False
        cap.release()
        cv2.destroyAllWindows()
