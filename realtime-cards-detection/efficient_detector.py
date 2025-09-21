#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
高效实时扑克牌检测器
集成关键帧提取技术，优化检测性能
"""

import cv2
import numpy as np
from ultralytics import YOLO
import time
import argparse
import os
import sys
from collections import defaultdict, deque
import threading
import queue

from keyframe_extractor import AdaptiveKeyFrameExtractor

# 添加预处理模块路径
sys.path.append(os.path.join(os.path.dirname(__file__), 'preprocessing'))

try:
    from preprocessing.frame_difference_detector import FrameDifferenceDetector
    from preprocessing.image_preprocessor import ImagePreprocessor, FilterType, EnhancementType
    PREPROCESSING_AVAILABLE = True
except ImportError:
    print("警告: 预处理模块不可用，将禁用预处理功能")
    PREPROCESSING_AVAILABLE = False

class EfficientCardsDetector:
    def __init__(self, 
                 model_path="yolov8s_playing_cards.pt", 
                 confidence_threshold=0.5,
                 use_keyframe_extraction=True,
                 enable_threading=True,
                 enable_preprocessing=False,
                 enable_frame_difference=False,
                 show_preprocessing_preview=False,
                 frame_difference_offset=1,
                 frame_difference_method='absolute',
                 frame_buffer_size=10):
        """
        初始化高效扑克牌检测器
        
        Args:
            model_path (str): YOLO模型文件路径
            confidence_threshold (float): 置信度阈值
            use_keyframe_extraction (bool): 是否使用关键帧提取
            enable_threading (bool): 是否启用多线程处理
        """
        self.model = YOLO(model_path)
        self.confidence_threshold = confidence_threshold
        self.use_keyframe_extraction = use_keyframe_extraction
        self.enable_threading = enable_threading
        self.enable_preprocessing = enable_preprocessing and PREPROCESSING_AVAILABLE
        self.enable_frame_difference = enable_frame_difference and PREPROCESSING_AVAILABLE
        self.show_preprocessing_preview = show_preprocessing_preview
        
        # 关键帧提取器
        if self.use_keyframe_extraction:
            self.keyframe_extractor = AdaptiveKeyFrameExtractor(
                similarity_threshold=0.85,
                min_interval=0.2,
                max_interval=1.5,
                motion_threshold=800
            )
        
        # 帧差检测配置
        self.frame_difference_offset = frame_difference_offset
        self.frame_difference_method = frame_difference_method
        self.frame_buffer_size = frame_buffer_size
        
        # 预处理组件
        if PREPROCESSING_AVAILABLE:
            if self.enable_preprocessing or self.enable_frame_difference:
                self.preprocessor = ImagePreprocessor(frame_buffer_size=frame_buffer_size)
                if self.enable_preprocessing:
                    self.preprocessing_pipeline = self._create_preprocessing_pipeline()
        
        # 预处理窗口名称
        self.preprocessing_windows = {
            'preprocessed': 'Preprocessed Frame',
            'difference': 'Frame Difference',
            'combined': 'Combined Result'
        }
        
        # 线程相关属性
        self.detection_queue = queue.Queue(maxsize=10)
        self.result_queue = queue.Queue(maxsize=10)
        self.detection_thread = None
        self.thread_running = False
        
        # 统计信息
        self.frame_count = 0
        self.fps_counter = deque(maxlen=30)
        self.last_fps_time = time.time()
        self.detection_times = deque(maxlen=100)
        self.card_statistics = defaultdict(int)
        self.total_detections = 0
        
        # 性能统计
        self.stats = {
            'total_frames': 0,
            'detection_frames': 0,
            'processed_frames': 0,
            'keyframes_extracted': 0,
            'start_time': time.time(),
            'total_detection_time': 0,
            'frames_saved': 0,
            'cache_hits': 0,
            'detections_made': 0,
            'fps_history': deque(maxlen=30),
            'frame_differences_computed': 0,
            'preprocessing_operations': 0
        }
        
        # 检测缓存相关
        self.last_detection_time = 0
        self.detection_cache_duration = 0.1  # 100ms缓存
        self.cached_detection_results = []
        self.last_detection_results = []
        
        # 添加缺失的统计项
        self.stats['cache_hits'] = 0
        self.stats['cache_misses'] = 0
        self.stats['fps_history'] = deque(maxlen=30)
        self.stats['detections_made'] = 0
        
        # 卡牌类别
        self.card_classes = self.model.names if hasattr(self.model, 'names') else {}
        
        # 花色颜色映射
        self.suit_colors = {
            'hearts': (0, 0, 255),    # 红心 - 红色
            'diamonds': (0, 0, 255),  # 方块 - 红色
            'clubs': (0, 0, 0),       # 梅花 - 黑色
            'spades': (0, 0, 0)       # 黑桃 - 黑色
        }
    
    def _create_preprocessing_pipeline(self):
        """
        创建预处理管道
        """
        operations = [
            # 降噪
            {'type': 'filter', 'filter_type': 'gaussian', 'kernel_size': (3, 3)},
            # 对比度增强
            {'type': 'enhancement', 'enhancement_type': 'clahe'},
            # 轻微锐化
            {'type': 'enhancement', 'enhancement_type': 'sharpening'}
        ]
        
        return self.preprocessor.create_preprocessing_pipeline(operations)
    
    def preprocess_frame(self, frame):
        """
        预处理帧
        
        Args:
            frame: 输入帧
            
        Returns:
            预处理后的帧和相关信息
        """
        result_info = {
            'preprocessed_frame': frame,
            'difference_mask': None,
            'combined_result': frame,
            'difference_stats': None
        }
        
        # 应用图像预处理
        if self.enable_preprocessing:
            result_info['preprocessed_frame'] = self.preprocessing_pipeline(frame)
            self.stats['preprocessing_operations'] += 1
        
        # 应用帧差检测
        if self.enable_frame_difference:
            # 添加帧到缓冲区
            self.preprocessor.add_frame(result_info['preprocessed_frame'])
            
            # 获取帧差
            if self.preprocessor.is_frame_buffer_ready(self.frame_difference_offset + 1):
                diff_result = self.preprocessor.compute_frame_difference(
                    frame_offset=self.frame_difference_offset, 
                    method=self.frame_difference_method,
                    threshold=30
                )
                if diff_result:
                    difference_mask, diff_intensity, stats = diff_result
                    result_info['difference_stats'] = stats
                    self.stats['frame_differences_computed'] += 1
                else:
                    difference_mask = np.zeros(result_info['preprocessed_frame'].shape[:2], dtype=np.uint8)
            else:
                difference_mask = np.zeros(result_info['preprocessed_frame'].shape[:2], dtype=np.uint8)
            
            result_info['difference_mask'] = difference_mask
            
            # 创建组合结果
            result_info['combined_result'] = self._create_combined_result(
                result_info['preprocessed_frame'], difference_mask
            )
        
        return result_info
    
    def _create_combined_result(self, frame, difference_mask):
        """
        创建组合结果图像
        
        Args:
            frame: 预处理后的帧
            difference_mask: 差异掩码
            
        Returns:
            组合结果图像
        """
        if difference_mask is None:
            return frame
        
        # 将掩码转换为3通道
        if len(difference_mask.shape) == 2:
            mask_3ch = cv2.cvtColor(difference_mask, cv2.COLOR_GRAY2BGR)
        else:
            mask_3ch = difference_mask
        
        # 创建彩色差异显示
        colored_diff = np.zeros_like(frame)
        colored_diff[:, :, 2] = difference_mask  # 红色通道显示差异
        
        # 混合原始图像和差异
        alpha = 0.7
        result = cv2.addWeighted(frame, alpha, colored_diff, 1-alpha, 0)
        
        # 添加差异轮廓
        contours, _ = cv2.findContours(difference_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(result, contours, -1, (0, 255, 0), 2)
        
        return result
    
    def _setup_preprocessing_windows(self):
        """
        设置预处理预览窗口
        """
        for window_name in self.preprocessing_windows.values():
            cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(window_name, 400, 300)
    
    def _show_preprocessing_preview(self, original_frame, preprocessing_info):
        """
        显示预处理预览
        
        Args:
            original_frame: 原始帧
            preprocessing_info: 预处理信息字典
        """
        if self.enable_preprocessing:
            cv2.imshow(self.preprocessing_windows['preprocessed'], 
                      preprocessing_info['preprocessed_frame'])
        
        if self.enable_frame_difference and preprocessing_info['difference_mask'] is not None:
            cv2.imshow(self.preprocessing_windows['difference'], 
                      preprocessing_info['difference_mask'])
            cv2.imshow(self.preprocessing_windows['combined'], 
                      preprocessing_info['combined_result'])
    
    def toggle_preprocessing(self):
        """
        切换图像预处理模式
        """
        self.enable_preprocessing = not self.enable_preprocessing
        if self.enable_preprocessing:
            if not hasattr(self, 'preprocessor'):
                self.preprocessor = ImagePreprocessor()
                self.preprocessing_pipeline = self._create_preprocessing_pipeline()
            print("图像预处理已启用")
        else:
            print("图像预处理已禁用")
    
    def toggle_frame_difference(self):
        """
        切换帧差检测模式
        """
        self.enable_frame_difference = not self.enable_frame_difference
        if self.enable_frame_difference:
            if not hasattr(self, 'frame_detector'):
                self.frame_detector = FrameDifferenceDetector(
                     frame_buffer_size=5
                 )
            print("帧差检测已启用")
        else:
            print("帧差检测已禁用")
    
    def toggle_preprocessing_preview(self):
        """
        切换预处理预览模式
        """
        self.show_preprocessing_preview = not self.show_preprocessing_preview
        if self.show_preprocessing_preview:
            self._setup_preprocessing_windows()
            print("预处理预览已启用")
        else:
            # 关闭预处理预览窗口
            for window_name in self.preprocessing_windows.values():
                try:
                    cv2.destroyWindow(window_name)
                except:
                    pass
            print("预处理预览已禁用")
        
        # 扑克牌类别映射
        self.card_classes = {
            0: '10C', 1: '10D', 2: '10H', 3: '10S',
            4: '2C', 5: '2D', 6: '2H', 7: '2S',
            8: '3C', 9: '3D', 10: '3H', 11: '3S',
            12: '4C', 13: '4D', 14: '4H', 15: '4S',
            16: '5C', 17: '5D', 18: '5H', 19: '5S',
            20: '6C', 21: '6D', 22: '6H', 23: '6S',
            24: '7C', 25: '7D', 26: '7H', 27: '7S',
            28: '8C', 29: '8D', 30: '8H', 31: '8S',
            32: '9C', 33: '9D', 34: '9H', 35: '9S',
            36: 'AC', 37: 'AD', 38: 'AH', 39: 'AS',
            40: 'JC', 41: 'JD', 42: 'JH', 43: 'JS',
            44: 'KC', 45: 'KD', 46: 'KH', 47: 'KS',
            48: 'QC', 49: 'QD', 50: 'QH', 51: 'QS'
        }
        
        # 花色颜色映射
        self.suit_colors = {
            'C': (0, 0, 0),      # 梅花 - 黑色
            'S': (0, 0, 0),      # 黑桃 - 黑色
            'H': (0, 0, 255),    # 红心 - 红色
            'D': (0, 0, 255)     # 方块 - 红色
        }
        
        # 检测结果缓存
        self.last_detection_results = []
        self.last_detection_time = 0
        self.detection_cache_duration = 0.1  # 缓存持续时间（秒）
        
        # 多线程相关
        if self.enable_threading:
            self.detection_queue = queue.Queue(maxsize=2)
            self.result_queue = queue.Queue(maxsize=2)
            self.detection_thread = None
            self.thread_running = False
        
        # 统计信息已在上面定义
    
    def extract_card_info(self, card_name):
        """
        从扑克牌名称中提取数字和花色
        """
        if len(card_name) == 2:
            return card_name[0], card_name[1]
        elif len(card_name) == 3:
            return card_name[:2], card_name[2]
        else:
            return card_name, ''
    
    def detection_worker(self):
        """
        检测工作线程
        """
        while self.thread_running:
            try:
                frame, timestamp = self.detection_queue.get(timeout=1.0)
                if frame is None:
                    break
                
                # 执行检测
                results = self.model(frame, verbose=False)
                detected_cards = self.process_detection_results(results)
                
                # 将结果放入结果队列
                try:
                    self.result_queue.put((detected_cards, timestamp), timeout=0.1)
                except queue.Full:
                    pass  # 如果队列满了，丢弃旧结果
                
                self.stats['detections_made'] += 1
                
            except queue.Empty:
                continue
            except Exception as e:
                print(f"检测线程错误: {e}")
    
    def start_detection_thread(self):
        """
        启动检测线程
        """
        if self.enable_threading and not self.thread_running:
            self.thread_running = True
            self.detection_thread = threading.Thread(target=self.detection_worker)
            self.detection_thread.daemon = True
            self.detection_thread.start()
    
    def stop_detection_thread(self):
        """
        停止检测线程
        """
        if self.enable_threading and self.thread_running:
            self.thread_running = False
            try:
                self.detection_queue.put((None, None), timeout=1.0)
            except queue.Full:
                pass
            if self.detection_thread:
                self.detection_thread.join(timeout=2.0)
    
    def process_detection_results(self, results):
        """
        处理YOLO检测结果
        """
        detected_cards = []
        
        for result in results:
            boxes = result.boxes
            if boxes is not None:
                for box in boxes:
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    confidence = box.conf[0].cpu().numpy()
                    class_id = int(box.cls[0].cpu().numpy())
                    
                    if confidence < self.confidence_threshold:
                        continue
                    
                    card_name = self.card_classes.get(class_id, f"Unknown_{class_id}")
                    number, suit = self.extract_card_info(card_name)
                    
                    detected_cards.append({
                        'name': card_name,
                        'number': number,
                        'suit': suit,
                        'confidence': confidence,
                        'bbox': (int(x1), int(y1), int(x2), int(y2))
                    })
        
        return detected_cards
    
    def get_detection_results(self, frame, current_time):
        """
        获取检测结果（支持缓存和多线程）
        """
        # 检查是否可以使用缓存结果
        if (current_time - self.last_detection_time < self.detection_cache_duration and 
            self.last_detection_results):
            self.stats['cache_hits'] += 1
            return self.last_detection_results
        
        detected_cards = []
        
        if self.enable_threading:
            # 多线程模式
            # 提交新的检测任务
            try:
                self.detection_queue.put((frame.copy(), current_time), timeout=0.01)
            except queue.Full:
                pass  # 如果队列满了，跳过这一帧
            
            # 尝试获取检测结果
            try:
                detected_cards, result_time = self.result_queue.get_nowait()
                self.last_detection_results = detected_cards
                self.last_detection_time = result_time
                self.stats['processed_frames'] += 1
            except queue.Empty:
                # 没有新结果，使用缓存结果
                detected_cards = self.last_detection_results
        else:
            # 单线程模式
            if self.use_keyframe_extraction:
                # 使用关键帧提取
                is_keyframe, keyframe, reason = self.keyframe_extractor.extract_keyframe_adaptive(
                    frame, self.last_detection_results, current_time)
                
                if is_keyframe:
                    results = self.model(frame, verbose=False)
                    detected_cards = self.process_detection_results(results)
                    self.last_detection_results = detected_cards
                    self.last_detection_time = current_time
                    self.stats['keyframes_extracted'] += 1
                    self.stats['processed_frames'] += 1
                else:
                    detected_cards = self.last_detection_results
            else:
                # 每帧都检测
                results = self.model(frame, verbose=False)
                detected_cards = self.process_detection_results(results)
                self.last_detection_results = detected_cards
                self.last_detection_time = current_time
                self.stats['processed_frames'] += 1
        
        return detected_cards
    
    def draw_detection_results(self, frame, detected_cards):
        """
        在帧上绘制检测结果
        """
        for card in detected_cards:
            x1, y1, x2, y2 = card['bbox']
            suit = card['suit']
            
            # 绘制边界框
            color = self.suit_colors.get(suit, (0, 255, 0))
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            
            # 绘制标签
            label = f"{card['name']} {card['confidence']:.2f}"
            label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
            cv2.rectangle(frame, (x1, y1 - label_size[1] - 10), 
                        (x1 + label_size[0], y1), color, -1)
            cv2.putText(frame, label, (x1, y1 - 5), 
                      cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        return frame
    
    def draw_performance_info(self, frame, fps):
        """
        绘制性能信息
        """
        info_y = 30
        line_height = 25
        
        # FPS
        cv2.putText(frame, f"FPS: {fps:.1f}", (10, info_y), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        info_y += line_height
        
        # 处理统计
        processing_ratio = self.stats['processed_frames'] / max(1, self.stats['total_frames'])
        cv2.putText(frame, f"Processing: {processing_ratio:.1%}", (10, info_y), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        info_y += line_height
        
        # 关键帧统计（如果启用）
        if self.use_keyframe_extraction:
            keyframe_ratio = self.stats['keyframes_extracted'] / max(1, self.stats['total_frames'])
            cv2.putText(frame, f"Keyframes: {keyframe_ratio:.1%}", (10, info_y), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            info_y += line_height
        
        # 缓存命中率
        if self.stats['total_frames'] > 0:
            cache_hit_ratio = self.stats['cache_hits'] / self.stats['total_frames']
            cv2.putText(frame, f"Cache: {cache_hit_ratio:.1%}", (10, info_y), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        return frame
    
    def calculate_fps(self):
        """
        计算FPS
        """
        current_time = time.time()
        self.stats['fps_history'].append(current_time)
        
        if len(self.stats['fps_history']) > 1:
            time_diff = self.stats['fps_history'][-1] - self.stats['fps_history'][0]
            fps = (len(self.stats['fps_history']) - 1) / max(time_diff, 0.001)
        else:
            fps = 0
        
        return fps
    
    def process_video_stream(self, source=0, save_output=False, output_path="output.mp4"):
        """
        处理视频流
        """
        # 启动检测线程
        self.start_detection_thread()
        
        try:
            # 打开视频流
            cap = cv2.VideoCapture(source)
            
            if not cap.isOpened():
                print(f"错误: 无法打开视频源 {source}")
                return
            
            # 获取视频属性
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fps = int(cap.get(cv2.CAP_PROP_FPS)) or 30
            
            print(f"视频流信息: {width}x{height} @ {fps}fps")
            print(f"关键帧提取: {'启用' if self.use_keyframe_extraction else '禁用'}")
            print(f"多线程处理: {'启用' if self.enable_threading else '禁用'}")
            print(f"图像预处理: {'启用' if self.enable_preprocessing else '禁用'}")
            print(f"帧差检测: {'启用' if self.enable_frame_difference else '禁用'}")
            print(f"预处理预览: {'启用' if self.show_preprocessing_preview else '禁用'}")
            
            # 设置输出视频编写器
            out = None
            if save_output:
                fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
            
            # 设置预处理预览窗口
            if self.show_preprocessing_preview:
                self._setup_preprocessing_windows()
            
            print("\n开始高效实时扑克牌检测...")
            print("按键说明:")
            print("  'q' - 退出")
            print("  's' - 保存当前帧")
            print("  'r' - 重置统计")
            print("  't' - 切换多线程模式")
            print("  'k' - 切换关键帧提取")
            if PREPROCESSING_AVAILABLE:
                print("  'p' - 切换图像预处理")
                print("  'd' - 切换帧差检测")
                print("  'v' - 切换预处理预览")
            
            while True:
                ret, frame = cap.read()
                if not ret:
                    print("视频流结束或读取失败")
                    break
                
                current_time = time.time()
                self.stats['total_frames'] += 1
                
                # 预处理帧
                preprocessing_info = self.preprocess_frame(frame)
                processed_frame = preprocessing_info['preprocessed_frame']
                
                # 显示预处理预览
                if self.show_preprocessing_preview:
                    self._show_preprocessing_preview(frame, preprocessing_info)
                
                # 获取检测结果（使用预处理后的帧）
                detected_cards = self.get_detection_results(processed_frame, current_time)
                
                # 绘制检测结果（在原始帧上绘制，但使用预处理后的检测结果）
                display_frame = self.draw_detection_results(frame, detected_cards)
                
                # 计算并绘制性能信息
                fps = self.calculate_fps()
                frame = self.draw_performance_info(frame, fps)
                
                # 显示检测到的扑克牌列表
                if detected_cards:
                    y_offset = height - 150
                    cv2.putText(frame, "Detected Cards:", (10, y_offset), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
                    for i, card in enumerate(detected_cards[:4]):  # 最多显示4张牌
                        y_offset += 25
                        text = f"{card['name']} ({card['confidence']:.2f})"
                        cv2.putText(frame, text, (10, y_offset), 
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
                
                # 保存输出视频
                if save_output and out is not None:
                    out.write(display_frame)
                
                # 显示帧
                cv2.imshow('高效实时扑克牌检测', display_frame)
                
                # 处理按键
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
                elif key == ord('s'):
                    timestamp = int(time.time())
                    filename = f"frame_{timestamp}.jpg"
                    cv2.imwrite(filename, display_frame)
                    print(f"已保存帧: {filename}")
                elif key == ord('r'):
                    self.reset_statistics()
                    print("统计信息已重置")
                elif key == ord('t'):
                    self.toggle_threading()
                elif key == ord('k'):
                    self.toggle_keyframe_extraction()
                elif key == ord('p') and PREPROCESSING_AVAILABLE:
                    self.toggle_preprocessing()
                elif key == ord('d') and PREPROCESSING_AVAILABLE:
                    self.toggle_frame_difference()
                elif key == ord('v') and PREPROCESSING_AVAILABLE:
                    self.toggle_preprocessing_preview()
        
        except KeyboardInterrupt:
            print("\n检测被用户中断")
        
        finally:
            # 清理资源
            self.stop_detection_thread()
            cap.release()
            if out is not None:
                out.release()
            cv2.destroyAllWindows()
            
            # 打印最终统计
            self.print_final_statistics()
    
    def toggle_threading(self):
        """
        切换多线程模式
        """
        if self.enable_threading:
            self.stop_detection_thread()
            self.enable_threading = False
            print("多线程模式已禁用")
        else:
            self.enable_threading = True
            self.start_detection_thread()
            print("多线程模式已启用")
    
    def toggle_keyframe_extraction(self):
        """
        切换关键帧提取模式
        """
        self.use_keyframe_extraction = not self.use_keyframe_extraction
        if self.use_keyframe_extraction:
            if not hasattr(self, 'keyframe_extractor'):
                self.keyframe_extractor = AdaptiveKeyFrameExtractor()
            print("关键帧提取已启用")
        else:
            print("关键帧提取已禁用")
    
    def reset_statistics(self):
        """
        重置统计信息
        """
        self.stats = {
            'total_frames': 0,
            'processed_frames': 0,
            'keyframes_extracted': 0,
            'detections_made': 0,
            'cache_hits': 0,
            'start_time': time.time(),
            'fps_history': deque(maxlen=30),
            'frame_differences_computed': 0,
            'preprocessing_operations': 0
        }
        
        if self.use_keyframe_extraction and hasattr(self, 'keyframe_extractor'):
            self.keyframe_extractor.reset()
    
    def print_final_statistics(self):
        """
        打印最终统计信息
        """
        elapsed_time = time.time() - self.stats['start_time']
        
        print("\n=== 性能统计 ===")
        print(f"运行时间: {elapsed_time:.1f}秒")
        print(f"总帧数: {self.stats['total_frames']}")
        print(f"处理帧数: {self.stats['processed_frames']}")
        print(f"处理比例: {self.stats['processed_frames']/max(1, self.stats['total_frames']):.1%}")
        
        if self.use_keyframe_extraction:
            print(f"关键帧数: {self.stats['keyframes_extracted']}")
            print(f"关键帧比例: {self.stats['keyframes_extracted']/max(1, self.stats['total_frames']):.1%}")
        
        print(f"缓存命中: {self.stats['cache_hits']}")
        print(f"缓存命中率: {self.stats['cache_hits']/max(1, self.stats['total_frames']):.1%}")
        
        # 预处理统计
        if self.enable_preprocessing or self.enable_frame_difference:
            print("\n=== 预处理统计 ===")
            if self.enable_preprocessing:
                print(f"预处理操作数: {self.stats['preprocessing_operations']}")
            if self.enable_frame_difference:
                print(f"帧差计算数: {self.stats['frame_differences_computed']}")
                print(f"帧差计算率: {self.stats['frame_differences_computed']/max(1, self.stats['total_frames']):.1%}")
                print(f"帧间隔设置: {self.frame_difference_offset}")
                print(f"帧差方法: {self.frame_difference_method}")
                print(f"帧缓冲区大小: {self.frame_buffer_size}")
        
        if elapsed_time > 0:
            print(f"\n=== FPS统计 ===")
            print(f"平均FPS: {self.stats['total_frames']/elapsed_time:.1f}")
            print(f"处理FPS: {self.stats['processed_frames']/elapsed_time:.1f}")

def main():
    """
    主函数
    """
    parser = argparse.ArgumentParser(description='高效实时扑克牌检测器')
    parser.add_argument('--model', type=str, default='yolov8s_playing_cards.pt',
                       help='YOLO模型文件路径')
    parser.add_argument('--source', type=str, default='0',
                       help='视频源（摄像头索引或视频文件路径）')
    parser.add_argument('--confidence', type=float, default=0.5,
                       help='置信度阈值')
    parser.add_argument('--save', action='store_true',
                       help='保存输出视频')
    parser.add_argument('--output', type=str, default='output.mp4',
                       help='输出视频文件路径')
    parser.add_argument('--no-keyframe', action='store_true',
                       help='禁用关键帧提取')
    parser.add_argument('--no-threading', action='store_true',
                       help='禁用多线程处理')
    parser.add_argument('--enable-preprocessing', action='store_true',
                       help='启用图像预处理')
    parser.add_argument('--enable-frame-difference', action='store_true',
                       help='启用帧差检测')
    parser.add_argument('--show-preprocessing-preview', action='store_true',
                       help='显示预处理预览窗口')
    parser.add_argument('--frame-offset', type=int, default=1,
                       help='帧差检测的帧间隔（默认为1，即与前1帧比较）')
    parser.add_argument('--frame-method', type=str, default='absolute',
                       choices=['absolute', 'squared', 'normalized'],
                       help='帧差计算方法')
    parser.add_argument('--frame-buffer-size', type=int, default=10,
                       help='帧缓冲区大小（默认为10帧）')
    
    args = parser.parse_args()
    
    # 处理视频源参数
    source = args.source
    if source.isdigit():
        source = int(source)
    elif not os.path.exists(source):
        print(f"错误: 视频文件不存在: {source}")
        return
    
    # 检查模型文件
    if not os.path.exists(args.model):
        print(f"错误: 模型文件不存在: {args.model}")
        return
    
    # 创建检测器
    detector = EfficientCardsDetector(
        model_path=args.model,
        confidence_threshold=args.confidence,
        use_keyframe_extraction=not args.no_keyframe,
        enable_threading=not args.no_threading,
        enable_preprocessing=args.enable_preprocessing,
        enable_frame_difference=args.enable_frame_difference,
        show_preprocessing_preview=args.show_preprocessing_preview,
        frame_difference_offset=args.frame_offset,
        frame_difference_method=args.frame_method,
        frame_buffer_size=args.frame_buffer_size
    )
    
    # 开始检测
    detector.process_video_stream(source, args.save, args.output)

if __name__ == "__main__":
    main()