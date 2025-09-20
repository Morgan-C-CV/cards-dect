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
from collections import defaultdict, deque
import threading
import queue

from keyframe_extractor import AdaptiveKeyFrameExtractor

class EfficientCardsDetector:
    def __init__(self, 
                 model_path="yolov8s_playing_cards.pt", 
                 confidence_threshold=0.5,
                 use_keyframe_extraction=True,
                 enable_threading=True):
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
        
        # 关键帧提取器
        if self.use_keyframe_extraction:
            self.keyframe_extractor = AdaptiveKeyFrameExtractor(
                similarity_threshold=0.85,
                min_interval=0.2,
                max_interval=1.5,
                motion_threshold=800
            )
        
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
            44: 'KC', 45: 'KD', 46: '46H', 47: 'KS',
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
        
        # 统计信息
        self.stats = {
            'total_frames': 0,
            'processed_frames': 0,
            'keyframes_extracted': 0,
            'detections_made': 0,
            'cache_hits': 0,
            'start_time': time.time(),
            'fps_history': deque(maxlen=30)
        }
    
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
            
            # 设置输出视频编写器
            out = None
            if save_output:
                fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
            
            print("\n开始高效实时扑克牌检测...")
            print("按键说明:")
            print("  'q' - 退出")
            print("  's' - 保存当前帧")
            print("  'r' - 重置统计")
            print("  't' - 切换多线程模式")
            print("  'k' - 切换关键帧提取")
            
            while True:
                ret, frame = cap.read()
                if not ret:
                    print("视频流结束或读取失败")
                    break
                
                current_time = time.time()
                self.stats['total_frames'] += 1
                
                # 获取检测结果
                detected_cards = self.get_detection_results(frame, current_time)
                
                # 绘制检测结果
                frame = self.draw_detection_results(frame, detected_cards)
                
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
                    out.write(frame)
                
                # 显示帧
                cv2.imshow('高效实时扑克牌检测', frame)
                
                # 处理按键
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
                elif key == ord('s'):
                    timestamp = int(time.time())
                    filename = f"frame_{timestamp}.jpg"
                    cv2.imwrite(filename, frame)
                    print(f"已保存帧: {filename}")
                elif key == ord('r'):
                    self.reset_statistics()
                    print("统计信息已重置")
                elif key == ord('t'):
                    self.toggle_threading()
                elif key == ord('k'):
                    self.toggle_keyframe_extraction()
        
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
            'fps_history': deque(maxlen=30)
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
        
        if elapsed_time > 0:
            print(f"平均FPS: {self.stats['total_frames']/elapsed_time:.1f}")
            print(f"处理FPS: {self.stats['processed_frames']/elapsed_time:.1f}")

def main():
    parser = argparse.ArgumentParser(description='高效实时扑克牌检测系统')
    parser.add_argument('--source', type=str, default='0', 
                       help='视频源 (0为摄像头, 或视频文件路径)')
    parser.add_argument('--model', type=str, default='yolov8s_playing_cards.pt',
                       help='YOLO模型文件路径')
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
        enable_threading=not args.no_threading
    )
    
    # 开始检测
    detector.process_video_stream(source, args.save, args.output)

if __name__ == "__main__":
    main()