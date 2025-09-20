#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
实时视频流扑克牌检测系统
基于YOLOv8的扑克牌识别，支持从摄像头或视频文件获取实时视频流
"""

import cv2
import numpy as np
from ultralytics import YOLO
import time
import argparse
import os
from collections import defaultdict

class RealtimeCardsDetector:
    def __init__(self, model_path="yolov8s_playing_cards.pt", confidence_threshold=0.5):
        """
        初始化实时扑克牌检测器
        
        Args:
            model_path (str): YOLO模型文件路径
            confidence_threshold (float): 置信度阈值
        """
        self.model = YOLO(model_path)
        self.confidence_threshold = confidence_threshold
        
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
        
        # 花色颜色映射（用于显示）
        self.suit_colors = {
            'C': (0, 0, 0),      # 梅花 - 黑色
            'S': (0, 0, 0),      # 黑桃 - 黑色
            'H': (0, 0, 255),    # 红心 - 红色
            'D': (0, 0, 255)     # 方块 - 红色
        }
        
        # 统计信息
        self.detection_stats = defaultdict(int)
        self.frame_count = 0
        self.fps_counter = 0
        self.start_time = time.time()
    
    def extract_card_info(self, card_name):
        """
        从扑克牌名称中提取数字和花色
        
        Args:
            card_name (str): 扑克牌名称，如 'AC', '10H'
            
        Returns:
            tuple: (数字, 花色)
        """
        if len(card_name) == 2:
            return card_name[0], card_name[1]
        elif len(card_name) == 3:
            return card_name[:2], card_name[2]
        else:
            return card_name, ''
    
    def draw_detection_results(self, frame, results):
        """
        在帧上绘制检测结果
        
        Args:
            frame: 输入帧
            results: YOLO检测结果
            
        Returns:
            frame: 绘制了检测结果的帧
        """
        detected_cards = []
        
        for result in results:
            boxes = result.boxes
            if boxes is not None:
                for box in boxes:
                    # 获取边界框坐标
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    confidence = box.conf[0].cpu().numpy()
                    class_id = int(box.cls[0].cpu().numpy())
                    
                    # 过滤低置信度检测
                    if confidence < self.confidence_threshold:
                        continue
                    
                    # 获取扑克牌信息
                    card_name = self.card_classes.get(class_id, f"Unknown_{class_id}")
                    number, suit = self.extract_card_info(card_name)
                    
                    # 记录检测统计
                    self.detection_stats[card_name] += 1
                    detected_cards.append({
                        'name': card_name,
                        'number': number,
                        'suit': suit,
                        'confidence': confidence,
                        'bbox': (int(x1), int(y1), int(x2), int(y2))
                    })
                    
                    # 绘制边界框
                    color = self.suit_colors.get(suit, (0, 255, 0))
                    cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
                    
                    # 绘制标签
                    label = f"{card_name} {confidence:.2f}"
                    label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
                    cv2.rectangle(frame, (int(x1), int(y1) - label_size[1] - 10), 
                                (int(x1) + label_size[0], int(y1)), color, -1)
                    cv2.putText(frame, label, (int(x1), int(y1) - 5), 
                              cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        return frame, detected_cards
    
    def draw_statistics(self, frame):
        """
        在帧上绘制统计信息
        
        Args:
            frame: 输入帧
            
        Returns:
            frame: 绘制了统计信息的帧
        """
        # 计算FPS
        current_time = time.time()
        if current_time - self.start_time >= 1.0:
            fps = self.fps_counter / (current_time - self.start_time)
            self.fps_counter = 0
            self.start_time = current_time
        else:
            fps = 0
        
        # 绘制FPS
        cv2.putText(frame, f"FPS: {fps:.1f}", (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        
        # 绘制帧计数
        cv2.putText(frame, f"Frame: {self.frame_count}", (10, 70), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        
        return frame
    
    def process_video_stream(self, source=0, save_output=False, output_path="output.mp4"):
        """
        处理视频流
        
        Args:
            source: 视频源（0为摄像头，或视频文件路径）
            save_output (bool): 是否保存输出视频
            output_path (str): 输出视频路径
        """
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
        
        # 设置输出视频编写器
        out = None
        if save_output:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        print("开始实时扑克牌检测...")
        print("按 'q' 退出，按 's' 保存当前帧，按 'r' 重置统计")
        
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    print("视频流结束或读取失败")
                    break
                
                self.frame_count += 1
                self.fps_counter += 1
                
                # 进行检测
                results = self.model(frame, verbose=False)
                
                # 绘制检测结果
                frame, detected_cards = self.draw_detection_results(frame, results)
                
                # 绘制统计信息
                frame = self.draw_statistics(frame)
                
                # 显示当前检测到的扑克牌
                if detected_cards:
                    y_offset = 110
                    cv2.putText(frame, "Detected Cards:", (10, y_offset), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
                    for i, card in enumerate(detected_cards[:15]):  # 最多显示15张牌
                        y_offset += 30
                        text = f"{card['name']} ({card['confidence']:.2f})"
                        cv2.putText(frame, text, (10, y_offset), 
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
                
                # 保存输出视频
                if save_output and out is not None:
                    out.write(frame)
                
                # 显示帧
                cv2.imshow('实时扑克牌检测', frame)
                
                # 处理按键
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
                elif key == ord('s'):
                    # 保存当前帧
                    timestamp = int(time.time())
                    filename = f"frame_{timestamp}.jpg"
                    cv2.imwrite(filename, frame)
                    print(f"已保存帧: {filename}")
                elif key == ord('r'):
                    # 重置统计
                    self.detection_stats.clear()
                    self.frame_count = 0
                    print("统计信息已重置")
        
        except KeyboardInterrupt:
            print("\n检测被用户中断")
        
        finally:
            # 清理资源
            cap.release()
            if out is not None:
                out.release()
            cv2.destroyAllWindows()
            
            # 打印最终统计
            self.print_final_statistics()
    
    def print_final_statistics(self):
        """
        打印最终统计信息
        """
        print("\n=== 检测统计 ===")
        print(f"总帧数: {self.frame_count}")
        
        if self.detection_stats:
            print("\n检测到的扑克牌:")
            sorted_cards = sorted(self.detection_stats.items(), key=lambda x: x[1], reverse=True)
            for card, count in sorted_cards:
                number, suit = self.extract_card_info(card)
                print(f"  {card} ({number} of {suit}): {count} 次")
            
            # 按花色统计
            suit_stats = defaultdict(int)
            for card, count in self.detection_stats.items():
                _, suit = self.extract_card_info(card)
                suit_stats[suit] += count
            
            print("\n按花色统计:")
            suit_names = {'C': '梅花', 'D': '方块', 'H': '红心', 'S': '黑桃'}
            for suit, count in suit_stats.items():
                suit_name = suit_names.get(suit, suit)
                print(f"  {suit_name} ({suit}): {count} 次")
        else:
            print("未检测到任何扑克牌")

def main():
    parser = argparse.ArgumentParser(description='实时扑克牌检测系统')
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
    detector = RealtimeCardsDetector(args.model, args.confidence)
    
    # 开始检测
    detector.process_video_stream(source, args.save, args.output)

if __name__ == "__main__":
    main()