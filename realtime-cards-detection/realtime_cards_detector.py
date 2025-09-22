#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Real-time playing cards detection system
Based on YOLOv8 for playing card recognition, supports real-time video stream from camera or video file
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
        """Initialize real-time cards detector"""
        self.model = YOLO(model_path)
        self.confidence_threshold = confidence_threshold
        
        # Playing card class mapping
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
        
        # Suit color mapping for display
        self.suit_colors = {
            'C': (0, 0, 0),      # Clubs - Black
            'S': (0, 0, 0),      # Spades - Black
            'H': (0, 0, 255),    # Hearts - Red
            'D': (0, 0, 255)     # Diamonds - Red
        }
        
        # 统计信息
        self.detection_stats = defaultdict(int)
        self.frame_count = 0
        self.fps_counter = 0
        self.start_time = time.time()
    
    def extract_card_info(self, card_name):
        """Extract number and suit from card name"""
        if len(card_name) == 2:
            return card_name[0], card_name[1]
        elif len(card_name) == 3:
            return card_name[:2], card_name[2]
        else:
            return card_name, ''
    
    def draw_detection_results(self, frame, results):
        """Draw detection results on frame"""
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
                    
                    # Record detection statistics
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
        """Draw statistics on frame"""
        current_time = time.time()
        if current_time - self.start_time >= 1.0:
            fps = self.fps_counter / (current_time - self.start_time)
            self.fps_counter = 0
            self.start_time = current_time
        else:
            fps = 0
        
        cv2.putText(frame, f"FPS: {fps:.1f}", (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        
        cv2.putText(frame, f"Frame: {self.frame_count}", (10, 70), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        
        return frame
    
    def process_video_stream(self, source=0, save_output=False, output_path="output.mp4"):
        """Process video stream"""
        cap = cv2.VideoCapture(source)
        
        if not cap.isOpened():
            print(f"Error: Cannot open video source {source}")
            return
        
        # Get video properties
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
                    print("Video stream ended or failed to read")
                    break
                
                self.frame_count += 1
                self.fps_counter += 1
                
                results = self.model(frame, verbose=False)
                
                frame, detected_cards = self.draw_detection_results(frame, results)
                
                frame = self.draw_statistics(frame)
                
                if detected_cards:
                    y_offset = 110
                    cv2.putText(frame, "Detected Cards:", (10, y_offset), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
                    for i, card in enumerate(detected_cards[:15]):
                        y_offset += 30
                        text = f"{card['name']} ({card['confidence']:.2f})"
                        cv2.putText(frame, text, (10, y_offset), 
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
                
                if save_output and out is not None:
                    out.write(frame)
                
                cv2.imshow('Real-time Cards Detection', frame)
                
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
                elif key == ord('s'):
                    timestamp = int(time.time())
                    filename = f"frame_{timestamp}.jpg"
                    cv2.imwrite(filename, frame)
                    print(f"Frame saved: {filename}")
                elif key == ord('r'):
                    self.detection_stats.clear()
                    self.frame_count = 0
                    print("Statistics reset")
        
        except KeyboardInterrupt:
            print("\nDetection interrupted by user")
        
        finally:
            # 清理资源
            cap.release()
            if out is not None:
                out.release()
            cv2.destroyAllWindows()
            
            self.print_final_statistics()
    
    def print_final_statistics(self):
        """Print final statistics"""
        print("\n=== Detection Statistics ===")
        print(f"Total frames: {self.frame_count}")
        
        if self.detection_stats:
            print("\nDetected cards:")
            sorted_cards = sorted(self.detection_stats.items(), key=lambda x: x[1], reverse=True)
            for card, count in sorted_cards:
                number, suit = self.extract_card_info(card)
                print(f"  {card} ({number} of {suit}): {count} times")
            
            suit_stats = defaultdict(int)
            for card, count in self.detection_stats.items():
                _, suit = self.extract_card_info(card)
                suit_stats[suit] += count
            
            print("\nBy suit:")
            suit_names = {'C': 'Clubs', 'D': 'Diamonds', 'H': 'Hearts', 'S': 'Spades'}
            for suit, count in suit_stats.items():
                suit_name = suit_names.get(suit, suit)
                print(f"  {suit_name} ({suit}): {count} times")
        else:
            print("No cards detected")

def main():
    parser = argparse.ArgumentParser(description='Real-time playing cards detection system')
    parser.add_argument('--source', type=str, default='0', 
                       help='Video source (0 for camera, or video file path)')
    parser.add_argument('--model', type=str, default='yolov8s_playing_cards.pt',
                       help='YOLO model file path')
    parser.add_argument('--confidence', type=float, default=0.5,
                       help='Confidence threshold')
    parser.add_argument('--save', action='store_true',
                       help='Save output video')
    parser.add_argument('--output', type=str, default='output.mp4',
                       help='Output video file path')
    
    args = parser.parse_args()
    
    source = args.source
    if source.isdigit():
        source = int(source)
    elif not os.path.exists(source):
        print(f"Error: Video source does not exist: {source}")
        return
    
    if not os.path.exists(args.model):
        print(f"Error: Model file does not exist: {args.model}")
        return
    
    detector = RealtimeCardsDetector(args.model, args.confidence)
    
    detector.process_video_stream(source, args.save, args.output)

if __name__ == "__main__":
    main()