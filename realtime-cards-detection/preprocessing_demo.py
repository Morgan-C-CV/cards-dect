#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
预处理演示程序
展示帧差检测和图像预处理功能，支持实时预览
"""

import cv2
import numpy as np
import argparse
import time
import sys
import os
from typing import Optional, Tuple, Dict, Any

# 添加预处理模块路径
sys.path.append(os.path.join(os.path.dirname(__file__), 'preprocessing'))

from preprocessing.frame_difference_detector import FrameDifferenceDetector
from preprocessing.image_preprocessor import ImagePreprocessor, FilterType, EnhancementType

class PreprocessingDemo:
    """
    预处理演示类
    
    功能：
    - 实时视频流处理
    - 帧差检测
    - 图像预处理
    - 多窗口预览
    - 性能监控
    """
    
    def __init__(self, 
                 video_source: int = 0,
                 frame_buffer_size: int = 5,
                 difference_method: str = 'absolute',
                 enable_preprocessing: bool = True):
        """
        初始化演示程序
        
        Args:
            video_source: 视频源（摄像头索引或视频文件路径）
            frame_buffer_size: 帧缓冲区大小
            difference_method: 差异检测方法
            enable_preprocessing: 是否启用预处理
        """
        self.video_source = video_source
        self.frame_buffer_size = frame_buffer_size
        self.enable_preprocessing = enable_preprocessing
        
        # 初始化组件
        self.frame_detector = FrameDifferenceDetector(
            frame_buffer_size=frame_buffer_size
        )
        self.difference_method = difference_method
        
        self.preprocessor = ImagePreprocessor()
        
        # 视频捕获对象
        self.cap = None
        
        # 预处理管道
        self.preprocessing_pipeline = self._create_preprocessing_pipeline()
        
        # 统计信息
        self.stats = {
            'frame_count': 0,
            'fps': 0,
            'processing_time': 0,
            'difference_pixels': 0,
            'difference_percentage': 0
        }
        
        # 窗口名称
        self.windows = {
            'original': 'Original Frame',
            'preprocessed': 'Preprocessed Frame',
            'difference': 'Frame Difference',
            'result': 'Final Result'
        }
        
        # 显示设置
        self.display_size = (640, 480)
        self.show_stats = True
        
    def _create_preprocessing_pipeline(self) -> callable:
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
    
    def initialize_video_capture(self) -> bool:
        """
        初始化视频捕获
        
        Returns:
            是否成功初始化
        """
        try:
            if isinstance(self.video_source, str):
                # 视频文件
                self.cap = cv2.VideoCapture(self.video_source)
            else:
                # 摄像头
                self.cap = cv2.VideoCapture(self.video_source)
            
            if not self.cap.isOpened():
                print(f"错误: 无法打开视频源 {self.video_source}")
                return False
            
            # 设置摄像头参数
            if isinstance(self.video_source, int):
                self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
                self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
                self.cap.set(cv2.CAP_PROP_FPS, 30)
            
            print(f"视频源初始化成功: {self.video_source}")
            return True
            
        except Exception as e:
            print(f"视频捕获初始化失败: {e}")
            return False
    
    def setup_windows(self) -> None:
        """
        设置显示窗口
        """
        for window_name in self.windows.values():
            cv2.namedWindow(window_name, cv2.WINDOW_AUTOSIZE)
        
        # 排列窗口位置
        positions = [
            (100, 100),   # 原始帧
            (750, 100),   # 预处理帧
            (100, 600),   # 帧差
            (750, 600)    # 最终结果
        ]
        
        for i, (window_name, pos) in enumerate(zip(self.windows.values(), positions)):
            cv2.moveWindow(window_name, pos[0], pos[1])
    
    def process_frame(self, frame: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        处理单帧
        
        Args:
            frame: 输入帧
            
        Returns:
            (预处理帧, 差异掩码, 最终结果)
        """
        start_time = time.time()
        
        # 预处理
        if self.enable_preprocessing:
            preprocessed_frame = self.preprocessing_pipeline(frame)
        else:
            preprocessed_frame = frame.copy()
        
        # 添加帧到缓冲区
        self.frame_detector.add_frame(preprocessed_frame)
        
        # 帧差检测
        if self.frame_detector.is_ready():
            diff_result = self.frame_detector.get_frame_difference(
                frame_offset=3, method=self.difference_method
            )
            if diff_result:
                difference_mask, _, diff_stats = diff_result
            else:
                difference_mask = np.zeros(preprocessed_frame.shape[:2], dtype=np.uint8)
                diff_stats = {'difference_pixels': 0, 'difference_percentage': 0}
        else:
            difference_mask = np.zeros(preprocessed_frame.shape[:2], dtype=np.uint8)
            diff_stats = {'difference_pixels': 0, 'difference_percentage': 0}
        
        # 创建最终结果
        final_result = self._create_final_result(frame, difference_mask)
        
        # 更新统计信息
        processing_time = time.time() - start_time
        self._update_stats(processing_time, diff_stats)
        
        return preprocessed_frame, difference_mask, final_result
    
    def _create_final_result(self, 
                            original_frame: np.ndarray, 
                            difference_mask: np.ndarray) -> np.ndarray:
        """
        创建最终结果图像
        
        Args:
            original_frame: 原始帧
            difference_mask: 差异掩码
            
        Returns:
            最终结果图像
        """
        # 将掩码转换为3通道
        if len(difference_mask.shape) == 2:
            mask_3ch = cv2.cvtColor(difference_mask, cv2.COLOR_GRAY2BGR)
        else:
            mask_3ch = difference_mask
        
        # 创建彩色差异显示
        colored_diff = np.zeros_like(original_frame)
        colored_diff[:, :, 2] = difference_mask  # 红色通道显示差异
        
        # 混合原始图像和差异
        alpha = 0.7
        result = cv2.addWeighted(original_frame, alpha, colored_diff, 1-alpha, 0)
        
        # 添加差异轮廓
        contours, _ = cv2.findContours(difference_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(result, contours, -1, (0, 255, 0), 2)
        
        return result
    
    def _update_stats(self, processing_time: float, diff_stats: Dict[str, Any]) -> None:
        """
        更新统计信息
        """
        self.stats['frame_count'] += 1
        self.stats['processing_time'] = processing_time
        
        # 计算FPS
        if hasattr(self, '_last_time'):
            time_diff = time.time() - self._last_time
            if time_diff > 0:
                self.stats['fps'] = 1.0 / time_diff
        self._last_time = time.time()
        
        # 更新差异统计
        if diff_stats:
            self.stats['difference_pixels'] = diff_stats.get('difference_pixels', 0)
            self.stats['difference_percentage'] = diff_stats.get('difference_percentage', 0)
    
    def draw_stats_overlay(self, image: np.ndarray) -> np.ndarray:
        """
        在图像上绘制统计信息
        
        Args:
            image: 输入图像
            
        Returns:
            带统计信息的图像
        """
        if not self.show_stats:
            return image
        
        result = image.copy()
        
        # 统计信息文本
        stats_text = [
            f"Frame: {self.stats['frame_count']}",
            f"FPS: {self.stats['fps']:.1f}",
            f"Process Time: {self.stats['processing_time']*1000:.1f}ms",
            f"Diff Pixels: {self.stats['difference_pixels']}",
            f"Diff %: {self.stats['difference_percentage']:.2f}%"
        ]
        
        # 绘制背景
        overlay = result.copy()
        cv2.rectangle(overlay, (10, 10), (300, 150), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.7, result, 0.3, 0, result)
        
        # 绘制文本
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.5
        color = (255, 255, 255)
        thickness = 1
        
        for i, text in enumerate(stats_text):
            y = 30 + i * 25
            cv2.putText(result, text, (15, y), font, font_scale, color, thickness)
        
        return result
    
    def resize_for_display(self, image: np.ndarray) -> np.ndarray:
        """
        调整图像大小以适应显示
        
        Args:
            image: 输入图像
            
        Returns:
            调整大小后的图像
        """
        return cv2.resize(image, self.display_size)
    
    def run_demo(self, duration: Optional[float] = None) -> None:
        """
        运行演示
        
        Args:
            duration: 运行时长（秒），None表示无限运行
        """
        if not self.initialize_video_capture():
            return
        
        self.setup_windows()
        
        print("预处理演示开始...")
        print("按键说明:")
        print("  'q' - 退出")
        print("  's' - 切换统计信息显示")
        print("  'p' - 切换预处理开关")
        print("  'r' - 重置统计信息")
        
        start_time = time.time()
        
        try:
            while True:
                # 检查运行时长
                if duration and (time.time() - start_time) > duration:
                    print(f"演示时长 {duration} 秒已到，自动退出")
                    break
                
                # 读取帧
                ret, frame = self.cap.read()
                if not ret:
                    print("无法读取帧，退出")
                    break
                
                # 处理帧
                preprocessed_frame, difference_mask, final_result = self.process_frame(frame)
                
                # 准备显示图像
                original_display = self.resize_for_display(frame)
                preprocessed_display = self.resize_for_display(preprocessed_frame)
                
                # 差异掩码显示（转换为彩色）
                if len(difference_mask.shape) == 2:
                    diff_display = cv2.cvtColor(difference_mask, cv2.COLOR_GRAY2BGR)
                else:
                    diff_display = difference_mask
                diff_display = self.resize_for_display(diff_display)
                
                final_display = self.resize_for_display(final_result)
                
                # 添加统计信息
                original_display = self.draw_stats_overlay(original_display)
                
                # 显示图像
                cv2.imshow(self.windows['original'], original_display)
                cv2.imshow(self.windows['preprocessed'], preprocessed_display)
                cv2.imshow(self.windows['difference'], diff_display)
                cv2.imshow(self.windows['result'], final_display)
                
                # 处理按键
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    print("用户退出")
                    break
                elif key == ord('s'):
                    self.show_stats = not self.show_stats
                    print(f"统计信息显示: {'开启' if self.show_stats else '关闭'}")
                elif key == ord('p'):
                    self.enable_preprocessing = not self.enable_preprocessing
                    print(f"预处理: {'开启' if self.enable_preprocessing else '关闭'}")
                elif key == ord('r'):
                    self.reset_stats()
                    print("统计信息已重置")
                
        except KeyboardInterrupt:
            print("\n用户中断")
        
        except Exception as e:
            print(f"演示过程中发生错误: {e}")
        
        finally:
            self.cleanup()
    
    def reset_stats(self) -> None:
        """
        重置统计信息
        """
        self.stats = {
            'frame_count': 0,
            'fps': 0,
            'processing_time': 0,
            'difference_pixels': 0,
            'difference_percentage': 0
        }
        self.frame_detector.reset()
        self.preprocessor.reset_statistics()
    
    def cleanup(self) -> None:
        """
        清理资源
        """
        if self.cap:
            self.cap.release()
        cv2.destroyAllWindows()
        
        # 打印最终统计信息
        print("\n=== 演示统计信息 ===")
        print(f"总帧数: {self.stats['frame_count']}")
        print(f"平均FPS: {self.stats['fps']:.1f}")
        print(f"最后处理时间: {self.stats['processing_time']*1000:.1f}ms")
        
        # 打印组件统计信息
        detector_stats = self.frame_detector.get_statistics()
        preprocessor_stats = self.preprocessor.get_statistics()
        
        print("\n=== 帧差检测统计 ===")
        for key, value in detector_stats.items():
            print(f"{key}: {value}")
        
        print("\n=== 预处理统计 ===")
        for key, value in preprocessor_stats.items():
            print(f"{key}: {value}")

def main():
    """
    主函数
    """
    parser = argparse.ArgumentParser(description='预处理演示程序')
    parser.add_argument('--source', type=str, default='0', 
                       help='视频源（摄像头索引或视频文件路径）')
    parser.add_argument('--buffer-size', type=int, default=5,
                       help='帧缓冲区大小')
    parser.add_argument('--method', type=str, default='absolute',
                       choices=['absolute', 'background_subtraction', 'optical_flow'],
                       help='差异检测方法')
    parser.add_argument('--no-preprocessing', action='store_true',
                       help='禁用预处理')
    parser.add_argument('--duration', type=float, default=None,
                       help='运行时长（秒）')
    
    args = parser.parse_args()
    
    # 处理视频源参数
    try:
        video_source = int(args.source)
    except ValueError:
        video_source = args.source
    
    # 创建演示对象
    demo = PreprocessingDemo(
        video_source=video_source,
        frame_buffer_size=args.buffer_size,
        difference_method=args.method,
        enable_preprocessing=not args.no_preprocessing
    )
    
    # 运行演示
    demo.run_demo(duration=args.duration)

if __name__ == '__main__':
    main()