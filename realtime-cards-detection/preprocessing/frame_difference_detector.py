#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
帧差检测器
实现当前帧与历史帧的差异检测，用于监测场景变化
"""

import cv2
import numpy as np
from collections import deque
from typing import Optional, Tuple, List
import time

class FrameDifferenceDetector:
    """
    帧差检测器类
    
    功能：
    - 维护帧历史缓冲区
    - 计算当前帧与第N帧前的差异
    - 提供多种差异检测算法
    - 支持噪声过滤和形态学处理
    """
    
    def __init__(self, 
                 frame_buffer_size: int = 5,
                 difference_threshold: int = 30,
                 min_contour_area: int = 100,
                 gaussian_blur_kernel: Tuple[int, int] = (5, 5),
                 morphology_kernel_size: int = 3):
        """
        初始化帧差检测器
        
        Args:
            frame_buffer_size: 帧缓冲区大小
            difference_threshold: 差异阈值
            min_contour_area: 最小轮廓面积
            gaussian_blur_kernel: 高斯模糊核大小
            morphology_kernel_size: 形态学操作核大小
        """
        self.frame_buffer_size = frame_buffer_size
        self.difference_threshold = difference_threshold
        self.min_contour_area = min_contour_area
        self.gaussian_blur_kernel = gaussian_blur_kernel
        self.morphology_kernel_size = morphology_kernel_size
        
        # 帧缓冲区
        self.frame_buffer = deque(maxlen=frame_buffer_size)
        self.gray_buffer = deque(maxlen=frame_buffer_size)
        
        # 形态学操作核
        self.morph_kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, 
            (morphology_kernel_size, morphology_kernel_size)
        )
        
        # 统计信息
        self.stats = {
            'total_frames': 0,
            'differences_detected': 0,
            'processing_times': deque(maxlen=100)
        }
    
    def add_frame(self, frame: np.ndarray) -> None:
        """
        添加新帧到缓冲区
        
        Args:
            frame: 输入帧 (BGR格式)
        """
        # 转换为灰度图
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # 高斯模糊降噪
        gray_blurred = cv2.GaussianBlur(gray, self.gaussian_blur_kernel, 0)
        
        # 添加到缓冲区
        self.frame_buffer.append(frame.copy())
        self.gray_buffer.append(gray_blurred)
        
        self.stats['total_frames'] += 1
    
    def get_frame_difference(self, 
                           frame_offset: int = 3,
                           method: str = 'absolute') -> Optional[Tuple[np.ndarray, np.ndarray, dict]]:
        """
        获取当前帧与指定偏移帧的差异
        
        Args:
            frame_offset: 帧偏移量（当前帧与第N帧前比较）
            method: 差异计算方法 ('absolute', 'background_subtraction', 'optical_flow')
            
        Returns:
            tuple: (差异掩码, 差异可视化图像, 统计信息) 或 None
        """
        start_time = time.time()
        
        # 检查缓冲区是否有足够的帧
        if len(self.gray_buffer) <= frame_offset:
            return None
        
        current_frame = self.gray_buffer[-1]
        reference_frame = self.gray_buffer[-(frame_offset + 1)]
        
        # 根据方法计算差异
        if method == 'absolute':
            diff_mask, diff_visual = self._absolute_difference(current_frame, reference_frame)
        elif method == 'background_subtraction':
            diff_mask, diff_visual = self._background_subtraction(current_frame, reference_frame)
        elif method == 'optical_flow':
            diff_mask, diff_visual = self._optical_flow_difference(current_frame, reference_frame)
        else:
            raise ValueError(f"未知的差异检测方法: {method}")
        
        # 计算统计信息
        processing_time = time.time() - start_time
        self.stats['processing_times'].append(processing_time)
        
        # 检测是否有显著差异
        diff_pixels = np.sum(diff_mask > 0)
        total_pixels = diff_mask.shape[0] * diff_mask.shape[1]
        diff_ratio = diff_pixels / total_pixels
        
        if diff_ratio > 0.01:  # 如果差异像素超过1%
            self.stats['differences_detected'] += 1
        
        stats_info = {
            'processing_time': processing_time,
            'diff_pixels': diff_pixels,
            'total_pixels': total_pixels,
            'diff_ratio': diff_ratio,
            'frame_offset': frame_offset,
            'method': method
        }
        
        return diff_mask, diff_visual, stats_info
    
    def _absolute_difference(self, current: np.ndarray, reference: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        绝对差异法
        """
        # 计算绝对差异
        diff = cv2.absdiff(current, reference)
        
        # 应用阈值
        _, diff_mask = cv2.threshold(diff, self.difference_threshold, 255, cv2.THRESH_BINARY)
        
        # 形态学操作去除噪声
        diff_mask = cv2.morphologyEx(diff_mask, cv2.MORPH_OPEN, self.morph_kernel)
        diff_mask = cv2.morphologyEx(diff_mask, cv2.MORPH_CLOSE, self.morph_kernel)
        
        # 创建可视化图像
        diff_visual = cv2.applyColorMap(diff, cv2.COLORMAP_JET)
        
        return diff_mask, diff_visual
    
    def _background_subtraction(self, current: np.ndarray, reference: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        背景减除法
        """
        # 使用参考帧作为背景
        diff = cv2.absdiff(current, reference)
        
        # 自适应阈值
        diff_mask = cv2.adaptiveThreshold(
            diff, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2
        )
        
        # 形态学操作
        diff_mask = cv2.morphologyEx(diff_mask, cv2.MORPH_OPEN, self.morph_kernel)
        
        # 创建可视化图像
        diff_visual = cv2.applyColorMap(diff, cv2.COLORMAP_HOT)
        
        return diff_mask, diff_visual
    
    def _optical_flow_difference(self, current: np.ndarray, reference: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        光流法检测运动
        """
        # 计算稠密光流
        flow = cv2.calcOpticalFlowPyrLK(
            reference, current, None, None,
            winSize=(15, 15),
            maxLevel=2,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03)
        )
        
        # 计算光流幅度
        if flow[0] is not None:
            magnitude = np.sqrt(flow[0][:, :, 0]**2 + flow[0][:, :, 1]**2)
            
            # 归一化到0-255
            magnitude_norm = cv2.normalize(magnitude, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
            
            # 应用阈值
            _, diff_mask = cv2.threshold(magnitude_norm, 30, 255, cv2.THRESH_BINARY)
            
            # 创建可视化图像
            diff_visual = cv2.applyColorMap(magnitude_norm, cv2.COLORMAP_RAINBOW)
        else:
            # 如果光流计算失败，回退到绝对差异法
            return self._absolute_difference(current, reference)
        
        return diff_mask, diff_visual
    
    def get_difference_contours(self, diff_mask: np.ndarray) -> List[np.ndarray]:
        """
        获取差异区域的轮廓
        
        Args:
            diff_mask: 差异掩码
            
        Returns:
            轮廓列表
        """
        contours, _ = cv2.findContours(diff_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        # 过滤小轮廓
        filtered_contours = []
        for contour in contours:
            if cv2.contourArea(contour) >= self.min_contour_area:
                filtered_contours.append(contour)
        
        return filtered_contours
    
    def apply_difference_mask(self, 
                            original_frame: np.ndarray, 
                            diff_mask: np.ndarray,
                            keep_different: bool = True) -> np.ndarray:
        """
        应用差异掩码到原始帧
        
        Args:
            original_frame: 原始帧
            diff_mask: 差异掩码
            keep_different: True保留不同部分，False保留相同部分
            
        Returns:
            处理后的帧
        """
        result = original_frame.copy()
        
        if keep_different:
            # 保留不同的部分，相同部分设为黑色
            mask_3d = cv2.cvtColor(diff_mask, cv2.COLOR_GRAY2BGR)
            result = cv2.bitwise_and(result, mask_3d)
        else:
            # 保留相同的部分，不同部分设为黑色
            mask_inv = cv2.bitwise_not(diff_mask)
            mask_3d = cv2.cvtColor(mask_inv, cv2.COLOR_GRAY2BGR)
            result = cv2.bitwise_and(result, mask_3d)
        
        return result
    
    def get_statistics(self) -> dict:
        """
        获取统计信息
        """
        avg_processing_time = np.mean(self.stats['processing_times']) if self.stats['processing_times'] else 0
        
        return {
            'total_frames': self.stats['total_frames'],
            'differences_detected': self.stats['differences_detected'],
            'detection_rate': self.stats['differences_detected'] / max(1, self.stats['total_frames']),
            'avg_processing_time': avg_processing_time,
            'buffer_size': len(self.frame_buffer),
            'max_buffer_size': self.frame_buffer_size
        }
    
    def reset(self) -> None:
        """
        重置检测器状态
        """
        self.frame_buffer.clear()
        self.gray_buffer.clear()
        self.stats = {
            'total_frames': 0,
            'differences_detected': 0,
            'processing_times': deque(maxlen=100)
        }
    
    def is_ready(self, frame_offset: int = 3) -> bool:
        """
        检查是否有足够的帧进行差异检测
        
        Args:
            frame_offset: 需要的帧偏移量
            
        Returns:
            是否准备就绪
        """
        return len(self.frame_buffer) > frame_offset