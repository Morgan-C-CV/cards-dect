#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
关键帧提取模块
从视频流中智能提取关键帧，减少计算负载并提高检测效率
"""

import cv2
import numpy as np
from collections import deque
import time

class KeyFrameExtractor:
    def __init__(self, 
                 similarity_threshold=0.85,
                 min_interval=0.5,
                 max_interval=2.0,
                 motion_threshold=1000,
                 buffer_size=5):
        """
        初始化关键帧提取器
        
        Args:
            similarity_threshold (float): 帧相似度阈值，超过此值认为帧相似
            min_interval (float): 最小提取间隔（秒）
            max_interval (float): 最大提取间隔（秒）
            motion_threshold (float): 运动检测阈值
            buffer_size (int): 帧缓冲区大小
        """
        self.similarity_threshold = similarity_threshold
        self.min_interval = min_interval
        self.max_interval = max_interval
        self.motion_threshold = motion_threshold
        self.buffer_size = buffer_size
        
        # 状态变量
        self.last_keyframe = None
        self.last_keyframe_time = 0
        self.frame_buffer = deque(maxlen=buffer_size)
        self.background_subtractor = cv2.createBackgroundSubtractorMOG2(
            detectShadows=True, varThreshold=50)
        
        # 统计信息
        self.total_frames = 0
        self.keyframes_extracted = 0
        self.start_time = time.time()
    
    def calculate_frame_similarity(self, frame1, frame2):
        """
        计算两帧之间的相似度
        
        Args:
            frame1, frame2: 输入帧
            
        Returns:
            float: 相似度值 (0-1)
        """
        if frame1 is None or frame2 is None:
            return 0.0
        
        # 转换为灰度图
        gray1 = cv2.cvtColor(frame1, cv2.COLOR_BGR2GRAY)
        gray2 = cv2.cvtColor(frame2, cv2.COLOR_BGR2GRAY)
        
        # 调整大小以加速计算
        h, w = gray1.shape
        if h > 240 or w > 320:
            scale = min(240/h, 320/w)
            new_h, new_w = int(h*scale), int(w*scale)
            gray1 = cv2.resize(gray1, (new_w, new_h))
            gray2 = cv2.resize(gray2, (new_w, new_h))
        
        # 计算结构相似性
        # 使用直方图比较
        hist1 = cv2.calcHist([gray1], [0], None, [256], [0, 256])
        hist2 = cv2.calcHist([gray2], [0], None, [256], [0, 256])
        
        # 归一化直方图
        cv2.normalize(hist1, hist1, 0, 1, cv2.NORM_MINMAX)
        cv2.normalize(hist2, hist2, 0, 1, cv2.NORM_MINMAX)
        
        # 计算相关性
        correlation = cv2.compareHist(hist1, hist2, cv2.HISTCMP_CORREL)
        
        # 计算像素差异
        diff = cv2.absdiff(gray1, gray2)
        pixel_diff = np.mean(diff) / 255.0
        
        # 综合相似度
        similarity = correlation * (1 - pixel_diff * 0.5)
        
        return max(0.0, min(1.0, similarity))
    
    def detect_motion(self, frame):
        """
        检测帧中的运动
        
        Args:
            frame: 输入帧
            
        Returns:
            float: 运动强度
        """
        # 应用背景减除
        fg_mask = self.background_subtractor.apply(frame)
        
        # 计算前景像素数量
        motion_pixels = cv2.countNonZero(fg_mask)
        
        return motion_pixels
    
    def calculate_frame_quality(self, frame):
        """
        计算帧的质量分数
        
        Args:
            frame: 输入帧
            
        Returns:
            float: 质量分数
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # 计算拉普拉斯方差（清晰度）
        laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
        
        # 计算对比度
        contrast = gray.std()
        
        # 计算亮度分布
        hist = cv2.calcHist([gray], [0], None, [256], [0, 256])
        hist_norm = hist.ravel() / hist.sum()
        entropy = -np.sum(hist_norm * np.log2(hist_norm + 1e-7))
        
        # 综合质量分数
        quality = (laplacian_var / 1000.0 + contrast / 100.0 + entropy / 10.0) / 3.0
        
        return min(1.0, quality)
    
    def should_extract_keyframe(self, frame, current_time):
        """
        判断是否应该提取当前帧作为关键帧
        
        Args:
            frame: 当前帧
            current_time: 当前时间戳
            
        Returns:
            tuple: (是否提取, 原因)
        """
        self.total_frames += 1
        
        # 如果是第一帧，直接提取
        if self.last_keyframe is None:
            return True, "首帧"
        
        # 检查时间间隔
        time_since_last = current_time - self.last_keyframe_time
        
        # 如果超过最大间隔，强制提取
        if time_since_last >= self.max_interval:
            return True, f"超过最大间隔({self.max_interval}s)"
        
        # 如果未达到最小间隔，不提取
        if time_since_last < self.min_interval:
            return False, f"未达到最小间隔({self.min_interval}s)"
        
        # 计算与上一关键帧的相似度
        similarity = self.calculate_frame_similarity(frame, self.last_keyframe)
        
        # 如果相似度低于阈值，提取关键帧
        if similarity < self.similarity_threshold:
            return True, f"相似度低({similarity:.3f} < {self.similarity_threshold})"
        
        # 检测运动
        motion = self.detect_motion(frame)
        if motion > self.motion_threshold:
            return True, f"检测到运动({motion} > {self.motion_threshold})"
        
        # 将帧添加到缓冲区
        frame_quality = self.calculate_frame_quality(frame)
        self.frame_buffer.append((frame.copy(), frame_quality, current_time))
        
        # 如果缓冲区满了，选择质量最好的帧
        if len(self.frame_buffer) >= self.buffer_size:
            best_frame, best_quality, best_time = max(self.frame_buffer, key=lambda x: x[1])
            self.frame_buffer.clear()
            
            # 检查最佳帧是否值得提取
            best_similarity = self.calculate_frame_similarity(best_frame, self.last_keyframe)
            if best_similarity < self.similarity_threshold:
                # 更新当前帧为最佳帧
                frame[:] = best_frame
                return True, f"缓冲区最佳帧(质量:{best_quality:.3f})"
        
        return False, f"相似度高({similarity:.3f} >= {self.similarity_threshold})"
    
    def extract_keyframe(self, frame, current_time=None):
        """
        提取关键帧
        
        Args:
            frame: 当前帧
            current_time: 当前时间戳
            
        Returns:
            tuple: (是否为关键帧, 关键帧, 提取原因)
        """
        if current_time is None:
            current_time = time.time()
        
        is_keyframe, reason = self.should_extract_keyframe(frame, current_time)
        
        if is_keyframe:
            self.last_keyframe = frame.copy()
            self.last_keyframe_time = current_time
            self.keyframes_extracted += 1
            return True, frame, reason
        
        return False, None, reason
    
    def get_statistics(self):
        """
        获取提取统计信息
        
        Returns:
            dict: 统计信息
        """
        elapsed_time = time.time() - self.start_time
        
        return {
            'total_frames': self.total_frames,
            'keyframes_extracted': self.keyframes_extracted,
            'extraction_ratio': self.keyframes_extracted / max(1, self.total_frames),
            'fps_reduction': 1 - (self.keyframes_extracted / max(1, self.total_frames)),
            'elapsed_time': elapsed_time,
            'avg_fps': self.total_frames / max(1, elapsed_time),
            'keyframe_fps': self.keyframes_extracted / max(1, elapsed_time)
        }
    
    def reset(self):
        """
        重置提取器状态
        """
        self.last_keyframe = None
        self.last_keyframe_time = 0
        self.frame_buffer.clear()
        self.background_subtractor = cv2.createBackgroundSubtractorMOG2(
            detectShadows=True, varThreshold=50)
        self.total_frames = 0
        self.keyframes_extracted = 0
        self.start_time = time.time()

class AdaptiveKeyFrameExtractor(KeyFrameExtractor):
    """
    自适应关键帧提取器
    根据检测结果动态调整提取策略
    """
    
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.detection_history = deque(maxlen=10)
        self.adaptive_threshold = 0.85
        self.min_adaptive_threshold = 0.7
        self.max_adaptive_threshold = 0.95
    
    def update_strategy(self, detection_results):
        """
        根据检测结果更新提取策略
        
        Args:
            detection_results: 检测结果列表
        """
        self.detection_history.append(len(detection_results))
        
        if len(self.detection_history) >= 5:
            # 计算最近的平均检测数量
            avg_detections = sum(self.detection_history) / len(self.detection_history)
            
            # 如果检测到很多目标，降低相似度阈值以提取更多关键帧
            if avg_detections > 3:
                self.similarity_threshold = max(
                    self.min_adaptive_threshold,
                    self.similarity_threshold - 0.02
                )
            # 如果检测目标很少，提高相似度阈值以减少关键帧
            elif avg_detections < 1:
                self.similarity_threshold = min(
                    self.max_adaptive_threshold,
                    self.similarity_threshold + 0.02
                )
    
    def extract_keyframe_adaptive(self, frame, detection_results=None, current_time=None):
        """
        自适应关键帧提取
        
        Args:
            frame: 当前帧
            detection_results: 检测结果
            current_time: 当前时间戳
            
        Returns:
            tuple: (是否为关键帧, 关键帧, 提取原因)
        """
        if detection_results is not None:
            self.update_strategy(detection_results)
        
        return self.extract_keyframe(frame, current_time)