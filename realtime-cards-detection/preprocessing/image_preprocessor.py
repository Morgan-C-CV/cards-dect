#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
图像预处理工具类
提供可复用的图像预处理功能，包括滤波、增强、变换等
"""

import cv2
import numpy as np
from typing import Tuple, Optional, List, Dict, Any
from enum import Enum
import time

class FilterType(Enum):
    """滤波器类型枚举"""
    GAUSSIAN = "gaussian"
    BILATERAL = "bilateral"
    MEDIAN = "median"
    MORPHOLOGY_OPEN = "morph_open"
    MORPHOLOGY_CLOSE = "morph_close"
    MORPHOLOGY_GRADIENT = "morph_gradient"

class EnhancementType(Enum):
    """图像增强类型枚举"""
    HISTOGRAM_EQUALIZATION = "hist_eq"
    CLAHE = "clahe"
    GAMMA_CORRECTION = "gamma"
    CONTRAST_BRIGHTNESS = "contrast_brightness"
    SHARPENING = "sharpening"

class ImagePreprocessor:
    """
    图像预处理工具类
    
    功能：
    - 图像滤波和降噪
    - 图像增强和对比度调整
    - 几何变换
    - 颜色空间转换
    - 预处理管道
    """
    
    def __init__(self):
        """
        初始化图像预处理器
        """
        # 预定义的滤波核
        self.kernels = {
            'sharpen': np.array([[-1, -1, -1], [-1, 9, -1], [-1, -1, -1]]),
            'edge_detect': np.array([[-1, -1, -1], [-1, 8, -1], [-1, -1, -1]]),
            'emboss': np.array([[-2, -1, 0], [-1, 1, 1], [0, 1, 2]])
        }
        
        # CLAHE对象
        self.clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        
        # 统计信息
        self.stats = {
            'operations_count': 0,
            'processing_times': [],
            'last_operation': None
        }
    
    def apply_filter(self, 
                    image: np.ndarray, 
                    filter_type: FilterType, 
                    **kwargs) -> np.ndarray:
        """
        应用滤波器
        
        Args:
            image: 输入图像
            filter_type: 滤波器类型
            **kwargs: 滤波器参数
            
        Returns:
            滤波后的图像
        """
        start_time = time.time()
        
        if filter_type == FilterType.GAUSSIAN:
            kernel_size = kwargs.get('kernel_size', (5, 5))
            sigma = kwargs.get('sigma', 0)
            result = cv2.GaussianBlur(image, kernel_size, sigma)
            
        elif filter_type == FilterType.BILATERAL:
            d = kwargs.get('d', 9)
            sigma_color = kwargs.get('sigma_color', 75)
            sigma_space = kwargs.get('sigma_space', 75)
            result = cv2.bilateralFilter(image, d, sigma_color, sigma_space)
            
        elif filter_type == FilterType.MEDIAN:
            kernel_size = kwargs.get('kernel_size', 5)
            result = cv2.medianBlur(image, kernel_size)
            
        elif filter_type == FilterType.MORPHOLOGY_OPEN:
            kernel_size = kwargs.get('kernel_size', 5)
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
            result = cv2.morphologyEx(image, cv2.MORPH_OPEN, kernel)
            
        elif filter_type == FilterType.MORPHOLOGY_CLOSE:
            kernel_size = kwargs.get('kernel_size', 5)
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
            result = cv2.morphologyEx(image, cv2.MORPH_CLOSE, kernel)
            
        elif filter_type == FilterType.MORPHOLOGY_GRADIENT:
            kernel_size = kwargs.get('kernel_size', 5)
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
            result = cv2.morphologyEx(image, cv2.MORPH_GRADIENT, kernel)
            
        else:
            raise ValueError(f"未知的滤波器类型: {filter_type}")
        
        self._update_stats('filter', time.time() - start_time)
        return result
    
    def apply_enhancement(self, 
                         image: np.ndarray, 
                         enhancement_type: EnhancementType, 
                         **kwargs) -> np.ndarray:
        """
        应用图像增强
        
        Args:
            image: 输入图像
            enhancement_type: 增强类型
            **kwargs: 增强参数
            
        Returns:
            增强后的图像
        """
        start_time = time.time()
        
        if enhancement_type == EnhancementType.HISTOGRAM_EQUALIZATION:
            if len(image.shape) == 3:
                # 彩色图像，转换到YUV空间进行直方图均衡化
                yuv = cv2.cvtColor(image, cv2.COLOR_BGR2YUV)
                yuv[:, :, 0] = cv2.equalizeHist(yuv[:, :, 0])
                result = cv2.cvtColor(yuv, cv2.COLOR_YUV2BGR)
            else:
                # 灰度图像
                result = cv2.equalizeHist(image)
                
        elif enhancement_type == EnhancementType.CLAHE:
            if len(image.shape) == 3:
                # 彩色图像
                lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
                lab[:, :, 0] = self.clahe.apply(lab[:, :, 0])
                result = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
            else:
                # 灰度图像
                result = self.clahe.apply(image)
                
        elif enhancement_type == EnhancementType.GAMMA_CORRECTION:
            gamma = kwargs.get('gamma', 1.0)
            inv_gamma = 1.0 / gamma
            table = np.array([((i / 255.0) ** inv_gamma) * 255 for i in np.arange(0, 256)]).astype("uint8")
            result = cv2.LUT(image, table)
            
        elif enhancement_type == EnhancementType.CONTRAST_BRIGHTNESS:
            alpha = kwargs.get('alpha', 1.0)  # 对比度
            beta = kwargs.get('beta', 0)      # 亮度
            result = cv2.convertScaleAbs(image, alpha=alpha, beta=beta)
            
        elif enhancement_type == EnhancementType.SHARPENING:
            kernel = kwargs.get('kernel', self.kernels['sharpen'])
            result = cv2.filter2D(image, -1, kernel)
            
        else:
            raise ValueError(f"未知的增强类型: {enhancement_type}")
        
        self._update_stats('enhancement', time.time() - start_time)
        return result
    
    def convert_colorspace(self, 
                          image: np.ndarray, 
                          conversion: int) -> np.ndarray:
        """
        颜色空间转换
        
        Args:
            image: 输入图像
            conversion: OpenCV颜色转换代码
            
        Returns:
            转换后的图像
        """
        start_time = time.time()
        result = cv2.cvtColor(image, conversion)
        self._update_stats('colorspace', time.time() - start_time)
        return result
    
    def resize_image(self, 
                    image: np.ndarray, 
                    size: Tuple[int, int], 
                    interpolation: int = cv2.INTER_LINEAR) -> np.ndarray:
        """
        调整图像大小
        
        Args:
            image: 输入图像
            size: 目标大小 (width, height)
            interpolation: 插值方法
            
        Returns:
            调整大小后的图像
        """
        start_time = time.time()
        result = cv2.resize(image, size, interpolation=interpolation)
        self._update_stats('resize', time.time() - start_time)
        return result
    
    def rotate_image(self, 
                    image: np.ndarray, 
                    angle: float, 
                    center: Optional[Tuple[int, int]] = None, 
                    scale: float = 1.0) -> np.ndarray:
        """
        旋转图像
        
        Args:
            image: 输入图像
            angle: 旋转角度（度）
            center: 旋转中心，None表示图像中心
            scale: 缩放因子
            
        Returns:
            旋转后的图像
        """
        start_time = time.time()
        
        h, w = image.shape[:2]
        if center is None:
            center = (w // 2, h // 2)
        
        rotation_matrix = cv2.getRotationMatrix2D(center, angle, scale)
        result = cv2.warpAffine(image, rotation_matrix, (w, h))
        
        self._update_stats('rotate', time.time() - start_time)
        return result
    
    def apply_custom_kernel(self, 
                           image: np.ndarray, 
                           kernel: np.ndarray) -> np.ndarray:
        """
        应用自定义卷积核
        
        Args:
            image: 输入图像
            kernel: 卷积核
            
        Returns:
            卷积后的图像
        """
        start_time = time.time()
        result = cv2.filter2D(image, -1, kernel)
        self._update_stats('custom_kernel', time.time() - start_time)
        return result
    
    def create_preprocessing_pipeline(self, operations: List[Dict[str, Any]]) -> callable:
        """
        创建预处理管道
        
        Args:
            operations: 操作列表，每个操作是包含'type'和参数的字典
            
        Returns:
            预处理函数
        """
        def pipeline(image: np.ndarray) -> np.ndarray:
            result = image.copy()
            
            for op in operations:
                op_type = op['type']
                params = {k: v for k, v in op.items() if k != 'type'}
                
                if op_type == 'filter':
                    filter_type = FilterType(params.pop('filter_type'))
                    result = self.apply_filter(result, filter_type, **params)
                    
                elif op_type == 'enhancement':
                    enhancement_type = EnhancementType(params.pop('enhancement_type'))
                    result = self.apply_enhancement(result, enhancement_type, **params)
                    
                elif op_type == 'colorspace':
                    conversion = params['conversion']
                    result = self.convert_colorspace(result, conversion)
                    
                elif op_type == 'resize':
                    size = params['size']
                    interpolation = params.get('interpolation', cv2.INTER_LINEAR)
                    result = self.resize_image(result, size, interpolation)
                    
                elif op_type == 'rotate':
                    angle = params['angle']
                    center = params.get('center', None)
                    scale = params.get('scale', 1.0)
                    result = self.rotate_image(result, angle, center, scale)
                    
                elif op_type == 'custom_kernel':
                    kernel = params['kernel']
                    result = self.apply_custom_kernel(result, kernel)
                    
                else:
                    raise ValueError(f"未知的操作类型: {op_type}")
            
            return result
        
        return pipeline
    
    def extract_roi(self, 
                   image: np.ndarray, 
                   roi: Tuple[int, int, int, int]) -> np.ndarray:
        """
        提取感兴趣区域
        
        Args:
            image: 输入图像
            roi: 感兴趣区域 (x, y, width, height)
            
        Returns:
            ROI图像
        """
        x, y, w, h = roi
        return image[y:y+h, x:x+w]
    
    def normalize_image(self, 
                       image: np.ndarray, 
                       method: str = 'minmax') -> np.ndarray:
        """
        图像归一化
        
        Args:
            image: 输入图像
            method: 归一化方法 ('minmax', 'zscore')
            
        Returns:
            归一化后的图像
        """
        start_time = time.time()
        
        if method == 'minmax':
            result = cv2.normalize(image, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
        elif method == 'zscore':
            mean = np.mean(image)
            std = np.std(image)
            result = ((image - mean) / std * 50 + 128).astype(np.uint8)
            result = np.clip(result, 0, 255)
        else:
            raise ValueError(f"未知的归一化方法: {method}")
        
        self._update_stats('normalize', time.time() - start_time)
        return result
    
    def create_mask(self, 
                   image: np.ndarray, 
                   lower_bound: Tuple[int, int, int], 
                   upper_bound: Tuple[int, int, int], 
                   colorspace: str = 'BGR') -> np.ndarray:
        """
        创建颜色掩码
        
        Args:
            image: 输入图像
            lower_bound: 下界
            upper_bound: 上界
            colorspace: 颜色空间
            
        Returns:
            二值掩码
        """
        start_time = time.time()
        
        if colorspace == 'HSV':
            image_converted = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        elif colorspace == 'LAB':
            image_converted = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        else:
            image_converted = image
        
        mask = cv2.inRange(image_converted, lower_bound, upper_bound)
        
        self._update_stats('mask', time.time() - start_time)
        return mask
    
    def _update_stats(self, operation: str, processing_time: float) -> None:
        """
        更新统计信息
        """
        self.stats['operations_count'] += 1
        self.stats['processing_times'].append(processing_time)
        self.stats['last_operation'] = operation
    
    def get_statistics(self) -> Dict[str, Any]:
        """
        获取统计信息
        """
        if self.stats['processing_times']:
            avg_time = np.mean(self.stats['processing_times'])
            total_time = np.sum(self.stats['processing_times'])
        else:
            avg_time = 0
            total_time = 0
        
        return {
            'operations_count': self.stats['operations_count'],
            'average_processing_time': avg_time,
            'total_processing_time': total_time,
            'last_operation': self.stats['last_operation']
        }
    
    def reset_statistics(self) -> None:
        """
        重置统计信息
        """
        self.stats = {
            'operations_count': 0,
            'processing_times': [],
            'last_operation': None
        }

# 预定义的预处理管道
PREDEFINED_PIPELINES = {
    'noise_reduction': [
        {'type': 'filter', 'filter_type': 'gaussian', 'kernel_size': (3, 3)},
        {'type': 'filter', 'filter_type': 'bilateral', 'd': 9, 'sigma_color': 75, 'sigma_space': 75}
    ],
    
    'enhancement': [
        {'type': 'enhancement', 'enhancement_type': 'clahe'},
        {'type': 'enhancement', 'enhancement_type': 'sharpening'}
    ],
    
    'edge_detection_prep': [
        {'type': 'filter', 'filter_type': 'gaussian', 'kernel_size': (5, 5)},
        {'type': 'colorspace', 'conversion': cv2.COLOR_BGR2GRAY}
    ],
    
    'motion_detection_prep': [
        {'type': 'filter', 'filter_type': 'gaussian', 'kernel_size': (5, 5)},
        {'type': 'colorspace', 'conversion': cv2.COLOR_BGR2GRAY},
        {'type': 'enhancement', 'enhancement_type': 'clahe'}
    ]
}