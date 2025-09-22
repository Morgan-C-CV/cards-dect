#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Canvas Render Demo - Playing Cards Detection with Pattern Display
"""

import cv2
import numpy as np
import time
import argparse
import os
import sys
from collections import defaultdict, Counter
from efficient_detector import EfficientCardsDetector
from playcardsdetect import CardPatternRecognizer, PlayCardsDetector
import math
from PIL import Image, ImageDraw, ImageFont
import pygame
import threading

class CanvasRenderer:
    """Canvas renderer for displaying pattern recognition results"""
    
    def __init__(self, width, height):
        self.width = width
        self.height = height
        self.canvas = np.zeros((height, width, 3), dtype=np.uint8)
        
        # Background brightness control
        self.background_brightness = 0.0
        
        # Animation parameters
        self.animation_duration = 1.85
        self.scale_up_duration = 0.3
        self.scale_down_duration = 0.05
        self.display_duration = 1.5
        
        # Animation state
        self.current_pattern = None
        self.current_positions = []
        self.animation_start_time = 0
        self.is_animating = False
        self.last_pattern_time = 0
        self.pattern_interval = 2.0
        
        # Video playback
        self.video_cap = None
        self.is_playing_video = False
        self.video_start_time = 0
        self.video_duration = 0
        self.video_path = "/Users/wangmorgan/MProject/Linux/cards/realtime-cards-detection/assets/explode1.mp4"
        self.audio_path = "/Users/wangmorgan/MProject/Linux/cards/realtime-cards-detection/assets/explode1.mp3"
        self.last_bomb_time = 0
        self.bomb_interval = 3.0
        
        # Audio playback
        self.audio_initialized = False
        self.is_playing_audio = False
        self.audio_thread = None
        self.init_audio()
        
    def init_audio(self):
        """Initialize audio system"""
        try:
            pygame.mixer.init(frequency=22050, size=-16, channels=2, buffer=512)
            self.audio_initialized = True
        except Exception as e:
            self.audio_initialized = False
    
    def play_audio(self, audio_path):
        """Play audio file"""
        if not self.audio_initialized:
            return
            
        def audio_worker():
            try:
                pygame.mixer.music.load(audio_path)
                pygame.mixer.music.play()
                self.is_playing_audio = True
                
                while pygame.mixer.music.get_busy():
                    time.sleep(0.1)
                    
                self.is_playing_audio = False
            except Exception as e:
                self.is_playing_audio = False
        
        if self.is_playing_audio:
            pygame.mixer.music.stop()
            
        self.audio_thread = threading.Thread(target=audio_worker)
        self.audio_thread.daemon = True
        self.audio_thread.start()
    
    def stop_audio(self):
        """Stop audio playback"""
        if self.audio_initialized and self.is_playing_audio:
            pygame.mixer.music.stop()
            self.is_playing_audio = False
    
    def adjust_brightness(self, delta):
        """Adjust background brightness"""
        self.background_brightness = max(0.0, min(1.0, self.background_brightness + delta))
        
    def start_pattern_animation(self, pattern_text, card_positions=None):
        """Start pattern animation"""
        current_time = time.time()
        
        if current_time - self.last_pattern_time >= self.pattern_interval:
            self.current_pattern = pattern_text
            self.current_positions = card_positions or []
            self.animation_start_time = current_time
            self.is_animating = True
            self.last_pattern_time = current_time
    
    def get_animation_scale(self, elapsed_time):
        """Calculate animation scale based on elapsed time"""
        if elapsed_time <= self.scale_up_duration:
            progress = elapsed_time / self.scale_up_duration
            return 0.1 + 0.9 * self.ease_out_back(progress)
        elif elapsed_time <= self.scale_up_duration + self.display_duration:
            return 1.0
        elif elapsed_time <= self.scale_up_duration + self.display_duration + self.scale_down_duration:
            progress = (elapsed_time - self.scale_up_duration - self.display_duration) / self.scale_down_duration
            return 1.0 - 0.05 * progress
        else:
            return 0.0
    
    def ease_out_back(self, t):
        """Easing function with back effect
        
        Args:
            t (float): 进度 (0-1)
            
        Returns:
            float: 缓动后的值
        """
        c1 = 1.70158
        c3 = c1 + 1
        return 1 + c3 * pow(t - 1, 3) + c1 * pow(t - 1, 2)
    
    def detect_bomb_pattern(self, pattern_result):
        """
        检测是否为炸弹牌型（四个相同牌）
        
        """
        if not pattern_result or not pattern_result.get('best_pattern'):
            return False
            
        best_pattern = pattern_result['best_pattern']
        pattern_type = best_pattern.get('type', '')
        
        return pattern_type == 'four_of_a_kind'
    
    def start_bomb_video(self):
        """Start bomb video playback"""
        current_time = time.time()
        
        if current_time - self.last_bomb_time < self.bomb_interval:
            return
            
        if os.path.exists(self.video_path):
            self.video_cap = cv2.VideoCapture(self.video_path)
            if self.video_cap.isOpened():
                fps = self.video_cap.get(cv2.CAP_PROP_FPS)
                frame_count = self.video_cap.get(cv2.CAP_PROP_FRAME_COUNT)
                self.video_duration = frame_count / fps if fps > 0 else 3.0
                
                self.is_playing_video = True
                self.video_start_time = current_time
                self.last_bomb_time = current_time
                
                self.play_audio(self.audio_path)

    
    def update_video_frame(self):
        """Update video frame to canvas center"""
        if not self.is_playing_video or not self.video_cap:
            return False
            
        current_time = time.time()
        elapsed_time = current_time - self.video_start_time
        
        if elapsed_time >= self.video_duration:
            self.stop_video()
            return False
            
        ret, frame = self.video_cap.read()
        if not ret:
            self.stop_video()
            return False
            
        video_height, video_width = frame.shape[:2]
        
        scale_w = self.width * 0.6 / video_width
        scale_h = self.height * 0.6 / video_height
        scale = min(scale_w, scale_h)
        
        new_width = int(video_width * scale)
        new_height = int(video_height * scale)
        
        resized_frame = cv2.resize(frame, (new_width, new_height))
        
        start_x = (self.width - new_width) // 2
        start_y = (self.height - new_height) // 2
        
        self.canvas[start_y:start_y + new_height, start_x:start_x + new_width] = resized_frame
        
        return True
    
    def stop_video(self):
        """Stop video playback"""
        if self.video_cap:
            self.video_cap.release()
            self.video_cap = None
        self.is_playing_video = False
        
        self.stop_audio()
    
    def update_canvas(self, pattern_result=None, detected_cards=None):
        """Update canvas content"""
        if self.detect_bomb_pattern(pattern_result) and not self.is_playing_video:
            self.start_bomb_video()
        
        if self.is_playing_video:
            brightness_value = int(255 * self.background_brightness)
            self.canvas.fill(brightness_value)
            
            video_updated = self.update_video_frame()
            if video_updated:
                return self.canvas
        
        brightness_value = int(255 * self.background_brightness)
        self.canvas.fill(brightness_value)
        
        card_positions = []
        if detected_cards:
            for card in detected_cards:
                if 'bbox' in card:
                    x1, y1, x2, y2 = card['bbox']
                    center_x = int((x1 + x2) / 2 * self.width / 1920)
                    center_y = int((y1 + y2) / 2 * self.height / 1080)
                    card_positions.append((center_x, center_y))
        
        if pattern_result and pattern_result.get('best_pattern'):
            best_pattern = pattern_result['best_pattern']
            pattern_text = best_pattern['description']
            
            if not self.is_animating:
                self.start_pattern_animation(pattern_text, card_positions)
        elif detected_cards and len(detected_cards) == 1 and not self.is_animating:
            card = detected_cards[0]
            card_text = f"{card['name']}"
            self.start_pattern_animation(card_text, card_positions)
        elif detected_cards and len(detected_cards) > 1 and not pattern_result and not self.is_animating:
            card_text = f"{len(detected_cards)} cards"
            self.start_pattern_animation(card_text, card_positions)
        
        if self.is_animating and self.current_pattern:
            current_time = time.time()
            elapsed_time = current_time - self.animation_start_time
            
            if elapsed_time <= self.animation_duration:
                scale = self.get_animation_scale(elapsed_time)
                
                if scale > 0:
                    self.draw_pattern_text(self.current_pattern, scale, self.current_positions)
            else:
                self.is_animating = False
                self.current_pattern = None
                self.current_positions = []
        
        # 绘制背景网格（可选）
        # self.draw_background_grid()  # 已禁用格线显示
        
        return self.canvas
    
    def draw_background_grid(self):
        """
        绘制背景网格
        """
        grid_size = 50
        color = (20, 20, 20)
        
        # 绘制垂直线
        for x in range(0, self.width, grid_size):
            cv2.line(self.canvas, (x, 0), (x, self.height), color, 1)
        
        # 绘制水平线
        for y in range(0, self.height, grid_size):
            cv2.line(self.canvas, (0, y), (self.width, y), color, 1)
    
    def draw_chinese_text(self, img, text, position, font_size=32, text_color=(0, 255, 255), shadow_color=(0, 0, 0)):
        """
        在OpenCV图像上绘制中文文字
        Args:
            img: OpenCV图像
            text: 要绘制的文字
            position: 文字位置 (x, y)
            font_size: 字体大小
            text_color: 文字颜色 (B, G, R)
            shadow_color: 阴影颜色 (B, G, R)
        Returns:
            绘制后的图像
        """
        if not isinstance(img, np.ndarray):
            return img
            
        # 转换为PIL图像格式
        img_pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(img_pil)
        
        # 尝试加载中文字体，如果失败则使用默认字体
        try:
            # 指定的中文字体路径
            font_paths = [
                # "/Users/wangmorgan/MProject/Linux/cards/realtime-cards-detection/xnxs.ttc",
                # macOS系统字体路径
                "/System/Library/Fonts/STHeiti Light.ttc",
                "/System/Library/Fonts/PingFang.ttc",
                "/System/Library/Fonts/Hiragino Sans GB.ttc",
                # Windows系统字体路径
                "C:/Windows/Fonts/simsun.ttc",
                "C:/Windows/Fonts/msyh.ttc",
                # Linux系统字体路径
                "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
                "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
            ]
            
            font = None
            for font_path in font_paths:
                if os.path.exists(font_path):
                    try:
                        font = ImageFont.truetype(font_path, font_size)
                        break
                    except:
                        continue
            
            if font is None:
                font = ImageFont.load_default()
                
        except Exception as e:
            font = ImageFont.load_default()
        
        # 转换颜色格式 (BGR -> RGB)
        text_color_rgb = (text_color[2], text_color[1], text_color[0])
        shadow_color_rgb = (shadow_color[2], shadow_color[1], shadow_color[0])
        
        # 绘制阴影
        shadow_offset = max(1, font_size // 16)
        draw.text((position[0] + shadow_offset, position[1] + shadow_offset), 
                 text, font=font, fill=shadow_color_rgb)
        
        # 绘制主文字
        draw.text(position, text, font=font, fill=text_color_rgb)
        
        # 转换回OpenCV格式
        return cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)
    
    def draw_pattern_text(self, text, scale, card_positions=None):
        """
        绘制牌型文本（支持中文）
        
        Args:
            text (str): 要绘制的文本
            scale (float): 缩放比例
            card_positions (list): 牌的位置列表
        """
        # 计算字体大小
        base_font_size = 96
        font_size = max(16, int(base_font_size * scale))
        
        # 使用PIL获取文本尺寸（近似计算）
        estimated_char_width = font_size * 0.6  # 中文字符宽度约为字体大小的0.6倍
        estimated_text_width = int(len(text) * estimated_char_width)
        estimated_text_height = int(font_size * 1.2)
        
        # 确定文字显示位置
        if card_positions and len(card_positions) > 0:
            # 计算所有牌的中心位置
            avg_x = sum(pos[0] for pos in card_positions) // len(card_positions)
            avg_y = sum(pos[1] for pos in card_positions) // len(card_positions)
            
            # 在牌的上方显示文字
            text_x = avg_x - estimated_text_width // 2
            text_y = max(estimated_text_height + 20, avg_y - 50)  # 在牌上方50像素处显示
            
            # 确保文字不超出画布边界
            text_x = max(10, min(text_x, self.width - estimated_text_width - 10))
            text_y = max(estimated_text_height + 10, min(text_y, self.height - 10))
        else:
            # 如果没有牌位置信息，使用画布中心
            center_x = self.width // 2
            center_y = self.height // 2
            text_x = center_x - estimated_text_width // 2
            text_y = center_y + estimated_text_height // 2
        
        # 绘制半透明背景（可选）
        if scale > 0.5:
            padding = int(10 * scale)
            bg_x1 = text_x - padding
            bg_y1 = text_y - estimated_text_height - padding
            bg_x2 = text_x + estimated_text_width + padding
            bg_y2 = text_y + padding
            
            # 创建更透明的深灰色背景，减少视觉干扰
            overlay = self.canvas.copy()
            cv2.rectangle(overlay, (bg_x1, bg_y1), (bg_x2, bg_y2), (40, 40, 40), -1)
            cv2.addWeighted(overlay, 0.01, self.canvas, 0.99, 0, self.canvas)
        
        # 使用中文字体绘制文本
        self.canvas = self.draw_chinese_text(
            self.canvas, text, (text_x, text_y), 
            font_size=font_size, 
            text_color=(0, 255, 255),  # 青色
            shadow_color=(0, 0, 0)     # 黑色阴影
        )

class CanvasPlayCardsDetector(PlayCardsDetector):
    """
    扩展的牌型检测器，支持画布渲染
    """
    
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.canvas_renderer = None
        
    def initialize_canvas(self, width, height):
        """
        初始化画布渲染器
        
        Args:
            width (int): 画布宽度
            height (int): 画布高度
        """
        self.canvas_renderer = CanvasRenderer(width, height)
    
    def run_detection_with_canvas(self, source=0):
        """
        运行检测程序（带画布显示）
        
        Args:
            source: 视频源（0为摄像头，或视频文件路径）
        """
        # 初始化视频捕获
        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            print(f"错误：无法打开视频源 {source}")
            return
        
        # 获取视频信息
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        # 初始化画布
        self.initialize_canvas(width, height)
        
        print(f"视频流信息: {width}x{height} @ {fps}fps")
        print(f"关键帧提取: {'启用' if self.use_keyframe_extraction else '禁用'}")
        print(f"多线程处理: {'启用' if self.enable_threading else '禁用'}")
        print(f"图像预处理: {'启用' if self.enable_preprocessing else '禁用'}")
        print(f"帧差检测: {'启用' if self.enable_frame_difference else '禁用'}")
        print(f"预处理预览: {'启用' if self.show_preprocessing_preview else '禁用'}")
        print(f"牌型识别: {'启用' if self.show_patterns else '禁用'}")
        print(f"画布渲染: 启用")
        print("\n按键控制:")
        print("  q: 退出程序")
        print("  k: 切换关键帧提取")
        print("  t: 切换多线程处理")
        print("  p: 切换图像预处理")
        print("  d: 切换帧差检测")
        print("  v: 切换预处理预览")
        print("  r: 切换牌型识别显示")
        print("  s: 显示统计信息")
        print("  w: 背景变亮")
        print("  x: 背景变暗")
        
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    print("警告：无法读取帧")
                    break
                
                # 检测和识别
                detected_cards, pattern_result, preprocessing_info = self.detect_and_recognize(frame)
                
                # 绘制检测结果
                display_frame = frame.copy()
                
                if detected_cards:
                    display_frame = self.draw_detection_results(display_frame, detected_cards)
                
                # 绘制牌型信息
                if self.show_patterns and pattern_result:
                    display_frame = self.draw_pattern_info(display_frame, pattern_result)
                    display_frame = self.draw_pattern_highlights(display_frame, pattern_result)
                
                # 绘制预处理预览
                if self.show_preprocessing_preview and preprocessing_info:
                    self._show_preprocessing_preview(display_frame, preprocessing_info)
                
                # 更新画布
                canvas = self.canvas_renderer.update_canvas(pattern_result, detected_cards)
                
                # 显示窗口
                cv2.imshow('Playing Cards Detection', display_frame)
                cv2.imshow('Pattern Canvas', canvas)
                
                # 处理按键
                key = cv2.waitKey(1) & 0xFF
                
                if key == ord('q'):
                    break
                elif key == ord('k'):
                    self.toggle_keyframe_extraction()
                elif key == ord('t'):
                    self.toggle_threading()
                elif key == ord('p'):
                    self.toggle_preprocessing()
                elif key == ord('d'):
                    self.toggle_frame_difference()
                elif key == ord('v'):
                    self.toggle_preprocessing_preview()
                elif key == ord('r'):
                    self.toggle_pattern_display()
                elif key == ord('s'):
                    self.print_final_statistics()
                elif key == ord('w'):  # w键：背景变亮
                    self.canvas_renderer.adjust_brightness(0.1)
                    print(f"背景亮度: {self.canvas_renderer.background_brightness:.1f}")
                elif key == ord('x'):  # x键：背景变暗
                    self.canvas_renderer.adjust_brightness(-0.1)
                    print(f"背景亮度: {self.canvas_renderer.background_brightness:.1f}")
        
        except KeyboardInterrupt:
            print("\n程序被用户中断")
        
        finally:
            # 清理资源
            cap.release()
            cv2.destroyAllWindows()
            
            # 清理视频资源
            if self.canvas_renderer:
                self.canvas_renderer.stop_video()
            
            # 打印最终统计信息
            self.print_final_statistics()

def main():
    """
    主函数
    """
    parser = argparse.ArgumentParser(description='Playing Cards Detection with Canvas Render')
    parser.add_argument('--source', type=str, default='0', 
                       help='Video source (0 for camera, or video file path)')
    parser.add_argument('--model', type=str, default='yolov8s_playing_cards.pt',
                       help='Path to YOLOv8 model file')
    parser.add_argument('--conf', type=float, default=0.5,
                       help='Confidence threshold')
    parser.add_argument('--enable-keyframe', action='store_true',
                       help='Enable keyframe extraction')
    parser.add_argument('--enable-threading', action='store_true',
                       help='Enable multi-threading')
    parser.add_argument('--enable-preprocessing', action='store_true',
                       help='Enable image preprocessing')
    parser.add_argument('--enable-frame-difference', action='store_true',
                       help='Enable frame difference detection')
    parser.add_argument('--show-preprocessing-preview', action='store_true',
                       help='Show preprocessing preview')
    
    args = parser.parse_args()
    
    # 处理视频源参数
    source = args.source
    if source.isdigit():
        source = int(source)
    
    # 检查模型文件
    if not os.path.exists(args.model):
        print(f"错误：找不到模型文件 {args.model}")
        return
    
    # 创建检测器
    detector = CanvasPlayCardsDetector(
        model_path=args.model,
        confidence_threshold=args.conf,
        use_keyframe_extraction=args.enable_keyframe,
        enable_threading=args.enable_threading,
        enable_preprocessing=args.enable_preprocessing,
        enable_frame_difference=args.enable_frame_difference,
        show_preprocessing_preview=args.show_preprocessing_preview
    )
    
    # 运行检测
    detector.run_detection_with_canvas(source)

if __name__ == '__main__':
    main()