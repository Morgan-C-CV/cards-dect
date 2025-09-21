#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
视频预览测试程序
用于测试explod.mp4视频文件的播放功能
"""

import cv2
import numpy as np
import os
import time

def test_video_playback():
    """
    测试视频播放功能
    """
    video_path = "assets/explod.mp4"
    
    print(f"测试视频文件: {video_path}")
    
    # 检查文件是否存在
    if not os.path.exists(video_path):
        print(f"错误: 视频文件不存在 - {video_path}")
        return False
    
    print(f"视频文件存在，大小: {os.path.getsize(video_path)} 字节")
    
    # 打开视频文件
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        print("错误: 无法打开视频文件")
        return False
    
    # 获取视频信息
    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    duration = frame_count / fps if fps > 0 else 0
    
    print(f"视频信息:")
    print(f"  分辨率: {width}x{height}")
    print(f"  帧率: {fps:.2f} FPS")
    print(f"  总帧数: {frame_count}")
    print(f"  时长: {duration:.2f} 秒")
    
    # 创建画布
    canvas_width, canvas_height = 800, 600
    canvas = np.zeros((canvas_height, canvas_width, 3), dtype=np.uint8)
    
    print("\n开始播放视频，按 'q' 退出...")
    
    frame_index = 0
    start_time = time.time()
    
    while True:
        ret, frame = cap.read()
        
        if not ret:
            print(f"视频播放完毕，共播放 {frame_index} 帧")
            break
        
        frame_index += 1
        current_time = time.time()
        elapsed_time = current_time - start_time
        
        print(f"帧 {frame_index}: {frame.shape}, 已播放时间: {elapsed_time:.2f}秒")
        
        # 调整视频帧大小并居中显示
        scale_w = canvas_width * 0.8 / width
        scale_h = canvas_height * 0.8 / height
        scale = min(scale_w, scale_h)
        
        new_width = int(width * scale)
        new_height = int(height * scale)
        
        # 调整视频帧大小
        resized_frame = cv2.resize(frame, (new_width, new_height))
        
        # 清空画布
        canvas.fill(50)  # 深灰色背景
        
        # 计算居中位置
        start_x = (canvas_width - new_width) // 2
        start_y = (canvas_height - new_height) // 2
        
        # 将视频帧叠加到画布上
        canvas[start_y:start_y + new_height, start_x:start_x + new_width] = resized_frame
        
        # 添加文字信息
        info_text = f"Frame: {frame_index}/{int(frame_count)} Time: {elapsed_time:.1f}s"
        cv2.putText(canvas, info_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        # 显示画布
        cv2.imshow('Video Preview Test', canvas)
        
        # 控制播放速度
        target_frame_time = 1.0 / fps if fps > 0 else 0.04
        time.sleep(max(0, target_frame_time - 0.01))  # 稍微快一点
        
        # 检查按键
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            print("用户退出")
            break
    
    # 清理资源
    cap.release()
    cv2.destroyAllWindows()
    
    print("视频测试完成")
    return True

def test_video_integration():
    """
    测试视频集成到画布的功能
    """
    print("\n=== 测试视频集成功能 ===")
    
    video_path = "assets/explod.mp4"
    
    # 模拟CanvasRenderer的视频播放逻辑
    canvas_width, canvas_height = 1920, 1080
    canvas = np.zeros((canvas_height, canvas_width, 3), dtype=np.uint8)
    
    # 打开视频
    video_cap = cv2.VideoCapture(video_path)
    
    if not video_cap.isOpened():
        print("无法打开视频文件")
        return False
    
    # 获取视频信息
    fps = video_cap.get(cv2.CAP_PROP_FPS)
    frame_count = video_cap.get(cv2.CAP_PROP_FRAME_COUNT)
    video_duration = frame_count / fps if fps > 0 else 3.0
    
    print(f"视频时长: {video_duration:.2f}秒")
    
    video_start_time = time.time()
    frame_count_played = 0
    
    while True:
        current_time = time.time()
        elapsed_time = current_time - video_start_time
        
        # 检查是否播放完毕
        if elapsed_time >= video_duration:
            print(f"视频播放完毕，播放了 {frame_count_played} 帧")
            break
        
        # 读取视频帧
        ret, frame = video_cap.read()
        if not ret:
            print(f"无法读取更多帧，播放了 {frame_count_played} 帧")
            break
        
        frame_count_played += 1
        
        # 调整视频帧大小并居中显示（模拟CanvasRenderer逻辑）
        video_height, video_width = frame.shape[:2]
        
        scale_w = canvas_width * 0.6 / video_width
        scale_h = canvas_height * 0.6 / video_height
        scale = min(scale_w, scale_h)
        
        new_width = int(video_width * scale)
        new_height = int(video_height * scale)
        
        resized_frame = cv2.resize(frame, (new_width, new_height))
        
        start_x = (canvas_width - new_width) // 2
        start_y = (canvas_height - new_height) // 2
        
        # 清空画布
        canvas.fill(0)
        
        # 将视频帧叠加到画布上
        canvas[start_y:start_y + new_height, start_x:start_x + new_width] = resized_frame
        
        # 缩小显示
        display_canvas = cv2.resize(canvas, (960, 540))
        
        # 添加信息
        info_text = f"Integration Test - Frame: {frame_count_played} Time: {elapsed_time:.1f}s"
        cv2.putText(display_canvas, info_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        cv2.imshow('Video Integration Test', display_canvas)
        
        # 控制播放速度
        target_frame_time = 1.0 / fps if fps > 0 else 0.04
        time.sleep(max(0, target_frame_time - 0.01))
        
        # 检查按键
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            print("用户退出集成测试")
            break
    
    video_cap.release()
    cv2.destroyAllWindows()
    
    print("视频集成测试完成")
    return True

def main():
    print("=== 视频预览测试程序 ===")
    print("这个程序将测试explod.mp4视频文件的播放功能")
    print("")
    
    # 测试基本视频播放
    success1 = test_video_playback()
    
    if success1:
        print("\n基本视频播放测试通过")
        
        # 测试视频集成功能
        success2 = test_video_integration()
        
        if success2:
            print("\n所有测试通过！视频播放功能正常")
        else:
            print("\n视频集成测试失败")
    else:
        print("\n基本视频播放测试失败")

if __name__ == '__main__':
    main()