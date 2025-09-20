#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
系统测试脚本
用于验证实时扑克牌检测系统的各个组件
"""

import cv2
import numpy as np
import os
import sys
import time
from ultralytics import YOLO

def test_dependencies():
    """
    测试依赖包是否正确安装
    """
    print("=== 依赖包测试 ===")
    
    try:
        import cv2
        print(f"✓ OpenCV: {cv2.__version__}")
    except ImportError:
        print("✗ OpenCV 未安装")
        return False
    
    try:
        import numpy as np
        print(f"✓ NumPy: {np.__version__}")
    except ImportError:
        print("✗ NumPy 未安装")
        return False
    
    try:
        from ultralytics import YOLO
        print("✓ Ultralytics YOLO 可用")
    except ImportError:
        print("✗ Ultralytics 未安装")
        return False
    
    try:
        import torch
        print(f"✓ PyTorch: {torch.__version__}")
        if torch.cuda.is_available():
            print(f"✓ CUDA 可用: {torch.cuda.get_device_name(0)}")
        else:
            print("! CUDA 不可用，将使用CPU")
    except ImportError:
        print("✗ PyTorch 未安装")
        return False
    
    return True

def test_model_file():
    """
    测试模型文件是否存在
    """
    print("\n=== 模型文件测试 ===")
    
    model_path = "yolov8s_playing_cards.pt"
    if os.path.exists(model_path):
        file_size = os.path.getsize(model_path) / (1024 * 1024)  # MB
        print(f"✓ 模型文件存在: {model_path} ({file_size:.1f} MB)")
        
        try:
            model = YOLO(model_path)
            print("✓ 模型加载成功")
            return True
        except Exception as e:
            print(f"✗ 模型加载失败: {e}")
            return False
    else:
        print(f"✗ 模型文件不存在: {model_path}")
        return False

def test_camera():
    """
    测试摄像头是否可用
    """
    print("\n=== 摄像头测试 ===")
    
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("✗ 无法打开摄像头")
        return False
    
    ret, frame = cap.read()
    if not ret:
        print("✗ 无法读取摄像头帧")
        cap.release()
        return False
    
    height, width = frame.shape[:2]
    print(f"✓ 摄像头可用: {width}x{height}")
    
    cap.release()
    return True

def test_keyframe_extractor():
    """
    测试关键帧提取器
    """
    print("\n=== 关键帧提取器测试 ===")
    
    try:
        from keyframe_extractor import AdaptiveKeyFrameExtractor
        
        extractor = AdaptiveKeyFrameExtractor()
        print("✓ 关键帧提取器创建成功")
        
        # 创建测试帧
        test_frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        
        # 测试提取
        is_keyframe, keyframe, reason = extractor.extract_keyframe(test_frame)
        print(f"✓ 关键帧提取测试成功: {reason}")
        
        # 获取统计信息
        stats = extractor.get_statistics()
        print(f"✓ 统计信息获取成功: {stats['total_frames']} 帧")
        
        return True
    except Exception as e:
        print(f"✗ 关键帧提取器测试失败: {e}")
        return False

def test_detection():
    """
    测试检测功能
    """
    print("\n=== 检测功能测试 ===")
    
    try:
        from efficient_detector import EfficientCardsDetector
        
        detector = EfficientCardsDetector(
            use_keyframe_extraction=False,
            enable_threading=False
        )
        print("✓ 检测器创建成功")
        
        # 创建测试帧
        test_frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        
        # 测试检测
        start_time = time.time()
        results = detector.get_detection_results(test_frame, time.time())
        detection_time = time.time() - start_time
        
        print(f"✓ 检测测试成功: {len(results)} 个结果, 耗时 {detection_time:.3f}s")
        
        return True
    except Exception as e:
        print(f"✗ 检测功能测试失败: {e}")
        return False

def test_config_file():
    """
    测试配置文件
    """
    print("\n=== 配置文件测试 ===")
    
    config_path = "data_config/playing_cards.yaml"
    if os.path.exists(config_path):
        print(f"✓ 配置文件存在: {config_path}")
        
        try:
            with open(config_path, 'r', encoding='utf-8') as f:
                content = f.read()
                if 'names:' in content and '10C' in content:
                    print("✓ 配置文件格式正确")
                    return True
                else:
                    print("✗ 配置文件格式错误")
                    return False
        except Exception as e:
            print(f"✗ 配置文件读取失败: {e}")
            return False
    else:
        print(f"✗ 配置文件不存在: {config_path}")
        return False

def run_quick_demo():
    """
    运行快速演示
    """
    print("\n=== 快速演示 ===")
    
    try:
        from efficient_detector import EfficientCardsDetector
        
        # 检查摄像头
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("! 摄像头不可用，跳过演示")
            return True
        
        print("启动15秒快速演示...")
        print("按 'q' 提前退出")
        
        detector = EfficientCardsDetector(
            use_keyframe_extraction=True,
            enable_threading=False
        )
        
        start_time = time.time()
        frame_count = 0
        
        while time.time() - start_time < 15.0:  # 运行15秒
            ret, frame = cap.read()
            if not ret:
                break
            
            frame_count += 1
            
            # 获取检测结果
            results = detector.get_detection_results(frame, time.time())
            
            # 绘制结果
            frame = detector.draw_detection_results(frame, results)
            
            # 显示帧
            cv2.imshow('快速演示', frame)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        cap.release()
        cv2.destroyAllWindows()
        
        elapsed = time.time() - start_time
        fps = frame_count / elapsed
        
        print(f"✓ 演示完成: {frame_count} 帧, {fps:.1f} FPS")
        
        # 打印统计
        detector.print_final_statistics()
        
        return True
        
    except Exception as e:
        print(f"✗ 演示失败: {e}")
        return False

def main():
    """
    主测试函数
    """
    print("实时扑克牌检测系统 - 系统测试")
    print("=" * 50)
    
    tests = [
        ("依赖包", test_dependencies),
        ("模型文件", test_model_file),
        ("配置文件", test_config_file),
        ("摄像头", test_camera),
        ("关键帧提取器", test_keyframe_extractor),
        ("检测功能", test_detection),
    ]
    
    passed = 0
    total = len(tests)
    
    for test_name, test_func in tests:
        try:
            if test_func():
                passed += 1
        except Exception as e:
            print(f"✗ {test_name}测试异常: {e}")
    
    print(f"\n=== 测试结果 ===")
    print(f"通过: {passed}/{total}")
    
    if passed == total:
        print("🎉 所有测试通过！系统可以正常使用。")
        
        # 询问是否运行演示
        try:
            response = input("\n是否运行快速演示？(y/n): ").lower().strip()
            if response in ['y', 'yes', '是']:
                run_quick_demo()
        except KeyboardInterrupt:
            print("\n演示被取消")
    else:
        print("❌ 部分测试失败，请检查系统配置。")
        print("\n建议:")
        print("1. 确保所有依赖包已正确安装: pip install -r requirements.txt")
        print("2. 确保模型文件存在: yolov8s_playing_cards.pt")
        print("3. 确保摄像头连接正常")
        print("4. 检查系统权限设置")

if __name__ == "__main__":
    main()