#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
测试中文字体支持
"""

import cv2
import numpy as np
from canvas_render import CanvasRenderer

def test_chinese_font():
    """测试中文字体显示功能"""
    # 创建画布渲染器
    renderer = CanvasRenderer(800, 600)
    
    # 测试中文文本
    chinese_texts = [
        "同花顺",
        "四条", 
        "葫芦",
        "同花",
        "顺子",
        "三条",
        "两对",
        "一对",
        "高牌",
        "测试中文字体显示"
    ]
    
    print("开始测试中文字体显示...")
    
    for i, text in enumerate(chinese_texts):
        # 清空画布
        renderer.canvas = np.zeros((renderer.height, renderer.width, 3), dtype=np.uint8)
        
        # 模拟牌的位置
        card_positions = [(400, 300)]  # 画布中心位置
        
        # 绘制中文文本
        renderer.draw_pattern_text(text, scale=1.0, card_positions=card_positions)
        
        # 显示结果
        cv2.imshow(f'中文字体测试 - {text}', renderer.canvas)
        
        print(f"显示文本: {text}")
        
        # 等待按键
        key = cv2.waitKey(2000)  # 等待2秒或按键
        if key == ord('q'):
            break
    
    # 测试完成，显示所有文本在一个画面上
    renderer.canvas = np.zeros((renderer.height, renderer.width, 3), dtype=np.uint8)
    
    # 在不同位置显示多个中文文本
    positions = [
        [(200, 150)], [(600, 150)], [(200, 250)], [(600, 250)],
        [(200, 350)], [(600, 350)], [(200, 450)], [(600, 450)],
        [(400, 550)], [(400, 50)]
    ]
    
    for text, pos in zip(chinese_texts, positions):
        renderer.draw_pattern_text(text, scale=0.8, card_positions=pos)
    
    cv2.imshow('中文字体测试 - 综合显示', renderer.canvas)
    print("\n综合显示测试完成，按任意键退出...")
    cv2.waitKey(0)
    
    cv2.destroyAllWindows()
    print("测试完成！")

if __name__ == '__main__':
    test_chinese_font()