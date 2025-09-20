#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Playing Cards Detection and Pattern Recognition Program
Based on efficient_detector.py, with added pattern recognition for pairs, straights, four-of-a-kind, etc.
"""

import cv2
import numpy as np
import time
import argparse
import os
import sys
from collections import defaultdict, Counter
from efficient_detector import EfficientCardsDetector

class CardPatternRecognizer:
    """
    Playing Cards Pattern Recognizer
    Supports recognition of pairs, straights, four-of-a-kind, and other patterns
    """
    
    def __init__(self):
        # Card value mapping (for straight detection)
        self.card_values = {
            'A': 1, '2': 2, '3': 3, '4': 4, '5': 5, '6': 6, '7': 7,
            '8': 8, '9': 9, '10': 10, 'J': 11, 'Q': 12, 'K': 13
        }
        
        # Reverse mapping
        self.value_to_card = {v: k for k, v in self.card_values.items()}
        
        # Pattern priority (higher number = higher priority)
        self.pattern_priority = {
            'high_card': 0,
            'pair': 1,
            'two_pair': 2,
            'three_of_a_kind': 3,
            'straight': 4,
            'flush': 5,
            'full_house': 6,
            'four_of_a_kind': 7,  # 炸弹
            'straight_flush': 8
        }
    
    def parse_card(self, card_name):
        """
        Parse card name to extract number and suit
        
        Args:
            card_name (str): Card name like '10H', 'AS', 'KC'
            
        Returns:
            tuple: (number, suit)
        """
        if len(card_name) == 2:
            return card_name[0], card_name[1]
        elif len(card_name) == 3:
            return card_name[:2], card_name[2]
        else:
            return card_name, ''
    
    def get_card_value(self, number):
        """
        Get numeric value of card number
        
        Args:
            number (str): Card number
            
        Returns:
            int: Numeric value
        """
        return self.card_values.get(number, 0)
    
    def recognize_patterns(self, detected_cards):
        """
        Recognize playing card patterns
        
        Args:
            detected_cards (list): List of detected playing cards
            
        Returns:
            dict: Recognized pattern information
        """
        if not detected_cards:
            return {'patterns': [], 'best_pattern': None}
        
        # Parse all playing cards
        cards_info = []
        for card in detected_cards:
            number, suit = self.parse_card(card['name'])
            value = self.get_card_value(number)
            if value > 0:  # Only process valid cards
                cards_info.append({
                    'name': card['name'],
                    'number': number,
                    'suit': suit,
                    'value': value,
                    'bbox': card['bbox'],
                    'confidence': card['confidence']
                })
        
        if not cards_info:
            return {'patterns': [], 'best_pattern': None}
        
        # Recognize various patterns
        patterns = []
        
        # Recognize pairs
        pairs = self._find_pairs(cards_info)
        patterns.extend(pairs)
        
        # Recognize three of a kind
        three_kinds = self._find_three_of_a_kind(cards_info)
        patterns.extend(three_kinds)
        
        # Recognize four of a kind (bomb)
        four_kinds = self._find_four_of_a_kind(cards_info)
        patterns.extend(four_kinds)
        
        # Recognize straights
        straights = self._find_straights(cards_info)
        patterns.extend(straights)
        
        # Recognize flushes
        flushes = self._find_flushes(cards_info)
        patterns.extend(flushes)
        
        # Recognize straight flushes
        straight_flushes = self._find_straight_flushes(cards_info)
        patterns.extend(straight_flushes)
        
        # Recognize full houses (three of a kind + pair)
        full_houses = self._find_full_houses(cards_info)
        patterns.extend(full_houses)
        
        # Recognize two pairs
        two_pairs = self._find_two_pairs(cards_info)
        patterns.extend(two_pairs)
        
        # Find best pattern
        best_pattern = self._find_best_pattern(patterns)
        
        return {
            'patterns': patterns,
            'best_pattern': best_pattern,
            'total_cards': len(cards_info)
        }
    
    def _find_pairs(self, cards_info):
        """
        Find pairs (same number, different suits)
        """
        pairs = []
        number_groups = defaultdict(list)
        
        # Group by number, but keep only one card per suit to avoid duplicates
        for card in cards_info:
            number_groups[card['number']].append(card)
        
        # Find pairs
        for number, cards in number_groups.items():
            # Remove duplicate suits (keep highest confidence card for each suit)
            unique_suits = {}
            for card in cards:
                suit = card['suit']
                if suit not in unique_suits or card['confidence'] > unique_suits[suit]['confidence']:
                    unique_suits[suit] = card
            
            unique_cards = list(unique_suits.values())
            
            if len(unique_cards) >= 2:
                # Select 2 cards with highest confidence
                sorted_cards = sorted(unique_cards, key=lambda x: x['confidence'], reverse=True)
                pair_cards = sorted_cards[:2]
                
                pairs.append({
                    'type': 'pair',
                    'number': number,
                    'cards': pair_cards,
                    'description': f'Pair of {number}',
                    'priority': self.pattern_priority['pair']
                })
        
        return pairs
    
    def _find_three_of_a_kind(self, cards_info):
        """
        Find three of a kind
        """
        three_kinds = []
        number_groups = defaultdict(list)
        
        # Group by number
        for card in cards_info:
            number_groups[card['number']].append(card)
        
        # Find three of a kind
        for number, cards in number_groups.items():
            # Remove duplicate suits (keep highest confidence card for each suit)
            unique_suits = {}
            for card in cards:
                suit = card['suit']
                if suit not in unique_suits or card['confidence'] > unique_suits[suit]['confidence']:
                    unique_suits[suit] = card
            
            unique_cards = list(unique_suits.values())
            
            if len(unique_cards) >= 3:
                sorted_cards = sorted(unique_cards, key=lambda x: x['confidence'], reverse=True)
                three_cards = sorted_cards[:3]
                
                three_kinds.append({
                    'type': 'three_of_a_kind',
                    'number': number,
                    'cards': three_cards,
                    'description': f'Three of a kind {number}',
                    'priority': self.pattern_priority['three_of_a_kind']
                })
        
        return three_kinds
    
    def _find_four_of_a_kind(self, cards_info):
        """
        Find four of a kind (bomb)
        """
        four_kinds = []
        number_groups = defaultdict(list)
        
        # Group by number
        for card in cards_info:
            number_groups[card['number']].append(card)
        
        # Find four of a kind
        for number, cards in number_groups.items():
            # Remove duplicate suits (keep highest confidence card for each suit)
            unique_suits = {}
            for card in cards:
                suit = card['suit']
                if suit not in unique_suits or card['confidence'] > unique_suits[suit]['confidence']:
                    unique_suits[suit] = card
            
            unique_cards = list(unique_suits.values())
            
            if len(unique_cards) >= 4:
                sorted_cards = sorted(unique_cards, key=lambda x: x['confidence'], reverse=True)
                four_cards = sorted_cards[:4]
                
                four_kinds.append({
                    'type': 'four_of_a_kind',
                    'number': number,
                    'cards': four_cards,
                    'description': f'Four of a kind {number}',
                    'priority': self.pattern_priority['four_of_a_kind']
                })
        
        return four_kinds
    
    def _find_straights(self, cards_info):
        """
        Find straights
        """
        straights = []
        
        if len(cards_info) < 5:
            return straights
        
        # Remove duplicate suits for each number first
        unique_cards = []
        number_suits = {}
        for card in cards_info:
            key = (card['number'], card['suit'])
            if key not in number_suits or card['confidence'] > number_suits[key]['confidence']:
                number_suits[key] = card
        unique_cards = list(number_suits.values())
        
        # Get all different values from unique cards
        values = list(set(card['value'] for card in unique_cards))
        values.sort()
        
        # Find consecutive 5 cards
        for i in range(len(values) - 4):
            sequence = values[i:i+5]
            if all(sequence[j+1] - sequence[j] == 1 for j in range(4)):
                # Found straight, select corresponding cards
                straight_cards = []
                for value in sequence:
                    # Find cards with corresponding value from unique cards
                    matching_cards = [card for card in unique_cards if card['value'] == value]
                    if matching_cards:
                        # Select card with highest confidence
                        best_card = max(matching_cards, key=lambda x: x['confidence'])
                        straight_cards.append(best_card)
                
                if len(straight_cards) == 5:
                    straights.append({
                        'type': 'straight',
                        'cards': straight_cards,
                        'description': f'Straight {self.value_to_card[sequence[0]]}-{self.value_to_card[sequence[-1]]}',
                        'priority': self.pattern_priority['straight']
                    })
        
        return straights
    
    def _find_flushes(self, cards_info):
        """
        Find flushes
        """
        flushes = []
        
        if len(cards_info) < 5:
            return flushes
        
        # Group by suit
        suit_groups = defaultdict(list)
        for card in cards_info:
            suit_groups[card['suit']].append(card)
        
        # Find flushes
        for suit, cards in suit_groups.items():
            if len(cards) >= 5:
                # Select 5 cards with highest confidence
                sorted_cards = sorted(cards, key=lambda x: x['confidence'], reverse=True)
                flush_cards = sorted_cards[:5]
                
                flushes.append({
                    'type': 'flush',
                    'suit': suit,
                    'cards': flush_cards,
                    'description': f'Flush {suit}',
                    'priority': self.pattern_priority['flush']
                })
        
        return flushes
    
    def _find_straight_flushes(self, cards_info):
        """
        Find straight flushes
        """
        straight_flushes = []
        
        if len(cards_info) < 5:
            return straight_flushes
        
        # Group by suit
        suit_groups = defaultdict(list)
        for card in cards_info:
            suit_groups[card['suit']].append(card)
        
        # Find straights in each suit
        for suit, cards in suit_groups.items():
            if len(cards) >= 5:
                # Find straights in this suit
                suit_straights = self._find_straights(cards)
                for straight in suit_straights:
                    straight_flushes.append({
                        'type': 'straight_flush',
                        'suit': suit,
                        'cards': straight['cards'],
                        'description': f'Straight flush {suit}',
                        'priority': self.pattern_priority['straight_flush']
                    })
        
        return straight_flushes
    
    def _find_full_houses(self, cards_info):
        """
        Find full houses (three of a kind + pair)
        """
        full_houses = []
        
        # Find all three of a kinds and pairs
        three_kinds = self._find_three_of_a_kind(cards_info)
        pairs = self._find_pairs(cards_info)
        
        # Combine into full houses
        for three in three_kinds:
            for pair in pairs:
                if three['number'] != pair['number']:
                    full_houses.append({
                        'type': 'full_house',
                        'three_kind': three,
                        'pair': pair,
                        'cards': three['cards'] + pair['cards'],
                        'description': f'Full house {three["number"]} over {pair["number"]}',
                        'priority': self.pattern_priority['full_house']
                    })
        
        return full_houses
    
    def _find_two_pairs(self, cards_info):
        """
        Find two pairs
        """
        two_pairs = []
        pairs = self._find_pairs(cards_info)
        
        # Combine into two pairs
        for i in range(len(pairs)):
            for j in range(i + 1, len(pairs)):
                if pairs[i]['number'] != pairs[j]['number']:
                    two_pairs.append({
                        'type': 'two_pair',
                        'pairs': [pairs[i], pairs[j]],
                        'cards': pairs[i]['cards'] + pairs[j]['cards'],
                        'description': f'Two pair {pairs[i]["number"]} and {pairs[j]["number"]}',
                        'priority': self.pattern_priority['two_pair']
                    })
        
        return two_pairs
    
    def _find_best_pattern(self, patterns):
        """
        Find best pattern (highest priority)
        """
        if not patterns:
            return None
        
        return max(patterns, key=lambda x: x['priority'])

class PlayCardsDetector(EfficientCardsDetector):
    """
    Extended playing cards detector with pattern recognition functionality
    """
    
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        
        # Initialize pattern recognizer
        self.pattern_recognizer = CardPatternRecognizer()
        
        # Pattern display related
        self.show_patterns = True
        self.pattern_display_duration = 3.0  # Pattern display duration (seconds)
        self.last_pattern_time = 0
        self.current_patterns = None
    
    def detect_and_recognize(self, frame):
        """
        Detect playing cards and recognize patterns
        
        Args:
            frame: Input frame
            
        Returns:
            tuple: (detection results, pattern recognition results)
        """
        current_time = time.time()
        
        # Preprocess frame (if enabled)
        preprocessing_info = None
        if self.enable_preprocessing:
            preprocessing_info = self.preprocess_frame(frame)
            detection_frame = preprocessing_info['combined_result']
        else:
            detection_frame = frame
        
        # Get detection results
        detected_cards = self.get_detection_results(detection_frame, current_time)
        
        # Recognize patterns
        pattern_result = None
        if detected_cards and len(detected_cards) >= 2:
            pattern_result = self.pattern_recognizer.recognize_patterns(detected_cards)
            
            # Update pattern display
            if pattern_result['patterns']:
                self.current_patterns = pattern_result
                self.last_pattern_time = current_time
        
        # Update statistics
        self.stats['total_frames'] += 1
        
        return detected_cards, pattern_result, preprocessing_info
    
    def draw_pattern_info(self, frame, pattern_result):
        """
        Draw pattern information on frame
        
        Args:
            frame: Input frame
            pattern_result: Pattern recognition results
        """
        if not pattern_result or not pattern_result['patterns']:
            return frame
        
        # Display area settings
        pattern_y = frame.shape[0] - 150
        line_height = 30
        
        # Background box
        cv2.rectangle(frame, (10, pattern_y - 10), 
                     (400, frame.shape[0] - 10), (0, 0, 0), -1)
        cv2.rectangle(frame, (10, pattern_y - 10), 
                     (400, frame.shape[0] - 10), (255, 255, 255), 2)
        
        # Title
        cv2.putText(frame, "Detected Patterns:", (20, pattern_y + 20), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # Display best pattern
        if pattern_result['best_pattern']:
            best = pattern_result['best_pattern']
            cv2.putText(frame, f"Best: {best['description']}", 
                       (20, pattern_y + 50), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        
        # Display all patterns
        y_offset = 80
        for i, pattern in enumerate(pattern_result['patterns'][:3]):  # Show max 3 patterns
            cv2.putText(frame, f"{i+1}. {pattern['description']}", 
                       (20, pattern_y + y_offset), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
            y_offset += 25
        
        return frame
    
    def draw_pattern_highlights(self, frame, pattern_result):
        """
        Highlight playing cards involved in patterns
        
        Args:
            frame: Input frame
            pattern_result: Pattern recognition results
        """
        if not pattern_result or not pattern_result['best_pattern']:
            return frame
        
        best_pattern = pattern_result['best_pattern']
        
        # Get cards involved in the pattern
        pattern_cards = best_pattern.get('cards', [])
        
        # Highlight these cards
        for card in pattern_cards:
            x1, y1, x2, y2 = card['bbox']
            
            # Draw highlight border
            cv2.rectangle(frame, (x1-3, y1-3), (x2+3, y2+3), (0, 255, 255), 3)
            
            # Show star symbol above the card
            cv2.putText(frame, "★", (x1, y1-10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)
        
        return frame
    
    def toggle_pattern_display(self):
        """
        Toggle pattern display mode
        """
        self.show_patterns = not self.show_patterns
        if self.show_patterns:
            print("Pattern recognition display enabled")
        else:
            print("Pattern recognition display disabled")
    
    def run_detection(self, source=0):
        """
        Run detection program
        
        Args:
            source: Video source (0 for camera, or video file path)
        """
        # Initialize video capture
        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            print(f"Error: Cannot open video source {source}")
            return
        
        # Get video information
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        print(f"Video stream info: {width}x{height} @ {fps}fps")
        print(f"Keyframe extraction: {'Enabled' if self.use_keyframe_extraction else 'Disabled'}")
        print(f"Multi-threading: {'Enabled' if self.enable_threading else 'Disabled'}")
        print(f"Image preprocessing: {'Enabled' if self.enable_preprocessing else 'Disabled'}")
        print(f"Frame difference: {'Enabled' if self.enable_frame_difference else 'Disabled'}")
        print(f"Preprocessing preview: {'Enabled' if self.show_preprocessing_preview else 'Disabled'}")
        print(f"Pattern recognition: {'Enabled' if self.show_patterns else 'Disabled'}")
        print("\nKey controls:")
        print("  q: Quit program")
        print("  k: Toggle keyframe extraction")
        print("  t: Toggle multi-threading")
        print("  p: Toggle image preprocessing")
        print("  d: Toggle frame difference")
        print("  v: Toggle preprocessing preview")
        print("  r: Toggle pattern recognition display")
        print("  s: Show statistics")
        
        # Start detection thread
        if self.enable_threading:
            self.start_detection_thread()
        
        # Setup preprocessing preview windows
        if self.show_preprocessing_preview:
            self._setup_preprocessing_windows()
        
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                # Detect and recognize
                detected_cards, pattern_result, preprocessing_info = self.detect_and_recognize(frame)
                
                # Draw detection results
                if detected_cards:
                    frame = self.draw_detection_results(frame, detected_cards)
                
                # Draw pattern information
                if self.show_patterns and pattern_result:
                    frame = self.draw_pattern_info(frame, pattern_result)
                    frame = self.draw_pattern_highlights(frame, pattern_result)
                
                # Draw performance information
                fps_current = self.calculate_fps()
                frame = self.draw_performance_info(frame, fps_current)
                
                # Show preprocessing preview
                if self.show_preprocessing_preview and preprocessing_info:
                    self._show_preprocessing_preview(frame, preprocessing_info)
                
                # Show main window
                cv2.imshow('Play Cards Detection with Pattern Recognition', frame)
                
                # Handle key presses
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
                    self.print_statistics()
        
        except KeyboardInterrupt:
            print("\nProgram interrupted by user")
        
        finally:
            # Clean up resources
            self.stop_detection_thread()
            cap.release()
            cv2.destroyAllWindows()
            self.print_final_statistics()

def main():
    """
    Main function
    """
    parser = argparse.ArgumentParser(description='Playing Cards Detection and Pattern Recognition Program')
    parser.add_argument('--source', type=str, default='0', 
                       help='Video source (0 for camera, or video file path)')
    parser.add_argument('--model', type=str, default='yolov8s_playing_cards.pt',
                       help='YOLO model file path')
    parser.add_argument('--confidence', type=float, default=0.5,
                       help='Confidence threshold')
    parser.add_argument('--disable-keyframe', action='store_true',
                       help='Disable keyframe extraction')
    parser.add_argument('--disable-threading', action='store_true',
                       help='Disable multi-threading')
    parser.add_argument('--enable-preprocessing', action='store_true',
                       help='Enable image preprocessing')
    parser.add_argument('--enable-frame-difference', action='store_true', default=False,
                        help='Enable frame difference detection for preprocessing')
    parser.add_argument('--show-preprocessing-preview', action='store_true',
                       help='Show preprocessing preview')
    parser.add_argument('--disable-pattern-recognition', action='store_true',
                       help='Disable pattern recognition')
    
    args = parser.parse_args()
    
    # Process video source parameter
    source = args.source
    if source.isdigit():
        source = int(source)
    
    # Create detector
    detector = PlayCardsDetector(
        model_path=args.model,
        confidence_threshold=args.confidence,
        use_keyframe_extraction=not args.disable_keyframe,
        enable_threading=not args.disable_threading,
        enable_preprocessing=args.enable_preprocessing,
        enable_frame_difference=args.enable_frame_difference,
        show_preprocessing_preview=args.show_preprocessing_preview
    )
    
    # Set pattern recognition
    detector.show_patterns = not args.disable_pattern_recognition
    
    # Run detection
    detector.run_detection(source)

if __name__ == '__main__':
    main()