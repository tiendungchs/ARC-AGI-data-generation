import math
import numpy as np
import json
import os
from pathlib import Path
from typing import List, Tuple, Dict
import random
from PIL import Image, ImageDraw

class ShapeGenerator:
    """Generate synthetic shapes for object detection training"""
    
    def __init__(self, max_size=30, values_range=(0, 9), min_size=2):
        self.max_size = max_size
        self.min_size = min_size
        self.values_range = values_range
        self.padding_value = -1

    def generate_circle(self, draw, bbox, value, filled=True):
        """Generate a circle shape"""
        x1, y1, x2, y2 = bbox
        points = [x1, y1, x2 - 1, y2 - 1]
        if filled:
            draw.ellipse(points, fill=value)
        else:
            draw.ellipse(points, outline=value, width=1)

    def generate_square(self, draw, bbox, value, filled=True):
        """Generate a square shape"""
        x1, y1, x2, y2 = bbox
        points = [x1, y1, x2 - 1, y2 - 1]
        if filled:
            draw.rectangle(points, fill=value)
        else:
            draw.rectangle(points, outline=value, width=1)

    def generate_rectangle(self, draw, bbox, value, filled=True):
        """Generate a rectangle shape"""
        x1, y1, x2, y2 = bbox
        points = [x1, y1, x2 - 1, y2 - 1]
        if filled:
            draw.rectangle(points, fill=value)
        else:
            draw.rectangle(points, outline=value, width=1)

    def generate_line(self, draw, bbox, direction, value):
        """Generate a line shape"""
        x1, y1, x2, y2 = bbox
        if direction < 3:
            points = [x1, y1, x2 - 1, y2 - 1]
            draw.line(points, fill=value, width=1)
        else:
            points = [x1, y2 - 1, x2 - 1, y1]
            draw.line(points, fill=value, width=1)

    def generate_triangle(self, draw, bbox, direction, value, filled=True):
        """Generate a triangle shape"""
        points = [
            (bbox[0], bbox[1]),
            (bbox[2] - 1, bbox[1]),
            (bbox[2] - 1, bbox[3] - 1),
            (bbox[0], bbox[3] - 1)
        ]
        middle_points = []
        for i in range(len(points)):
            next_index = (i + 1) % len(points)
            mid_x = (points[i][0] + points[next_index][0]) // 2
            mid_y = (points[i][1] + points[next_index][1]) // 2
            middle_points.append((mid_x, mid_y))
        def slice_except_index(lst, index):
            return [item for i, item in enumerate(lst) if i != index]
        if direction%2 == 0:
            points = slice_except_index(points, direction//2)
        else:
            middle_point = middle_points[direction//2]
            p1 = points[direction//2 + 2 if direction//2 + 2 < len(points) else direction//2 + 2 - len(points)]
            p2 = points[direction//2 + 3 if direction//2 + 3 < len(points) else direction//2 + 3 - len(points)]
            points = [p1, middle_point, p2]
        if filled:
            draw.polygon(points, fill=value)
        else:
            draw.polygon(points, outline=value, width=1)

    def generate_ellipse(self, draw, bbox, value, filled=True):
        """Generate an ellipse shape"""
        x1, y1, x2, y2 = bbox
        points = [x1, y1, x2 - 1, y2 - 1]
        if filled:
            draw.ellipse(points, fill=value)
        else:
            draw.ellipse(points, outline=value, width=1)
    
    def generate_cross(self, draw, bbox, value):
        """Generate a cross/plus shape"""
        x1, y1, x2, y2 = bbox
        w, h = x2 - x1, y2 - y1
        if w%2 == 0 or h%2 == 0:
            return  # Cross requires odd width and height
        center_x = (x1 + x2) // 2
        center_y = (y1 + y2) // 2
        points = [
            (x1, center_y),
            (x2 - 1, center_y),
            (center_x, y1),
            (center_x, y2 - 1)
        ]
        draw.line([points[0], points[1]], fill=value, width=1)
        draw.line([points[2], points[3]], fill=value, width=1)

    def generate_diamond(self, draw, bbox, value, filled=True):
        """Generate a diamond/rhombus shape"""
        x1, y1, x2, y2 = bbox
        middle_points = [
            ((x1 + x2) // 2, y1),
            (x2 - 1, (y1 + y2) // 2),
            ((x1 + x2) // 2, y2 - 1),
            (x1, (y1 + y2) // 2)
        ]
        if filled:
            draw.polygon(middle_points, fill=value)
        else:
            draw.polygon(middle_points, outline=value, width=1)

    def generate_polygon(self, draw, points, value, filled=True):
        """Generate a polygon shape"""
        if filled:
            draw.polygon(points, fill=value)
        else:
            draw.polygon(points, outline=value, width=1)

    def generate_X(self, draw, bbox, value):
        """Generate a symetric x"""
        x1, y1, x2, y2 = bbox
        w, h = x2 - x1, y2 - y1
        if w != h:
            return  # X requires square bbox
        points = [
            (x1, y1),
            (x2 - 1, y2 - 1),
            (x1, y2 - 1),
            (x2 - 1, y1)
        ]
        draw.line([points[0], points[1]], fill=value, width=1)
        draw.line([points[2], points[3]], fill=value, width=1)

    def generate_L(self, draw, points, line_width, value):
        """Generate an L shape"""
        p1, p2, p3 = points
        l1 = [p1, p2]
        l2 = [p2, p3]
        draw.line(l1, fill=value, width=line_width)
        draw.line(l2, fill=value, width=line_width)

    def _generate_random_bbox(self, w, h, squared = False, min_w = 2, min_h = 2, max_w = 30, max_h = 30, existing_bboxes=[], impair=False):
        """Generate a random bbox within image dimensions"""
        box_w = random.randint(min_w, min(max_w, w))
        box_h = random.randint(min_h, min(max_h, h))
        x1 = random.randint(0, w - box_w)
        y1 = random.randint(0, h - box_h)
        bbox = self._compute_actual_bbox([x1, y1, x1 + box_w, y1 + box_h], w, h)
        if self._has_acceptable_overlap(bbox, existing_bboxes, 0.22) and (not squared or (bbox[2] - bbox[0]) == (bbox[3] - bbox[1])) and (bbox[2] - bbox[0] >= min_w) and (bbox[3] - bbox[1] >= min_h) or (impair and (bbox[2] - bbox[0]) % 2 == 1 and (bbox[3] - bbox[1]) % 2 == 1):
            z_index = self._compute_z_index(bbox, existing_bboxes)
            existing_bboxes.append(bbox)
            return bbox, existing_bboxes, z_index
        return self._generate_random_bbox(w, h, squared, min_w, min_h, max_w, max_h, existing_bboxes)

    def _compute_actual_bbox(self, bbox, w, h):
        """Ensure bbox coordinates are within bounds"""
        bbox = self._sort_bbox_coordinates(bbox)
        return [max(0, int(bbox[0])), max(0, int(bbox[1])),
                min(w, int(bbox[2])), min(h, int(bbox[3]))]
    
    def _generate_random_noise_matrix(self, w, h, bg_color, same_color=False):        
        if same_color:
            color = random.randint(0, 9)
            while color == bg_color:
                color = random.randint(0, 9)
            value_list = np.array([color])
        else:
            value_list = np.array(list(range(0, 9)))

        nb_position = random.randint(1, max(1, w * h // 7))
        positions = np.random.choice(range(w * h), nb_position, replace=False)
        rows = positions // w
        cols = positions % w
        random_values = np.random.choice(value_list, nb_position, replace=True)
        noise = np.zeros((h, w), dtype=np.uint8)
        noise[rows, cols] = random_values
        mask = np.ones((h, w), dtype=np.uint8)
        mask[rows, cols] = 0
        return noise, mask

    def _sort_bbox_coordinates(self, bbox):
        # Ensure bbox coordinates are in correct order
        if not (bbox[2] > bbox[0] and bbox[3] > bbox[1]):
            bbox_temp = [bbox[2], bbox[3], bbox[0], bbox[1]]
            bbox = bbox_temp
        return bbox

    def _is_aligned(self, point1, point2):
        """Check if two points are aligned along one axis"""
        return point1[0] == point2[0] or point1[1] == point2[1]
    
    def _same_point(self, point1, point2):
        """Check if two points are the same"""
        return point1[0] == point2[0] and point1[1] == point2[1]

    def _combine_bboxes(self, bbox1, bbox2):
        """Combine two bounding boxes into one that encompasses both"""
        x1 = min(bbox1[0], bbox2[0])
        y1 = min(bbox1[1], bbox2[1])
        x2 = max(bbox1[2], bbox2[2])
        y2 = max(bbox1[3], bbox2[3])
        return [x1, y1, x2, y2]

    def _compute_overlap(self, bbox1, bbox2):
        """Compute the overlap ratio between two bounding boxes"""
        # Calculate intersection
        x1 = max(bbox1[0], bbox2[0])
        y1 = max(bbox1[1], bbox2[1])
        x2 = min(bbox1[2], bbox2[2])
        y2 = min(bbox1[3], bbox2[3])
        
        if x2 <= x1 or y2 <= y1:
            return 0.0
        
        intersection_area = (x2 - x1) * (y2 - y1)
        
        # Calculate areas
        area1 = (bbox1[2] - bbox1[0]) * (bbox1[3] - bbox1[1])
        area2 = (bbox2[2] - bbox2[0]) * (bbox2[3] - bbox2[1])
        
        # Return the maximum overlap ratio relative to either bbox
        overlap_ratio1 = intersection_area / area1 if area1 > 0 else 0
        overlap_ratio2 = intersection_area / area2 if area2 > 0 else 0
        
        return max(overlap_ratio1, overlap_ratio2)
    
    def _compute_z_index(self, bbox, existing_bboxes):
        """Compute the z-index of a bbox based on overlaps with existing bboxes"""
        z_index = 0
        for existing_bbox in existing_bboxes:
            overlap = self._compute_overlap(bbox, existing_bbox)
            if overlap > 0:
                z_index += 1
        return z_index
    
    def _has_acceptable_overlap(self, new_bbox, existing_bboxes, max_overlap=0.3):
        """Check if a new bbox has acceptable overlap with existing bboxes"""
        for existing_bbox in existing_bboxes:
            overlap = self._compute_overlap(new_bbox, existing_bbox)
            if overlap > max_overlap:
                return False
        return True
    
    def add_random_shape(self, image_array, draw, w, h, bg_color=0, existing_bboxes=[], existing_colors=[]):
        """Add a random shape to the image and return its bounding box"""
        shape_types = [
            'circle_filled', 'circle_outline',
            'square_filled', 'square_outline',
            'rectangle_filled', 'rectangle_outline',
            'line', 'line_discrete', 'triangle_filled', 'triangle_outline',
            'ellipse_filled', 'ellipse_outline',
            'cross', 'diamond_filled', 'diamond_outline',
            'polygon_3', "polygon_4", "polygon_5", 
            # "polygon_6", "polygon_7", "polygon_8",
            'X', 'L', 'L_rect'
        ]
        
        shape_type = random.choice(shape_types)
        value = random.randint(*self.values_range)
        while value in existing_colors:
            value = random.randint(*self.values_range)
            if random.random() < 0.15: # break potential infinite loop
                if value != bg_color:
                    break
        try:
            if 'circle' in shape_type:
                if min(w, h) < 8:
                    return None
                bbox, existing_bboxes, z_index = self._generate_random_bbox(w, h, squared=True, min_w=4, min_h=4, max_w=w, max_h=h, existing_bboxes=existing_bboxes)
                self.generate_circle(draw, bbox, value, filled='filled' in shape_type)
                inner_bbox = [bbox[0] + 1, bbox[1] + 1, bbox[2] - 1, bbox[3] - 1]
                if 'filled' in shape_type:
                    return [(bbox, shape_type.split('_')[0], value, z_index)]
                else:
                    return [(bbox, shape_type.split('_')[0], value, z_index), (inner_bbox, shape_type.split('_')[0], bg_color, z_index)]

            elif 'square' in shape_type:
                if min(w, h) < 3:
                    return None
                if 'filled' in shape_type:
                    bbox, existing_bboxes, z_index = self._generate_random_bbox(w, h, squared=True, min_w=2, min_h=2, max_w=w , max_h=h , existing_bboxes=existing_bboxes)
                else:
                    bbox, existing_bboxes, z_index = self._generate_random_bbox(w, h, squared=True, min_w=3, min_h=3, max_w=w , max_h=h , existing_bboxes=existing_bboxes)
                self.generate_square(draw, bbox, value, filled='filled' in shape_type)
                inner_bbox = [bbox[0] + 1, bbox[1] + 1, bbox[2] - 1, bbox[3] - 1]
                inner_bbox = self._compute_actual_bbox(inner_bbox, w, h)
                if 'filled' in shape_type:
                    return [(bbox, shape_type.split('_')[0], value, z_index)]
                else:
                    return [(bbox, shape_type.split('_')[0], value, z_index), (inner_bbox, shape_type.split('_')[0], bg_color, z_index)]

            elif 'rectangle' in shape_type:
                if min(w, h) < 3:
                    return None
                if 'filled' in shape_type:
                    bbox, existing_bboxes, z_index = self._generate_random_bbox(w, h, squared=False, min_w=2, min_h=2, max_w=w , max_h=h , existing_bboxes=existing_bboxes)
                else:
                    bbox, existing_bboxes, z_index = self._generate_random_bbox(w, h, squared=False, min_w=3, min_h=3, max_w=w , max_h=h , existing_bboxes=existing_bboxes)
                r_w, r_h = bbox[2] - bbox[0], bbox[3] - bbox[1]
                if r_w == r_h:
                    return None
                self.generate_rectangle(draw, bbox, value, filled='filled' in shape_type)
                inner_bbox = [bbox[0] + 1, bbox[1] + 1, bbox[2] - 1, bbox[3] - 1]
                if 'filled' in shape_type:
                    return [(bbox, shape_type.split('_')[0], value, z_index)]
                else:
                    return [(bbox, shape_type.split('_')[0], value, z_index), (inner_bbox, shape_type.split('_')[0], bg_color, z_index)]

            elif shape_type == 'line':
                if min(w, h) < 5:
                    return None
                direction = random.randint(0, 3)  # 0: horizontal, 1: diagonal \, 2: vertical, 3: diagonal /
                if direction%2 == 0:
                    if direction == 0:
                        # horizontal line
                        bbox, existing_bboxes, z_index = self._generate_random_bbox(w, h, squared=False, min_w=4, min_h=1, max_w=w, max_h=1, existing_bboxes=existing_bboxes)
                    else:
                        # vertical line
                        bbox, existing_bboxes, z_index = self._generate_random_bbox(w, h, squared=False, min_w=1, min_h=4, max_w=1, max_h=h, existing_bboxes=existing_bboxes)
                else:
                    # diagonal line (need square bbox)
                    bbox, existing_bboxes, z_index = self._generate_random_bbox(w, h, squared=True, min_w=4, min_h=4, max_w=w, max_h=h, existing_bboxes=existing_bboxes)
                if bbox:
                    self.generate_line(draw, bbox, direction, value)
                    return [(bbox, 'line', value, z_index)]
                return None

            elif shape_type == 'line_discrete':
                if min(w, h) < 5:
                    return None
                direction = random.randint(0, 3)  # 0: horizontal, 1: diagonal \, 2: vertical, 3: diagonal /
                n_attempts = 20
                bbox = None
                while n_attempts > 0:
                    n_attempts -= 1
                    dash_length = random.randint(1, 3)
                    gap_length = random.randint(1, 3)
                    if direction%2 == 0:
                        if direction == 0:
                            # horizontal line
                            bbox, existing_bboxes, z_index = self._generate_random_bbox(w, h, squared=False, min_w=4, min_h=1, max_w=w, max_h=1, existing_bboxes=existing_bboxes)
                            length = bbox[2] - bbox[0]
                        else:
                            # vertical line
                            bbox, existing_bboxes, z_index = self._generate_random_bbox(w, h, squared=False, min_w=1, min_h=4, max_w=1, max_h=h, existing_bboxes=existing_bboxes)
                            length = bbox[3] - bbox[1]
                    else:
                        # diagonal line (need square bbox)
                        bbox, existing_bboxes, z_index = self._generate_random_bbox(w, h, squared=True, min_w=4, min_h=4, max_w=w, max_h=h, existing_bboxes=existing_bboxes)
                        length = bbox[2] - bbox[0]
                    if length < dash_length + gap_length:
                        continue
                    # make sure the end of a line is not a gap
                    if length % (dash_length + gap_length) < dash_length and length % (dash_length + gap_length) != 0:
                        break
                if not bbox:
                    return None
                # Draw discrete line
                if direction%2 == 0:
                    if direction == 0:
                        # horizontal line
                        for x_start in range(bbox[0], bbox[2], dash_length + gap_length):
                            x_end = min(x_start + dash_length, bbox[2])
                            draw.line([x_start, bbox[1], x_end - 1, bbox[1]], fill=value, width=1)
                    else:
                        # vertical line
                        for y_start in range(bbox[1], bbox[3], dash_length + gap_length):
                            y_end = min(y_start + dash_length, bbox[3])
                            draw.line([bbox[0], y_start, bbox[0], y_end - 1], fill=value, width=1)
                    return [(bbox, 'line_discrete', value, z_index)]
                else:
                    x_start, y_start = bbox[0], bbox[3] - 1 if direction == 3 else bbox[1]
                    x_end, y_end = bbox[2] - 1, bbox[1] if direction == 3 else bbox[3] - 1
                    total_length = x_end - x_start + 1
                    for offset in range(0, total_length, dash_length + gap_length):
                        seg_start_x = x_start + offset
                        seg_start_y = y_start - offset if direction == 3 else y_start + offset
                        seg_end_x = min(seg_start_x + dash_length, x_end)
                        seg_end_y = y_start - (seg_end_x - x_start) if direction == 3 else y_start + (seg_end_x - x_start)
                        draw.line([seg_start_x, seg_start_y, seg_end_x, seg_end_y], fill=value, width=1)
                    return [(bbox, 'line_discrete', value, z_index)]
            
            # elif 'triangle' in shape_type:
            #     if min(w, h) < 3 or w == h:
            #         return None
            #     bbox, existing_bboxes, z_index = self._generate_random_bbox(w, h, squared=False, min_w=3, min_h=3, max_w=w, max_h=h, existing_bboxes=existing_bboxes)
            #     t_w, t_h = bbox[2] - bbox[0], bbox[3] - bbox[1]
            #     # make sure the difference between width and height is not too large
            #     while t_w - t_h > max(t_w, t_h) // 2 or t_h - t_w > max(t_w, t_h) // 2:
            #         bbox, existing_bboxes, z_index = self._generate_random_bbox(w, h, squared=False, min_w=3, min_h=3, max_w=w, max_h=h, existing_bboxes=existing_bboxes)
            #         t_w, t_h = bbox[2] - bbox[0], bbox[3] - bbox[1]
            #     direction = random.randint(0, 7)  # 0: top-left, 1: top, 2: top-right, 3: right, 4: bottom-right, 5: bottom, 6: bottom-left, 7: left
            #     self.generate_triangle(draw, bbox, direction, value, filled='filled' in shape_type)
            #     return bbox, shape_type.split('_')[0], value
            
            elif 'ellipse' in shape_type:
                if max(w, h) < 7 or min(w, h) < 4:
                    return None
                bbox, existing_bboxes, z_index = self._generate_random_bbox(w, h, squared=False, min_w=6, min_h=4, max_w=w, max_h=h, existing_bboxes=existing_bboxes)
                self.generate_ellipse(draw, bbox, value, filled='filled' in shape_type)
                inner_bbox = [bbox[0] + 1, bbox[1] + 1, bbox[2] - 1, bbox[3] - 1]
                if 'filled' in shape_type:
                    return [(bbox, shape_type.split('_')[0], value, z_index)]
                else:
                    return [(bbox, shape_type.split('_')[0], value, z_index), (inner_bbox, shape_type.split('_')[0], bg_color, z_index)]

            elif shape_type == 'cross':
                if min(w, h) < 3:
                    return None
                bbox, existing_bboxes, z_index = self._generate_random_bbox(w, h, squared=False, min_w=3, min_h=3, max_w=w, max_h=h, existing_bboxes=existing_bboxes, impair=True)
                # Ensure odd width and height for cross
                w, h = bbox[2] - bbox[0], bbox[3] - bbox[1]
                while w % 2 == 0 or h % 2 == 0:
                    bbox, existing_bboxes, z_index = self._generate_random_bbox(w, h, squared=False, min_w=3, min_h=3, max_w=w, max_h=h, existing_bboxes=existing_bboxes)
                    w, h = bbox[2] - bbox[0], bbox[3] - bbox[1]
                self.generate_cross(draw, bbox, value)
                bbox_lines = [
                    [bbox[0], (bbox[1] + bbox[3]) // 2, bbox[2], (bbox[1] + bbox[3]) // 2 + 1],
                    [(bbox[0] + bbox[2]) // 2, bbox[1], (bbox[0] + bbox[2]) // 2 + 1, bbox[3]]
                ]
                return [(bbox, 'cross', value, z_index), (bbox_lines[0], 'line', value, z_index), (bbox_lines[1], 'line', value, z_index)]
            
            elif 'diamond' in shape_type:
                if min(w, h) < 5:
                    return None
                bbox, existing_bboxes, z_index = self._generate_random_bbox(w, h, squared=False, min_w=5, min_h=5, max_w=w, max_h=h, existing_bboxes=existing_bboxes)
                d_w, d_h = bbox[2] - bbox[0], bbox[3] - bbox[1]
                while d_w % 2 == 0 or d_h % 2 == 0:
                    bbox, existing_bboxes, z_index = self._generate_random_bbox(w, h, squared=False, min_w=5, min_h=5, max_w=w, max_h=h, existing_bboxes=existing_bboxes)
                    d_w, d_h = bbox[2] - bbox[0], bbox[3] - bbox[1]
                self.generate_diamond(draw, bbox, value, filled='filled' in shape_type)
                inner_bbox = [bbox[0] + 1, bbox[1] + 1, bbox[2] - 1, bbox[3] - 1]
                if 'filled' in shape_type:
                    return [(bbox, shape_type.split('_')[0], value, z_index)]
                else:
                    return [(bbox, shape_type.split('_')[0], value, z_index), (inner_bbox, shape_type.split('_')[0], bg_color, z_index)]

            elif 'polygon' in shape_type:
                if min(w, h) < 2 or w + h < 6 or h - w > max(w, h) // 1.4 or w - h > max(w, h) // 1.4:
                    return None
                bbox, existing_bboxes, z_index = self._generate_random_bbox(w, h, squared=False, min_w=2, min_h=2, max_w=w, max_h=h, existing_bboxes=existing_bboxes)
                # The number of points is determined by the size of the bbox
                sqarea = math.sqrt((bbox[2] - bbox[0]) * (bbox[3] - bbox[1]))
                # nb_points = random.randint(3, min(8, max(3, sqarea))) # 6 shapes max
                nb_points = random.randint(3, min(5, max(3, int(sqarea)))) # 3 shapes max
                x1, y1, x2, y2 = bbox
                points = []
                def existed_point(px, py, points):
                    for p in points:
                        if p[0] == px and p[1] == py:
                            return True
                    return False
                for i in range(nb_points):
                    px = random.randint(x1, x2 - 1)
                    py = random.randint(y1, y2 - 1)
                    while existed_point(px, py, points):
                        px = random.randint(x1, x2 - 1)
                        py = random.randint(y1, y2 - 1)
                    points.append((px, py))
                def sort_points_clockwise(pts):
                    center_x = sum(p[0] for p in pts) / len(pts)
                    center_y = sum(p[1] for p in pts) / len(pts)
                    return sorted(pts, key=lambda p: np.arctan2(p[1] - center_y, p[0] - center_x))
                points = sort_points_clockwise(points)
                xs = [p[0] for p in points]
                ys = [p[1] for p in points]
                bbox = [min(xs), min(ys), max(xs) + 1, max(ys) + 1]
                bbox = self._compute_actual_bbox(bbox, w, h)
                p_w, p_h = bbox[2] - bbox[0], bbox[3] - bbox[1]
                if p_w + p_h < 6 or p_h - p_w > max(p_w, p_h) // 1.4 or p_w - p_h > max(p_w, p_h) // 1.4:
                    return None
                existing_bboxes.append(bbox)
                self.generate_polygon(draw, points, value, filled=True)
                map_point_to_name = {3: 'triangle', 4: 'quadrilateral', 5: 'pentagon', 6: 'hexagon', 7: 'heptagon', 8: 'octagon'}
                name = map_point_to_name[nb_points]
                return [(bbox, name, value, z_index)]
            
            elif 'X' in shape_type:
                if min(w, h) < 4:
                    return None
                bbox, existing_bboxes, z_index = self._generate_random_bbox(w, h, squared=True, min_w=3, min_h=3, max_w=w, max_h=h, existing_bboxes=existing_bboxes)
                self.generate_X(draw, bbox, value)
                bbox_lines = [bbox, bbox]
                return [(bbox, 'X', value, z_index), (bbox_lines[0], 'line', value, z_index), (bbox_lines[1], 'line', value, z_index)]

            elif shape_type == 'L':
                # directions: 0 to 7 (left, up-left, up, up-right, right, down-right, down, down-left)
                direction1 = random.randint(0, 7)
                direction2 = (direction1 + random.choice([-2, 2])) % 8
                if direction1 % 4 == 0:
                    line1_size = random.randint(2, max(2, w))
                    line2_size = random.randint(2, max(2, h))
                    while line1_size - line2_size > max(line1_size, line2_size) // 2 or line2_size - line1_size > max(line1_size, line2_size) // 2:
                        line1_size = random.randint(2, max(2, w))
                        line2_size = random.randint(2, max(2, h))
                elif direction1 % 4 == 2:
                    line1_size = random.randint(2, max(2, h))
                    line2_size = random.randint(2, max(2, w))
                    while line1_size - line2_size > max(line1_size, line2_size) // 2 or line2_size - line1_size > max(line1_size, line2_size) // 2:
                        line1_size = random.randint(2, max(2, h))
                        line2_size = random.randint(2, max(2, w))
                else:
                    line1_size = random.randint(2, min(w, h))
                    line2_size = random.randint(2, min(w, h))
                    while line1_size - line2_size > max(line1_size, line2_size) // 2 or line2_size - line1_size > max(line1_size, line2_size) // 2:
                        line1_size = random.randint(2, min(w, h))
                        line2_size = random.randint(2, min(w, h))
                x_start = random.randint(0, w - line1_size if direction1 in [0, 7, 1] else line1_size if direction1 in [3, 4, 5] else w - 1 - line2_size)
                y_start = random.randint(0, h - line2_size if direction1 in [1, 2, 3] else line2_size if direction1 in [5, 6, 7] else h - 1 - line1_size)
                x_corner = x_start + int(line1_size * np.cos(np.pi / 4 * direction1))
                y_corner = y_start - int(line1_size * np.sin(np.pi / 4 * direction1))
                x_end = x_corner + int(line2_size * np.cos(np.pi / 4 * direction2))
                y_end = y_corner - int(line2_size * np.sin(np.pi / 4 * direction2))
                if not (0 <= x_end < w and 0 <= y_end < h):
                    return None
                points = [(x_start, y_start), (x_corner, y_corner), (x_end, y_end)]
                line_width = random.randint(1, 2 if min(w, h) >= 4 else 1)
                xs = [p[0] for p in points]
                ys = [p[1] for p in points]
                bbox = [min(xs), min(ys), max(xs) + 1, max(ys) + 1]
                real_bbox = self._compute_actual_bbox(bbox, w, h)
                if bbox[2] - bbox[0] < 2 or bbox[3] - bbox[1] < 2 and self._compute_overlap(bbox, real_bbox) < 0.8:
                    return None
                bbox = real_bbox
                z_index = self._compute_z_index(bbox, existing_bboxes)
                existing_bboxes.append(bbox)
                self.generate_L(draw, points, 1, value)
                bbox_lines = [
                    self._compute_actual_bbox([min(x_start, x_corner), min(y_start, y_corner), max(x_start, x_corner) + 1, max(y_start, y_corner) + 1], w, h),
                    self._compute_actual_bbox([min(x_corner, x_end), min(y_corner, y_end), max(x_corner, x_end) + 1, max(y_corner, y_end) + 1], w, h)
                ]
                return [(bbox, 'L', value, z_index), (bbox_lines[0], 'line', value, z_index), (bbox_lines[1], 'line', value, z_index)]

            elif 'L_rect' in shape_type:
                if min(w, h) < 4:
                    return None
                bbox, existing_bboxes, z_index = self._generate_random_bbox(w, h, squared=False, min_w=2, min_h=2, max_w=w, max_h=h, existing_bboxes=existing_bboxes)
                w1, h1 = bbox[2] - bbox[0], bbox[3] - bbox[1]
                if w1 < h1:
                    h2 = w1
                    h4 = h1 - w1
                    w4 = w1
                    h3 = w1
                    x4 = bbox[0]    
                    right = random.choice([True, False])
                    if right:
                        w2 = random.randint(1, w - bbox[2])
                        x2 = bbox[2]
                        x3 = bbox[0]
                    else:
                        w2 = random.randint(1, bbox[0])
                        x2 = bbox[0] - w2
                        x3 = bbox[0] - w2
                    w3 = w2 + w1
                    top = random.choice([True, False])
                    if top:
                        y2 = bbox[1]
                        y3 = bbox[1]
                        y4 = bbox[1] + w1
                    else:
                        y2 = bbox[3] - h2
                        y3 = bbox[3] - w1
                        y4 = bbox[1]
                elif w1 > h1:
                    w2 = h1
                    w4 = w1 - h1
                    h4 = h1
                    w3 = h1
                    y4 = bbox[1]
                    top = random.choice([True, False])
                    if top:
                        h2 = random.randint(1, bbox[1])
                        y2 = bbox[1] - h2
                        y3 = bbox[1] - h2
                    else:
                        h2 = random.randint(1, h - bbox[3])
                        y2 = bbox[3]
                        y3 = bbox[1]
                    h3 = h2 + h1
                    right = random.choice([True, False])
                    if right:
                        x2 = bbox[2] - w2
                        x3 = bbox[2] - w2
                        x4 = bbox[0]
                    else:
                        x2 = bbox[0]
                        x3 = bbox[0]
                        x4 = bbox[0] + h1
                else:
                    return None  # skip square L_rect
                bbox2 = [x2, y2, x2 + w2, y2 + h2]
                bbox2 = self._compute_actual_bbox(bbox2, w, h)
                # Check overlaps
                if not self._has_acceptable_overlap(bbox2, existing_bboxes, 0.22):
                    return None
                z_index = self._compute_z_index(bbox, existing_bboxes)
                bbox3 = [x3, y3, x3 + w3, y3 + h3]
                bbox3 = self._compute_actual_bbox(bbox3, w, h)
                bbox4 = [x4, y4, x4 + w4, y4 + h4]
                bbox4 = self._compute_actual_bbox(bbox4, w, h)
                existing_bboxes.append(bbox2)
                L_rect_bbox = self._combine_bboxes(bbox, bbox2)
                # existing_bboxes.append(L_rect_bbox)
                self.generate_rectangle(draw, bbox, value, filled=True)
                self.generate_rectangle(draw, bbox2, value, filled=True)
                return [(L_rect_bbox, 'L_rect', value, z_index), (bbox, 'rectangle', value, z_index), (bbox2, 'rectangle', value, z_index), (bbox3, 'rectangle', value, z_index), (bbox4, 'rectangle', value, z_index)]
        except Exception as e:
            # If shape generation fails, return empty list
            return None
        
        return None
    
    def generate_sample(self):
        """Generate a single training sample"""
        # Random dimensions (with minimum size constraint)
        # w = random.randint(self.min_size, self.max_size)
        # h = random.randint(self.min_size, self.max_size)
        # less probability for smaller sizes
        size_probs = [i for i in range(2, self.max_size + 1)]
        size_probs = [p / sum(size_probs) for p in size_probs]
        w = np.random.choice(range(2, self.max_size + 1), p=size_probs)
        h = np.random.choice(range(2, self.max_size + 1), p=size_probs)
        w = int(w)
        h = int(h)
        # Background color (mostly 0, sometimes random)
        bg_color = 0 if random.random() > 0.08 else random.randint(*self.values_range)
        existing_colors = [bg_color]
        # Create image with PIL for easy drawing
        img = Image.new('L', (w, h), bg_color)
        draw = ImageDraw.Draw(img)
        
        # Convert to numpy for noise addition
        img_array = np.array(img, dtype=np.float32)

        # Add background noise 10% chance (subtle)
        if random.random() < 0.1 and w * h > 5:
            same_color = bool(random.random() < 0.5)
            noise, mask = self._generate_random_noise_matrix(w, h, bg_color, same_color)
            img_array = np.clip(img_array * mask + noise, 0, 9)
            # Round to nearest integer
            img_array = np.round(img_array)
        
        # Convert back to PIL for shape drawing
        img = Image.fromarray(img_array.astype(np.uint8))
        draw = ImageDraw.Draw(img)
        
        # Add random number of shapes (1-5) with overlap checking
        num_shapes = random.randint(1, max(1, min(5, (w * h) // 20)))
        shapes_data = []
        max_attempts = 3  # Maximum attempts to place each shape
        existing_bboxes = []
        for shape_idx in range(num_shapes):
            placed = False
            for _ in range(max_attempts):
                list_value_tuples = self.add_random_shape(img_array, draw, w, h, bg_color, existing_bboxes, existing_colors)
                for value_tuple in list_value_tuples or []:
                    if not value_tuple:
                        continue
                    bbox, shape_class, value, z_index = value_tuple
                    shapes_data.append({
                        'bbox': bbox,
                        'class': shape_class,
                        'color': value,
                        'z_index': z_index
                    })
                    placed = True
            if placed:
                break
            # If we couldn't place the shape after max_attempts, just skip it
        
        # Convert back to numpy
        img_array = np.array(img, dtype=np.float32)
        
        # Add final noise layer (5% chance)
        if random.random() < 0.05 and w * h > 5:
            if w * h <= 7:
                pass  # skip noise for very small images
            same_color = bool(random.random() < 0.5)
            noise, mask = self._generate_random_noise_matrix(w, h, bg_color, same_color)
            img_array = np.clip(img_array * mask + noise, 0, 9)
            # Round to nearest integer
            img_array = np.round(img_array)
        
        # Pad to max_size x max_size
        padded = np.full((self.max_size, self.max_size), self.padding_value, dtype=np.float32)
        padded[:h, :w] = img_array
        
        # Matrix bounding box (the actual content area) - add as ground truth
        matrix_bbox = [0, 0, w, h]
        
        # Add the matrix itself as a ground truth object
        shapes_data.insert(0, {
            'bbox': matrix_bbox,
            'class': 'rectangle',
            'color': bg_color,  # Background color
            'z_index': 0
        })

        return padded, matrix_bbox, shapes_data


def create_dataset(output_dir, num_samples=1000, train_split=0.8):
    """Create a complete dataset for object detection training"""
    
    # Create directory structure
    output_path = Path(output_dir)
    for split in ['train', 'val']:
        (output_path / split / 'images').mkdir(parents=True, exist_ok=True)
        (output_path / split / 'labels').mkdir(parents=True, exist_ok=True)
    
    generator = ShapeGenerator()
    
    # Generate samples
    num_train = int(num_samples * train_split)
    
    print(f"Generating {num_samples} samples...")
    print(f"Train: {num_train}, Val: {num_samples - num_train}")
    
    # Keep track of all classes
    all_classes = set()
    max_z_index = 0
    for i in range(num_samples):
        split = 'train' if i < num_train else 'val'
        
        # Generate sample
        image, matrix_bbox, shapes = generator.generate_sample()
        
        # Save image as numpy array (you can also save as PNG if preferred)
        img_path = output_path / split / 'images' / f'sample_{i:06d}.npy'
        np.save(img_path, image)
        
        # Prepare annotations in YOLO format
        # Format: class x_center y_center width height (all normalized)
        yolo_annotations = []
        
        for shape in shapes:
            bbox = shape['bbox']
            class_name = shape['class']
            color = shape.get('color', 0)
            z_index = shape.get('z_index', 0)
            all_classes.add(class_name)
            max_z_index = max(max_z_index, z_index)

            # Normalize coordinates (relative to 30x30)
            x_center = (bbox[0] + bbox[2]) / 2.0 / 30.0
            y_center = (bbox[1] + bbox[3]) / 2.0 / 30.0
            width = (bbox[2] - bbox[0]) / 30.0
            height = (bbox[3] - bbox[1]) / 30.0
            
            yolo_annotations.append({
                'class': class_name,
                'bbox_normalized': [x_center, y_center, width, height],
                'bbox_absolute': bbox,
                'color': color,
                'z_index': z_index
            })
        
        # Save annotations as JSON (easier to parse with class names)
        anno_path = output_path / split / 'labels' / f'sample_{i:06d}.json'
        with open(anno_path, 'w') as f:
            json.dump({
                'image_shape': [30, 30],
                'matrix_bbox': matrix_bbox,
                'shapes': yolo_annotations
            }, f, indent=2)
        
        if (i + 1) % 100 == 0:
            print(f"Generated {i + 1}/{num_samples} samples")

    # Save class names
    class_names = sorted(list(all_classes))
    with open(output_path / 'classes.txt', 'w') as f:
        for class_name in class_names:
            f.write(f"{class_name}\n")
    
    # Save dataset info
    dataset_info = {
        'num_samples': num_samples,
        'train_samples': num_train,
        'val_samples': num_samples - num_train,
        'image_size': [30, 30],
        'num_classes': len(class_names),
        'classes': class_names,
        'padding_value': -1,
        'color_range': [0, 9],
        'z_index_range': [0, max_z_index]
    }
    
    with open(output_path / 'dataset_info.json', 'w') as f:
        json.dump(dataset_info, f, indent=2)
    
    print(f"\nDataset created successfully!")
    print(f"Location: {output_path}")
    print(f"Classes ({len(class_names)}): {', '.join(class_names)}")
    print(f"\nDataset created successfully!")
    print(f"Location: {output_path}")
    print(f"Classes ({len(class_names)}): {', '.join(class_names)}")
    print(f"\nDataset structure:")
    print(f"  {output_dir}/")
    print(f"    ├── train/")
    print(f"    │   ├── images/")
    print(f"    │   └── labels/")
    print(f"    ├── val/")
    print(f"    │   ├── images/")
    print(f"    │   └── labels/")
    print(f"    ├── classes.txt")
    print(f"    └── dataset_info.json")




if __name__ == "__main__":
    # Generate dataset
    create_dataset(
        output_dir='shape_detection_dataset',
        num_samples=120000,
        train_split=0.8
    )
    
    print("\nTo load the dataset:")
    print("  image = np.load('shape_detection_dataset/train/images/sample_000000.npy')")
    print("  with open('shape_detection_dataset/train/labels/sample_000000.json') as f:")
    print("      annotations = json.load(f)")