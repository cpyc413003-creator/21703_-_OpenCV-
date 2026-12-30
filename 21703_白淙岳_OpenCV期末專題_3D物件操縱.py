import math
import random
import time
import cv2
import cvzone
from cvzone.HandTrackingModule import HandDetector
import numpy as np

FRAME_W, FRAME_H = 1280, 720

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_W)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_H)
cap.set(cv2.CAP_PROP_FPS, 30)

time.sleep(1)
for _ in range(5):
    cap.read()

detector = HandDetector(detectionCon=0.55, minTrackCon=0.5, maxHands=2)

LIGHT_DIR = np.array([-0.55, -0.65, 0.52], dtype=float)
LIGHT_DIR /= np.linalg.norm(LIGHT_DIR)


def draw_idle_breathing_hint(img, curr_time, idle_duration):
    text = "Hold [I] for Controls   |   Press [Q] to Quit"
    h, w, _ = img.shape

    fade_in = min(1.0, idle_duration / 0.5)
    pulse = 0.5 + 0.5 * math.sin(curr_time * 6.5)
    alpha = fade_in * (0.12 + 0.85 * pulse)
    if alpha <= 0.05:
        return

    font = cv2.FONT_HERSHEY_PLAIN
    font_scale = 1.45
    thickness = 2
    (tw, th), _ = cv2.getTextSize(text, font, font_scale, thickness)

    pad_x, pad_y = 22, 10
    box_w = tw + pad_x * 2
    box_h = th + pad_y * 2
    bx1 = (w - box_w) // 2
    by1 = 104  
    bx2 = bx1 + box_w
    by2 = by1 + box_h

    overlay = img.copy()
    cv2.rectangle(overlay, (bx1, by1), (bx2, by2), (18, 22, 28), -1)
    cv2.rectangle(overlay, (bx1, by1), (bx2, by2), (0, 235, 255), 1, lineType=cv2.LINE_AA)
    cv2.putText(
        overlay,
        text,
        (bx1 + pad_x, by1 + pad_y + th),
        font,
        font_scale,
        (235, 252, 255),
        thickness,
        lineType=cv2.LINE_AA,
    )

    cv2.addWeighted(overlay, alpha, img, 1.0 - alpha, 0, img)

class Object3D:

    def __init__(self, shape_type, x, y, scale=65, angle_x=0.45, angle_y=0.55, angle_z=0.0):
        self.shape_type = shape_type
        self.x = x
        self.y = y
        self.scale = scale
        self.angle_x = angle_x
        self.angle_y = angle_y
        self.angle_z = angle_z
        self.projected_points = []
        self.float_phase = random.uniform(0, 2 * math.pi)
        self.float_offset_y = 0.0

        if shape_type == "Cube":
            self.base_color = np.array([255, 175, 0])
            self.vertices = np.array([
                [-1, -1, -1],
                [1, -1, -1],
                [1, 1, -1],
                [-1, 1, -1],
                [-1, -1, 1],
                [1, -1, 1],
                [1, 1, 1],
                [-1, 1, 1],
            ])
            self.faces = [
                [0, 1, 2, 3],
                [4, 5, 6, 7],
                [0, 1, 5, 4],
                [2, 3, 7, 6],
                [1, 2, 6, 5],
                [0, 3, 7, 4],
            ]
        elif shape_type == "Tetra":
            self.base_color = np.array([0, 160, 255])
            self.vertices = np.array([
                [1, 1, 1],
                [-1, -1, 1],
                [-1, 1, -1],
                [1, -1, -1],
            ])
            self.faces = [
                [0, 1, 2],
                [0, 1, 3],
                [0, 2, 3],
                [1, 2, 3],
            ]
        elif shape_type == "Octa":
            self.base_color = np.array([225, 95, 255]) 
            self.vertices = np.array([
                [0, 1.4, 0],
                [0, -1.4, 0],
                [1, 0, 1],
                [-1, 0, 1],
                [-1, 0, -1],
                [1, 0, -1],
            ])
            self.faces = [
                [0, 2, 3],
                [0, 3, 4],
                [0, 4, 5],
                [0, 5, 2],
                [1, 2, 3],
                [1, 3, 4],
                [1, 4, 5],
                [1, 5, 2],
            ]
        elif shape_type == "Pyramid":
            self.base_color = np.array([75, 225, 95])
            self.vertices = np.array([
                [0, -1.3, 0],
                [-1, 1, -1],
                [1, 1, -1],
                [1, 1, 1],
                [-1, 1, 1],
            ])
            self.faces = [
                [0, 1, 2],
                [0, 2, 3],
                [0, 3, 4],
                [0, 4, 1],
                [1, 2, 3, 4],
            ]
        elif shape_type == "Prism":
            self.base_color = np.array([0, 230, 235]) 
            self.vertices = np.array([
                [0, -1.1, -1.1],
                [-1.0, 0.9, -1.1],
                [1.0, 0.9, -1.1],
                [0, -1.1, 1.1],
                [-1.0, 0.9, 1.1],
                [1.0, 0.9, 1.1],
            ])
            self.faces = [
                [0, 1, 2],
                [3, 4, 5],
                [0, 1, 4, 3],
                [1, 2, 5, 4],
                [2, 0, 3, 5],
            ]
        elif shape_type == "Diamond":
            self.base_color = np.array([105, 105, 255])
            pts = [[0, -1.45, 0], [0, 1.45, 0]]
            for i in range(5):
                ang = i * 2 * math.pi / 5
                pts.append([1.15 * math.cos(ang), 0, 1.15 * math.sin(ang)])
            self.vertices = np.array(pts)
            self.faces = []
            for i in range(5):
                curr_v = 2 + i
                next_v = 2 + (i + 1) % 5
                self.faces.append([0, curr_v, next_v])
                self.faces.append([1, curr_v, next_v])

    def update_idle_animation(self, curr_time, is_interacted=False):
        if is_interacted:
            self.float_offset_y *= 0.75
        else:
            self.float_offset_y = math.sin(curr_time * 2.5 + self.float_phase) * 7.0
            self.angle_y += 0.008

    def update_projection(self):
        rx = np.array([
            [1, 0, 0],
            [0, math.cos(self.angle_x), -math.sin(self.angle_x)],
            [0, math.sin(self.angle_x), math.cos(self.angle_x)],
        ])
        ry = np.array([
            [math.cos(self.angle_y), 0, math.sin(self.angle_y)],
            [0, 1, 0],
            [-math.sin(self.angle_y), 0, math.cos(self.angle_y)],
        ])
        rz = np.array([
            [math.cos(self.angle_z), -math.sin(self.angle_z), 0],
            [math.sin(self.angle_z), math.cos(self.angle_z), 0],
            [0, 0, 1],
        ])

        rotated_verts = []
        self.projected_points = []
        render_y = self.y + self.float_offset_y

        for v in self.vertices:
            rotated = np.dot(rz, np.dot(ry, np.dot(rx, v)))
            rotated_verts.append(rotated)
            z = 4 / (4 - rotated[2] * 0.4)
            px = int(rotated[0] * z * self.scale + self.x)
            py = int(rotated[1] * z * self.scale + render_y)
            self.projected_points.append((px, py))
        return rotated_verts

    def draw(
        self,
        img,
        is_selected=False,
        is_scaling_active=False,
        is_icon=False,
        show_debug=False,
    ):
        rotated_verts = self.update_projection()
        obj_center = np.mean(rotated_verts, axis=0)

        front_faces = []
        back_faces = []

        for idx, face in enumerate(self.faces):
            face_verts = [rotated_verts[v_idx] for v_idx in face]
            face_center = np.mean(face_verts, axis=0)
            avg_z = face_center[2]

            v1 = face_verts[1] - face_verts[0]
            v2 = face_verts[2] - face_verts[0]
            normal = np.cross(v1, v2)
            norm_len = np.linalg.norm(normal)
            if norm_len > 1e-6:
                normal /= norm_len
                if np.dot(normal, face_center - obj_center) < 0:
                    normal = -normal
            else:
                normal = np.array([0.0, 0.0, 1.0])

            view_dir = np.array([0.0, 0.0, 10.0]) - face_center
            view_dir /= np.linalg.norm(view_dir)
            facing_camera = np.dot(normal, view_dir)

            light_val = np.dot(normal, LIGHT_DIR)
            shade = 0.72 + light_val * 0.52 + max(0.0, facing_camera) * 0.22
            shade = float(np.clip(shade, 0.28, 1.48))

            if facing_camera > -0.05:
                front_faces.append((avg_z, idx, shade, light_val))
            else:
                back_faces.append((avg_z, idx))

        front_faces.sort(key=lambda item: item[0])

        face_overlay = img.copy()
        for avg_z, face_idx, shade, light_val in front_faces:
            face = self.faces[face_idx]
            pts = np.array(
                [self.projected_points[v_idx] for v_idx in face], dtype=np.int32
            )
            highlight = max(0.0, light_val) * 35.0
            face_color = np.clip(self.base_color * shade + highlight, 0, 255).astype(int)
            color_tuple = (
                int(face_color[0]),
                int(face_color[1]),
                int(face_color[2]),
            )
            cv2.fillConvexPoly(face_overlay, pts, color_tuple)

        alpha = 0.85 if is_icon else 0.76
        cv2.addWeighted(face_overlay, alpha, img, 1.0 - alpha, 0, img)

        if not is_icon and show_debug:
            for _, face_idx in back_faces:
                face = self.faces[face_idx]
                pts = np.array(
                    [self.projected_points[v_idx] for v_idx in face], dtype=np.int32
                )
                cv2.polylines(
                    img,
                    [pts],
                    isClosed=True,
                    color=(90, 90, 90),
                    thickness=1,
                    lineType=cv2.LINE_AA,
                )

        border_color = (0, 255, 0) if is_selected else (255, 255, 255)
        border_thickness = 2 if (is_selected and not is_icon) else 1
        for _, face_idx, _, _ in front_faces:
            face = self.faces[face_idx]
            pts = np.array(
                [self.projected_points[v_idx] for v_idx in face], dtype=np.int32
            )
            cv2.polylines(
                img,
                [pts],
                isClosed=True,
                color=border_color,
                thickness=border_thickness,
                lineType=cv2.LINE_AA,
            )

        if is_icon:
            return

        if show_debug:
            for pt in self.projected_points:
                if is_scaling_active:
                    cv2.circle(img, pt, 7, (0, 255, 255), -1, lineType=cv2.LINE_AA)
                else:
                    cv2.circle(img, pt, 5, (0, 0, 255), -1, lineType=cv2.LINE_AA)

        if is_selected and len(self.projected_points) > 0:
            xs = [p[0] for p in self.projected_points]
            ys = [p[1] for p in self.projected_points]
            min_x, max_x = min(xs) - 18, max(xs) + 18
            min_y, max_y = min(ys) - 18, max(ys) + 18
            box_color = (255, 255, 0) if is_scaling_active else (0, 255, 0)
            cv2.rectangle(img, (min_x, min_y), (max_x, max_y), box_color, 2)


def draw_hand_icon_index(img, cx, cy, color=(0, 255, 255)):
    cv2.rectangle(img, (cx - 16, cy - 4), (cx + 16, cy + 24), color, 2)
    cv2.rectangle(img, (cx - 14, cy - 34), (cx - 4, cy - 4), color, -1)
    for i in range(3):
        fx = cx - 1 + i * 7
        cv2.rectangle(img, (fx, cy - 11), (fx + 5, cy - 4), color, 1)
    cv2.line(img, (cx - 16, cy + 12), (cx - 24, cy + 2), color, 2)


def draw_hand_icon_fist(img, cx, cy, color=(0, 140, 255)):
    cv2.rectangle(img, (cx - 18, cy - 12), (cx + 18, cy + 20), color, 2)
    for i in range(4):
        fx = cx - 16 + i * 9
        cv2.rectangle(img, (fx, cy - 12), (fx + 7, cy + 2), color, -1)
    cv2.rectangle(img, (cx - 14, cy + 4), (cx + 10, cy + 11), (255, 255, 255), -1)


def draw_hand_icon_three(img, cx, cy, color=(255, 80, 255)):
    cv2.rectangle(img, (cx - 15, cy - 2), (cx + 15, cy + 24), color, 2)
    cv2.rectangle(img, (cx - 12, cy - 32), (cx - 4, cy - 2), color, -1)
    cv2.rectangle(img, (cx - 1, cy - 34), (cx + 7, cy - 2), color, -1)
    cv2.line(img, (cx - 15, cy + 10), (cx - 28, cy - 10), color, 4)
    p_thumb = (cx - 28, cy - 10)
    p_idx = (cx - 8, cy - 32)
    p_mid = (cx + 3, cy - 34)
    tri = np.array([p_thumb, p_idx, p_mid], dtype=np.int32)
    cv2.polylines(img, [tri], True, (255, 220, 255), 1, lineType=cv2.LINE_AA)


def draw_gesture_guide_overlay(img):
    h, w, _ = img.shape
    panel_w, panel_h = 860, 440
    px1 = (w - panel_w) // 2
    py1 = (h - panel_h) // 2 + 25
    px2 = px1 + panel_w
    py2 = py1 + panel_h

    overlay = img.copy()
    cv2.rectangle(overlay, (px1, py1), (px2, py2), (20, 24, 30), -1)
    cv2.addWeighted(overlay, 0.84, img, 0.16, 0, img)
    cv2.rectangle(img, (px1, py1), (px2, py2), (0, 255, 255), 2)

    cv2.putText(
        img,
        "GESTURE CONTROL GUIDE  (Hold [I] to View)",
        (px1 + 26, py1 + 38),
        cv2.FONT_HERSHEY_PLAIN,
        1.65,
        (0, 255, 255),
        2,
        lineType=cv2.LINE_AA,
    )
    cv2.line(img, (px1 + 20, py1 + 52), (px2 - 20, py1 + 52), (90, 110, 120), 1)

    margin = 22
    gap = 18
    card_w = (panel_w - 2 * margin - gap) // 2
    card_h = (panel_h - 68 - margin - gap) // 2

    cards = [
        (0, 0, "1. Single Index : Select & Drag", "Point at menu or object to grab & move"),
        (1, 0, "2. Fist : Place / Cancel", "Close fist to lock position or deselect"),
        (0, 1, "3. Index + 2nd Index : Scale", "Hold object + move 2nd index in/out"),
        (1, 1, "4. Index + 2nd 3-Finger : Rotate", "Hold object + twist 3-finger triangle"),
    ]

    for col, row, title, desc in cards:
        cx1 = px1 + margin + col * (card_w + gap)
        cy1 = py1 + 66 + row * (card_h + gap)
        cx2 = cx1 + card_w
        cy2 = cy1 + card_h

        cv2.rectangle(img, (cx1, cy1), (cx2, cy2), (42, 48, 56), -1)
        cv2.rectangle(img, (cx1, cy1), (cx2, cy2), (120, 140, 155), 1)

        cv2.putText(
            img,
            title,
            (cx1 + 14, cy1 + 26),
            cv2.FONT_HERSHEY_PLAIN,
            1.35,
            (255, 255, 255),
            2,
            lineType=cv2.LINE_AA,
        )
        cv2.putText(
            img,
            desc,
            (cx1 + 14, cy2 - 12),
            cv2.FONT_HERSHEY_PLAIN,
            1.05,
            (190, 210, 220),
            1,
            lineType=cv2.LINE_AA,
        )

        mid_x = (cx1 + cx2) // 2
        mid_y = (cy1 + cy2) // 2 + 4

        if col == 0 and row == 0:
            draw_hand_icon_index(img, mid_x - 45, mid_y + 8, (0, 255, 255))
            tx, ty = mid_x + 35, mid_y - 10
            cv2.circle(img, (tx, ty), 14, (0, 255, 0), 2, lineType=cv2.LINE_AA)
            cv2.circle(img, (tx, ty), 4, (0, 0, 255), -1)
            cv2.arrowedLine(
                img, (mid_x - 20, mid_y - 18), (tx - 18, ty - 4), (0, 255, 0), 2, tipLength=0.25
            )

        elif col == 1 and row == 0:
            draw_hand_icon_fist(img, mid_x - 35, mid_y + 4, (0, 165, 255))
            bx, by = mid_x + 40, mid_y
            cv2.rectangle(img, (bx - 16, by - 16), (bx + 16, by + 16), (0, 255, 0), 2)
            cv2.line(img, (bx - 8, by), (bx - 2, by + 7), (0, 255, 0), 2)
            cv2.line(img, (bx - 2, by + 7), (bx + 10, by - 7), (0, 255, 0), 2)

        elif col == 0 and row == 1:
            draw_hand_icon_index(img, mid_x - 95, mid_y + 8, (0, 255, 0))
            cv2.rectangle(img, (mid_x - 16, mid_y - 16), (mid_x + 16, mid_y + 16), (255, 190, 0), 2)
            cv2.line(img, (mid_x + 18, mid_y), (mid_x + 65, mid_y - 14), (255, 255, 0), 2)
            cv2.arrowedLine(
                img, (mid_x + 32, mid_y - 24), (mid_x + 56, mid_y - 32), (255, 255, 0), 2, tipLength=0.35
            )
            cv2.arrowedLine(
                img, (mid_x + 56, mid_y - 32), (mid_x + 32, mid_y - 24), (255, 255, 0), 2, tipLength=0.35
            )
            draw_hand_icon_index(img, mid_x + 85, mid_y + 8, (255, 255, 0))

        elif col == 1 and row == 1:
            draw_hand_icon_index(img, mid_x - 95, mid_y + 8, (0, 255, 0))
            ox, oy = mid_x - 5, mid_y - 2
            cv2.ellipse(img, (ox, oy), (24, 24), 0, 30, 310, (255, 100, 255), 2, lineType=cv2.LINE_AA)
            cv2.arrowedLine(img, (ox + 18, oy - 14), (ox + 22, oy - 6), (255, 100, 255), 2, tipLength=0.5)
            draw_hand_icon_three(img, mid_x + 85, mid_y + 10, (255, 80, 255))


def draw_index_cursor(img, pt, color=(0, 255, 255)):
    x, y = pt
    cv2.circle(img, (x, y), 10, color, 2, lineType=cv2.LINE_AA)
    cv2.circle(img, (x, y), 4, (0, 0, 255), -1, lineType=cv2.LINE_AA)
    cv2.line(img, (x - 15, y), (x - 6, y), color, 2)
    cv2.line(img, (x + 6, y), (x + 15, y), color, 2)
    cv2.line(img, (x, y - 15), (x, y - 6), color, 2)
    cv2.line(img, (x, y + 6), (x, y + 15), color, 2)


def get_joint_angle(p_base, p_mid, p_tip):
    v1 = np.array([p_mid[0] - p_base[0], p_mid[1] - p_base[1]], dtype=float)
    v2 = np.array([p_tip[0] - p_mid[0], p_tip[1] - p_mid[1]], dtype=float)
    norm1 = np.linalg.norm(v1)
    norm2 = np.linalg.norm(v2)
    if norm1 == 0 or norm2 == 0:
        return 180.0
    cos_val = np.clip(np.dot(v1, v2) / (norm1 * norm2), -1.0, 1.0)
    return math.degrees(math.acos(cos_val))


def is_single_index_gesture(hand):
    lm = hand["lmList"]
    index_straight = get_joint_angle(lm[5], lm[6], lm[8]) < 55
    middle_bent = get_joint_angle(lm[9], lm[10], lm[12]) > 45
    ring_bent = get_joint_angle(lm[13], lm[14], lm[16]) > 45
    pinky_bent = get_joint_angle(lm[17], lm[18], lm[20]) > 45
    return index_straight and middle_bent and ring_bent and pinky_bent


def is_three_finger_gesture(hand):
    lm = hand["lmList"]
    thumb = lm[4][:2]
    index = lm[8][:2]
    palm = lm[9][:2]
    wrist = lm[0][:2]
    hand_size = max(40, math.hypot(palm[0] - wrist[0], palm[1] - wrist[1]))
    thumb_idx_dist = math.hypot(thumb[0] - index[0], thumb[1] - index[1])

    index_straight = get_joint_angle(lm[5], lm[6], lm[8]) < 55
    middle_straight = get_joint_angle(lm[9], lm[10], lm[12]) < 55
    ring_bent = get_joint_angle(lm[13], lm[14], lm[16]) > 45
    pinky_bent = get_joint_angle(lm[17], lm[18], lm[20]) > 45

    return (
        index_straight
        and middle_straight
        and ring_bent
        and pinky_bent
        and thumb_idx_dist > hand_size * 0.45
    )


def is_fist_gesture(hand):
    lm = hand["lmList"]
    index_bent = get_joint_angle(lm[5], lm[6], lm[8]) > 55
    middle_bent = get_joint_angle(lm[9], lm[10], lm[12]) > 55
    ring_bent = get_joint_angle(lm[13], lm[14], lm[16]) > 45
    pinky_bent = get_joint_angle(lm[17], lm[18], lm[20]) > 45
    return index_bent and middle_bent and ring_bent and pinky_bent

ICON_ANGLES = {
    "Cube": (0.48, 0.65, 0.0),
    "Tetra": (0.35, 0.55, 0.15),
    "Octa": (0.28, 0.45, 0.0),
    "Pyramid": (0.32, 0.55, 0.0),
    "Prism": (0.42, 0.62, 0.0),
    "Diamond": (0.25, 0.40, 0.0),
}


def build_menu_items(img_w):
    names = ["Cube", "Tetra", "Octa", "Pyramid", "Prism", "Diamond", "Clear"]
    n = len(names)
    margin_x = 24
    gap = 14
    btn_y1, btn_y2 = 15, 92
    btn_w = (img_w - 2 * margin_x - (n - 1) * gap) // n
    items = []
    icons = {}
    for i, name in enumerate(names):
        x1 = margin_x + i * (btn_w + gap)
        x2 = x1 + btn_w
        items.append((name, x1, btn_y1, x2, btn_y2))
        if name != "Clear":
            cx = (x1 + x2) // 2
            cy = (btn_y1 + btn_y2) // 2
            ax, ay, az = ICON_ANGLES[name]
            icons[name] = Object3D(
                name, cx, cy, scale=19, angle_x=ax, angle_y=ay, angle_z=az
            )
    return items, icons

objects = []
selected_obj = None
is_dragging = False
is_scaling = False
is_rotating = False
prev_scale_dist = None
prev_tri_center = None
prev_tri_angle = None
cooldown_until = 0
show_debug_annotations = False
help_overlay_until = 0.0
last_object_action_time = time.time()
IDLE_THRESHOLD = 4.5
cached_w = -1
menu_items = []
menu_icons = {}
while cap.isOpened():
    success, img = cap.read()
    if not success:
        break

    img = cv2.flip(img, 1)
    h_img, w_img, _ = img.shape
    curr_time = time.time()

    if w_img != cached_w:
        cached_w = w_img
        menu_items, menu_icons = build_menu_items(w_img)
    overlay = img.copy()
    for name, x1, y1, x2, y2 in menu_items:
        if name == "Clear" and is_dragging:
            btn_color = (0, 0, 255)
        elif name == "Clear":
            btn_color = (0, 0, 180)
        else:
            btn_color = (55, 55, 55)
        cv2.rectangle(overlay, (x1, y1), (x2, y2), btn_color, -1)
    cv2.addWeighted(overlay, 0.45, img, 0.55, 0, img)
    for name, x1, y1, x2, y2 in menu_items:
        cv2.rectangle(img, (x1, y1), (x2, y2), (255, 255, 255), 2)
        if name == "Clear":
            cx = (x1 + x2) // 2
            cy = (y1 + y2) // 2
            r = 16
            cv2.line(
                img, (cx - r, cy - r), (cx + r, cy + r), (255, 255, 255), 3
            )
            cv2.line(
                img, (cx + r, cy - r), (cx - r, cy + r), (255, 255, 255), 3
            )
        else:
            menu_icons[name].draw(img, is_icon=True)

    hands, img = detector.findHands(
        img, draw=show_debug_annotations, flipType=False
    )

    status_msgs = []
    is_scaling = False
    is_rotating = False
    had_object_action = False 

    if hands:
        if show_debug_annotations:
            for hand in hands:
                for idx, lm in enumerate(hand["lmList"]):
                    cv2.putText(
                        img,
                        str(idx),
                        (lm[0] + 5, lm[1] - 5),
                        cv2.FONT_HERSHEY_PLAIN,
                        1.0,
                        (255, 255, 0),
                        1,
                    )

        drag_hand = None
        aux_hand = None

        if len(hands) == 1:
            drag_hand = hands[0]
        elif len(hands) == 2:
            if selected_obj is not None:
                d0 = math.hypot(
                    hands[0]["lmList"][8][0] - selected_obj.x,
                    hands[0]["lmList"][8][1] - selected_obj.y,
                )
                d1 = math.hypot(
                    hands[1]["lmList"][8][0] - selected_obj.x,
                    hands[1]["lmList"][8][1] - selected_obj.y,
                )
                if d0 <= d1:
                    drag_hand, aux_hand = hands[0], hands[1]
                else:
                    drag_hand, aux_hand = hands[1], hands[0]
            else:
                drag_hand = hands[0]
        if drag_hand is not None:
            lm = drag_hand["lmList"]
            index_tip = tuple(lm[8][:2])
            cursor_col = (0, 255, 0) if is_dragging else (0, 255, 255)
            draw_index_cursor(img, index_tip, color=cursor_col)

            if is_fist_gesture(drag_hand):
                if is_dragging:
                    is_dragging = False
                    cooldown_until = curr_time + 0.35
                    had_object_action = True
                    status_msgs.append("Fist -> Placed")
                elif curr_time > cooldown_until and selected_obj is not None:
                    selected_obj = None
                    had_object_action = True
                    status_msgs.append("Fist -> Unlocked")

            elif is_dragging and selected_obj is not None:
                ix, iy = index_tip
                selected_obj.x = ix
                selected_obj.y = iy
                had_object_action = True

                _, cx1, cy1, cx2, cy2 = menu_items[-1]
                if (
                    cx1 < ix < cx2
                    and cy1 < iy < cy2
                    and curr_time > cooldown_until
                ):
                    objects.remove(selected_obj)
                    selected_obj = None
                    is_dragging = False
                    cooldown_until = curr_time + 0.45
                    status_msgs.append("Deleted Object!")
                else:
                    status_msgs.append(f"Dragging: {selected_obj.shape_type}")

            elif (
                is_single_index_gesture(drag_hand)
                and curr_time > cooldown_until
            ):
                ix, iy = index_tip
                if iy < 105:
                    for name, x1, y1, x2, y2 in menu_items:
                        if x1 < ix < x2 and y1 < iy < y2:
                            if name == "Clear":
                                objects.clear()
                                selected_obj = None
                            else:
                                ax, ay, az = ICON_ANGLES[name]
                                new_obj = Object3D(
                                    name, ix, iy, scale=65, angle_x=ax, angle_y=ay, angle_z=az
                                )
                                objects.append(new_obj)
                                selected_obj = new_obj
                                is_dragging = True
                            had_object_action = True
                            cooldown_until = curr_time + 0.35
                            break
                else:
                    for obj in reversed(objects):
                        visual_y = obj.y + obj.float_offset_y
                        if (
                            math.hypot(ix - obj.x, iy - visual_y)
                            < obj.scale + 30
                        ):
                            obj.y = visual_y
                            obj.float_offset_y = 0.0
                            selected_obj = obj
                            is_dragging = True
                            had_object_action = True
                            status_msgs.append(f"Dragging: {obj.shape_type}")
                            break
        if aux_hand is not None and selected_obj is not None:
            if is_fist_gesture(aux_hand):
                is_dragging = False
                selected_obj = None
                prev_scale_dist = None
                prev_tri_center = None
                prev_tri_angle = None
                had_object_action = True
                status_msgs.append("Aux Fist -> Unlocked")

            elif is_three_finger_gesture(aux_hand):
                is_rotating = True
                had_object_action = True
                prev_scale_dist = None
                status_msgs.append("3-Finger Rotating")
                r_lm = aux_hand["lmList"]
                r_thumb = tuple(r_lm[4][:2])
                r_index = tuple(r_lm[8][:2])
                r_middle = tuple(r_lm[12][:2])

                tri_cx = (r_thumb[0] + r_index[0] + r_middle[0]) // 3
                tri_cy = (r_thumb[1] + r_index[1] + r_middle[1]) // 3
                tri_pts = np.array(
                    [r_thumb, r_index, r_middle], dtype=np.int32
                )

                tri_overlay = img.copy()
                cv2.fillConvexPoly(tri_overlay, tri_pts, (255, 0, 255))
                cv2.addWeighted(tri_overlay, 0.3, img, 0.7, 0, img)
                cv2.polylines(
                    img, [tri_pts], isClosed=True, color=(255, 0, 255), thickness=2
                )
                for pt in [r_thumb, r_index, r_middle]:
                    cv2.circle(img, pt, 6, (255, 180, 255), -1)
                cv2.circle(img, (tri_cx, tri_cy), 6, (255, 0, 255), -1)

                curr_tri_angle = math.atan2(
                    r_index[1] - tri_cy, r_index[0] - tri_cx
                )
                if prev_tri_angle is not None:
                    d_angle = curr_tri_angle - prev_tri_angle
                    if d_angle > math.pi:
                        d_angle -= 2 * math.pi
                    elif d_angle < -math.pi:
                        d_angle += 2 * math.pi
                    selected_obj.angle_z += d_angle * 1.4
                prev_tri_angle = curr_tri_angle

                if prev_tri_center is not None:
                    dx = tri_cx - prev_tri_center[0]
                    dy = tri_cy - prev_tri_center[1]
                    if abs(dx) > 1:
                        selected_obj.angle_y += dx * 0.03
                    if abs(dy) > 1:
                        selected_obj.angle_x -= dy * 0.03
                prev_tri_center = (tri_cx, tri_cy)

            elif is_single_index_gesture(aux_hand):
                is_scaling = True
                had_object_action = True
                prev_tri_center = None
                prev_tri_angle = None
                status_msgs.append("Index Scaling")

                aux_idx = tuple(aux_hand["lmList"][8][:2])
                draw_index_cursor(img, aux_idx, color=(255, 255, 0))

                visual_y = selected_obj.y + selected_obj.float_offset_y
                curr_dist = math.hypot(
                    aux_idx[0] - selected_obj.x, aux_idx[1] - visual_y
                )
                if prev_scale_dist is not None:
                    diff = curr_dist - prev_scale_dist
                    selected_obj.scale = max(
                        25, min(260, selected_obj.scale + diff * 0.55)
                    )
                prev_scale_dist = curr_dist

                cv2.line(
                    img,
                    aux_idx,
                    (int(selected_obj.x), int(visual_y)),
                    (255, 255, 0),
                    2,
                )
            else:
                prev_scale_dist = None
                prev_tri_center = None
                prev_tri_angle = None
        else:
            prev_scale_dist = None
            prev_tri_center = None
            prev_tri_angle = None
    else:
        prev_scale_dist = None
        prev_tri_center = None
        prev_tri_angle = None
    if had_object_action:
        last_object_action_time = curr_time
    for obj in objects:
        is_sel = obj == selected_obj
        is_being_manipulated = is_sel and (
            is_dragging or is_scaling or is_rotating
        )
        obj.update_idle_animation(curr_time, is_interacted=is_being_manipulated)
        obj.draw(
            img,
            is_selected=is_sel,
            is_scaling_active=(is_sel and is_scaling),
            show_debug=show_debug_annotations,
        )

    if show_debug_annotations:
        base_status = " | ".join(status_msgs) if status_msgs else "Mode: Ready"
        mode_text = f"{base_status}  [F: Debug ON]"
        cv2.putText(
            img,
            mode_text,
            (24, h_img - 20),
            cv2.FONT_HERSHEY_PLAIN,
            1.55,
            (0, 255, 255),
            2,
        )
    if curr_time < help_overlay_until:
        draw_gesture_guide_overlay(img)
    else:
        idle_elapsed = curr_time - last_object_action_time
        if idle_elapsed > IDLE_THRESHOLD:
            draw_idle_breathing_hint(img, curr_time, idle_elapsed - IDLE_THRESHOLD)

    cv2.imshow("3D Hand Interaction - Floating AR", img)
    key = cv2.waitKey(1) & 0xFF
    if key == ord("q"):
        break
    elif key in (ord("f"), ord("F")):
        show_debug_annotations = not show_debug_annotations
    elif key in (ord("i"), ord("I")):
        help_overlay_until = time.time() + 0.38

cap.release()
cv2.destroyAllWindows()

