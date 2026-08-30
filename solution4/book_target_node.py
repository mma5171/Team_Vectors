from collections import deque
import math
import os
import cv2
from cv_bridge import CvBridge
from geometry_msgs.msg import PointStamped, Twist
import message_filters
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import QoSProfile, QoSReliabilityPolicy, QoSDurabilityPolicy, QoSHistoryPolicy
from sensor_msgs.msg import Image, LaserScan, Imu
from std_msgs.msg import String
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint


class BookTargetNode(Node):

    def __init__(self):
        super().__init__(
            'book_target_node',
            parameter_overrides=[Parameter('use_sim_time', Parameter.Type.BOOL, True)],
        )

        if not self.has_parameter('use_sim_time'):
            self.declare_parameter('use_sim_time', True)
        else:
            self.set_parameters([Parameter('use_sim_time', Parameter.Type.BOOL, True)])

        # 1. Read Launch Parameters
        self.declare_parameter('shelf_column_number', None)
        self.declare_parameter('book_colour', None)

        raw_shelf = self.get_parameter('shelf_column_number').value
        raw_colour = self.get_parameter('book_colour').value

        if raw_shelf is None or raw_colour is None:
            self.get_logger().error(
                "[STEP 0] Missing required parameters: 'shelf_column_number' or 'book_colour'!"
            )
            return

        self.shelf_column_number = str(raw_shelf)
        self.book_colour = str(raw_colour)

        # Sequential state flags
        self.arms_ready = False
        self.localization_done = False
        self.rotation_state = 'not_started'  # 'not_started' -> 'waiting_for_imu' -> 'rotating' -> 'done'
        self.processing_complete = False
        self.column_image_saved = False  # Ensures Image Output 1 executes only once

        self.table_position = 'unknown'
        self.target_column_box = None  # Stores (x, y, w, h) of target column number once found

        # Base rotation state
        self.current_yaw = None
        self.rotation_start_yaw = None
        self.rotation_direction = None
        self.shelf_reference_depth = None
        self.shelf_edge_count = 0
        self.ROTATE_SPEED = 0.5
        self.SHELF_EDGE_DEPTH_JUMP = 2.0

        self.get_logger().info(
            f"[STEP 0] Parameters Loaded -> Column: '{self.shelf_column_number}', Color: '{self.book_colour}'"
        )

        # 2. Setup Vision Resources
        self.bridge = CvBridge()
        self.digit_templates = self._generate_digit_templates()
        self.get_logger().info('[STEP 0] Multi-font OCR digit templates initialized successfully.')

        self.color_ranges = {
            'red': [
                ((0, 100, 100), (10, 255, 255)),
                ((160, 100, 100), (180, 255, 255)),
            ],
            'blue': [((100, 100, 100), (140, 255, 255))],
            'green': [((40, 50, 50), (80, 255, 255))],
        }

        # 3. Setup Publishers (Only 3D target coordinates published)
        self.point_pub = self.create_publisher(PointStamped, '/detected_book_pose', 10)
        self.arm_left_pub = self.create_publisher(JointTrajectory, '/arm_left_controller/joint_trajectory', 10)
        self.arm_right_pub = self.create_publisher(JointTrajectory, '/arm_right_controller/joint_trajectory', 10)
        self.cmd_vel_pub = self.create_publisher(Twist, '/cmd_vel', 10)

        # 4. Setup Synchronized Camera Subscribers
        camera_qos = QoSProfile(
            reliability=QoSReliabilityPolicy.BEST_EFFORT,
            durability=QoSDurabilityPolicy.VOLATILE,
            history=QoSHistoryPolicy.KEEP_LAST,
            depth=10,
        )

        self.colour_sub = message_filters.Subscriber(
            self, Image, '/head_front_camera/head_front_camera/color/image_raw', qos_profile=camera_qos
        )
        self.depth_sub = message_filters.Subscriber(
            self, Image, '/head_front_camera/head_front_camera/depth/image_rect_raw', qos_profile=camera_qos
        )

        self.ts = message_filters.ApproximateTimeSynchronizer(
            [self.colour_sub, self.depth_sub], queue_size=10, slop=0.1
        )
        self.ts.registerCallback(self.rgbd_callback)

        # 5. LiDAR Subscriber
        lidar_qos = QoSProfile(
            reliability=QoSReliabilityPolicy.RELIABLE,
            durability=QoSDurabilityPolicy.VOLATILE,
            history=QoSHistoryPolicy.KEEP_LAST,
            depth=10,
        )

        self.front_scan = None
        self.LIDAR_SAMPLE_COUNT = 5
        self.front_scan_history = deque(maxlen=self.LIDAR_SAMPLE_COUNT)
        self.front_sub = self.create_subscription(
            LaserScan, '/scan_front_raw', self.front_scan_callback, lidar_qos
        )

        # 6. IMU Subscriber
        imu_qos = QoSProfile(
            reliability=QoSReliabilityPolicy.RELIABLE,
            durability=QoSDurabilityPolicy.VOLATILE,
            history=QoSHistoryPolicy.KEEP_LAST,
            depth=10,
        )
        self.imu_sub = self.create_subscription(
            Imu, '/base_imu', self.imu_callback, imu_qos
        )

        self.arm_timer = self.create_timer(1.0, self._arm_init_callback)

        self.get_logger().info(
            '[STEP 0] Node initialized. Terminal logging enabled for saved images (no path topics published).'
        )

    # ==========================================
    # STEP 1: ARM INITIALIZATION MODULE
    # ==========================================
    def _arm_init_callback(self):
        self.arm_timer.cancel()
        self.get_logger().info('[STEP 1] Moving arms to initial clear position...')
        self.send_arm_trajectories()
        self.arms_ready = True
        self.get_logger().info('[STEP 1] Arms sent. Vision detection unlocked.')

    def send_arm_trajectories(self):
        now = self.get_clock().now().to_msg()

        msg_left = JointTrajectory()
        msg_left.header.stamp = now
        msg_left.joint_names = [
            'arm_left_1_joint', 'arm_left_2_joint', 'arm_left_3_joint',
            'arm_left_4_joint', 'arm_left_5_joint', 'arm_left_6_joint', 'arm_left_7_joint'
        ]
        pt_left = JointTrajectoryPoint()
        pt_left.positions = [0.0, 2.0, 0.0, -2.3, 0.0, 2.0, 0.0]
        pt_left.time_from_start.sec = 3
        msg_left.points = [pt_left]
        self.arm_left_pub.publish(msg_left)

        msg_right = JointTrajectory()
        msg_right.header.stamp = now
        msg_right.joint_names = [
            'arm_right_1_joint', 'arm_right_2_joint', 'arm_right_3_joint',
            'arm_right_4_joint', 'arm_right_5_joint', 'arm_right_6_joint', 'arm_right_7_joint'
        ]
        pt_right = JointTrajectoryPoint()
        pt_right.positions = [0.0, 2.0, 0.0, -2.3, 0.0, 2.0, 0.0]
        pt_right.time_from_start.sec = 3
        msg_right.points = [pt_right]
        self.arm_right_pub.publish(msg_right)

        self.get_logger().info('[STEP 1] Arm trajectory commands published.')

    # ==========================================
    # STEP 2: RGB VISION RECOGNITION MODULE
    # ==========================================
    def _detect_red_box_vision(self, frame):
        self.get_logger().info(
            '[STEP 2 - RGB Detection] Scanning frame for Red Box contours...',
            throttle_duration_sec=3.0
        )

        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        lower_red1 = np.array([0, 120, 70])
        upper_red1 = np.array([10, 255, 255])
        lower_red2 = np.array([170, 120, 70])
        upper_red2 = np.array([180, 255, 255])

        mask = cv2.inRange(hsv, lower_red1, upper_red1) | cv2.inRange(hsv, lower_red2, upper_red2)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        if not contours:
            return False

        largest_contour = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(largest_contour)

        if area > 800:
            M = cv2.moments(largest_contour)
            if M['m00'] > 0:
                box_cx = int(M['m10'] / M['m00'])
                box_cy = int(M['m01'] / M['m00'])
                img_w = frame.shape[1]

                bgr_pixel = frame[box_cy, box_cx]
                r_val, g_val, b_val = int(bgr_pixel[2]), int(bgr_pixel[1]), int(bgr_pixel[0])
                norm_offset = (box_cx - (img_w / 2.0)) / (img_w / 2.0)

                self.get_logger().info(
                    f"[STEP 2 - RGB Detection] Red Box Found! Area: {area:.0f}px | Center Pixel: ({box_cx}, {box_cy}) | "
                    f"Sampled RGB: ({r_val}, {g_val}, {b_val}) | Offset: {norm_offset:+.2f}",
                    throttle_duration_sec=2.0
                )

                if abs(norm_offset) < 0.6:
                    return True
        return False

    # ==========================================
    # STEP 3: LIDAR RECOGNITION MODULE
    # ==========================================
    def front_scan_callback(self, msg):
        self.front_scan = msg
        self.front_scan_history.append(msg)

    def _get_sector_min(self, scan, min_deg, max_deg):
        if scan is None or len(scan.ranges) == 0:
            return float('inf')

        rad_min, rad_max = np.radians(min_deg), np.radians(max_deg)
        angles = np.arange(scan.angle_min, scan.angle_max, scan.angle_increment)
        ranges = np.array(scan.ranges)

        min_len = min(len(angles), len(ranges))
        angles, ranges = angles[:min_len], ranges[:min_len]

        mask = (
            (angles >= rad_min)
            & (angles <= rad_max)
            & (ranges >= scan.range_min)
            & (ranges <= scan.range_max)
            & (ranges >= 0.3)
            & np.isfinite(ranges)
        )

        valid_ranges = ranges[mask]
        return float(np.min(valid_ranges)) if len(valid_ranges) > 0 else float('inf')

    def _average_sector_min(self, min_deg, max_deg):
        if len(self.front_scan_history) == 0:
            return float('inf')

        samples = [
            self._get_sector_min(scan, min_deg, max_deg)
            for scan in self.front_scan_history
        ]
        finite_samples = [s for s in samples if np.isfinite(s)]
        return float(np.mean(finite_samples)) if finite_samples else float('inf')

    def _resolve_table_position(self, frame):
        if self._detect_red_box_vision(frame):
            self.table_position = 'front'
            self.get_logger().info("[STEP 2] Red box identified in camera FOV. Table position set to 'FRONT'.")
            return True

        if len(self.front_scan_history) == 0:
            return False

        self.get_logger().info("[STEP 2->3] Red box NOT detected via camera. Falling back to LiDAR Module...")

        left_dist = self._average_sector_min(-130.0, -5.0)
        right_dist = self._average_sector_min(5.0, 130.0)
        DETECTION_THRESHOLD = 2.8

        if left_dist < DETECTION_THRESHOLD and left_dist < right_dist:
            self.table_position = 'left'
        elif right_dist < DETECTION_THRESHOLD and right_dist < left_dist:
            self.table_position = 'right'
        else:
            self.table_position = 'no_table_in_range'

        self.get_logger().info(
            f"[STEP 3] LiDAR Returns -> LEFT: {left_dist:.2f}m | RIGHT: {right_dist:.2f}m | Position: '{self.table_position}'"
        )
        return True

    # ==========================================
    # STEP 4: BASE ROTATION MODULE
    # ==========================================
    def imu_callback(self, msg):
        self.current_yaw = self._quaternion_to_yaw(
            msg.orientation.x, msg.orientation.y, msg.orientation.z, msg.orientation.w
        )

    @staticmethod
    def _quaternion_to_yaw(x, y, z, w):
        siny_cosp = 2.0 * (w * z + x * y)
        cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
        return math.atan2(siny_cosp, cosy_cosp)

    @staticmethod
    def _normalize_angle(angle):
        while angle > math.pi:
            angle -= 2.0 * math.pi
        while angle < -math.pi:
            angle += 2.0 * math.pi
        return angle

    def _get_rotation_direction(self):
        if self.table_position == 'front':
            return -1
        elif self.table_position == 'right':
            return 1
        elif self.table_position == 'left':
            return -1
        else:
            return None

    def _start_base_rotation(self):
        direction = self._get_rotation_direction()
        if direction is None:
            self.get_logger().warn(f"[STEP 4] table_position='{self.table_position}' - skipping base rotation.")
            self.rotation_state = 'done'
            return

        if self.current_yaw is None:
            self.rotation_direction = direction
            self.rotation_state = 'waiting_for_imu'
            return

        self.rotation_direction = direction
        self.rotation_start_yaw = self.current_yaw
        self.shelf_reference_depth = None
        self.shelf_edge_count = 0
        self.target_column_box = None
        self.rotation_state = 'rotating'

        self.get_logger().info(
            f"[STEP 4] Base rotation started -> direction={'LEFT' if direction > 0 else 'RIGHT'}."
        )

    def _get_center_right_depth(self, depth_image, depth_encoding):
        h, w = depth_image.shape[:2]
        cy = h // 2
        cx = int(w * 0.75)
        half = 10
        patch = depth_image[max(0, cy - half):cy + half, max(0, cx - half):cx + half]

        valid = patch[~np.isnan(patch) & (patch > 0)]
        if valid.size == 0:
            return None

        raw = float(np.median(valid))
        return raw / 1000.0 if depth_encoding == '16UC1' else raw

    def _get_turned_degrees(self):
        if self.current_yaw is None or self.rotation_start_yaw is None:
            return 0.0
        return abs(math.degrees(self._normalize_angle(self.current_yaw - self.rotation_start_yaw)))

    def _check_shelf_edge_and_maybe_stop(self, depth_image, depth_encoding):
        center_depth = self._get_center_right_depth(depth_image, depth_encoding)
        if center_depth is None:
            return False

        if self.shelf_reference_depth is None:
            self.shelf_reference_depth = center_depth
            return False

        diff = center_depth - self.shelf_reference_depth
        turned_deg = self._get_turned_degrees()

        if abs(diff) < self.SHELF_EDGE_DEPTH_JUMP:
            return False

        if self.shelf_edge_count == 0:
            if turned_deg < 90.0:
                self.shelf_edge_count = 1
                self.shelf_reference_depth = center_depth
                return False
            else:
                self.shelf_edge_count = 2
                return True
        else:
            self.shelf_edge_count += 1
            return True

    def _stop_base_rotation(self):
        self.cmd_vel_pub.publish(Twist())
        self.rotation_state = 'done'
        turned_deg = self._get_turned_degrees()
        self.get_logger().info(f"[STEP 4] Base rotation stopped. Turned: {turned_deg:.1f} deg.")

    # ==========================================
    # STEP 5: OCR RECOGNITION & LOCAL TERMINAL LOGGING
    # ==========================================
    def _resize_maintain_aspect(self, img, target_w=30, target_h=40):
        h, w = img.shape[:2]
        if h == 0 or w == 0:
            return np.zeros((target_h, target_w), dtype=np.uint8)
        scale = min(target_w / w, target_h / h)
        nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
        resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
        padded = np.zeros((target_h, target_w), dtype=np.uint8)
        dx = (target_w - nw) // 2
        dy = (target_h - nh) // 2
        padded[dy : dy + nh, dx : dx + nw] = resized
        return padded

    def _generate_digit_templates(self):
        templates = {str(d): [] for d in range(10)}
        font_styles = [
            cv2.FONT_HERSHEY_SIMPLEX,
            cv2.FONT_HERSHEY_DUPLEX,
            cv2.FONT_HERSHEY_COMPLEX,
        ]
        for d in range(10):
            for font in font_styles:
                for thickness in [3, 5]:
                    canvas = np.zeros((80, 80), dtype=np.uint8)
                    cv2.putText(canvas, str(d), (15, 65), font, 2.0, 255, thickness)
                    contours, _ = cv2.findContours(canvas, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    if contours:
                        x, y, w, h = cv2.boundingRect(max(contours, key=cv2.contourArea))
                        cropped = canvas[y:y+h, x:x+w]
                        templates[str(d)].append(self._resize_maintain_aspect(cropped, 30, 40))
        return templates

    def _match_digit(self, roi_bin):
        roi_resized = self._resize_maintain_aspect(roi_bin, 30, 40)
        best_digit, best_val = None, -1.0
        for digit, tpl_list in self.digit_templates.items():
            for template in tpl_list:
                res = cv2.matchTemplate(roi_resized, template, cv2.TM_CCOEFF_NORMED)
                _, max_val, _, _ = cv2.minMaxLoc(res)
                if max_val > best_val:
                    best_val = max_val
                    best_digit = digit
        return best_digit, best_val

    def _scan_for_column_number(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        _, thresh_inv = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        _, thresh_norm = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        thresh_inv = cv2.morphologyEx(thresh_inv, cv2.MORPH_CLOSE, kernel)
        thresh_norm = cv2.morphologyEx(thresh_norm, cv2.MORPH_CLOSE, kernel)

        for thresh in [thresh_inv, thresh_norm]:
            contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for cnt in contours:
                x, y, w, h = cv2.boundingRect(cnt)
                aspect_ratio = float(w) / h
                if 8 < h < 140 and 0.2 < aspect_ratio < 1.4:
                    candidate_roi = thresh[y:y+h, x:x+w]
                    digit, confidence = self._match_digit(candidate_roi)
                    if confidence > 0.40 and digit == self.shelf_column_number:
                        return (x, y, w, h), digit
        return None, None

    def _save_column_image(self, frame, col_box):
        """Saves Image 1 to disk and logs path ONLY to terminal (no ROS publishing)."""
        if self.column_image_saved:
            return

        x, y, w, h = col_box
        col_frame = frame.copy()
        cv2.rectangle(col_frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.putText(
            col_frame, f"Col {self.shelf_column_number}", (x, max(0, y - 5)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2
        )

        sim_sec, sim_nanosec = self.get_clock().now().seconds_nanoseconds()
        timestamp = f'{sim_sec}_{sim_nanosec:09d}'
        filename = f'detected_column_{timestamp}.png'
        cv2.imwrite(filename, col_frame)
        abs_path = os.path.abspath(filename)

        self.column_image_saved = True
        self.get_logger().info(
            f"[TERMINAL LOG ONLY] Column '{self.shelf_column_number}' image saved -> '{abs_path}'"
        )

    # ==========================================
    # MAIN SYNCHRONOUS CALLBACK
    # ==========================================
    def rgbd_callback(self, colour_msg, depth_msg):
        if self.processing_complete or not self.arms_ready:
            return

        try:
            frame = self.bridge.imgmsg_to_cv2(colour_msg, desired_encoding='bgr8')
            depth_image = self.bridge.imgmsg_to_cv2(depth_msg, desired_encoding='passthrough')
        except Exception as e:
            self.get_logger().error(f'CV Bridge error: {e}')
            return

        # STEP 2/3: Resolve table position
        if not self.localization_done:
            resolved = self._resolve_table_position(frame)
            self.localization_done = resolved
            if resolved:
                self._start_base_rotation()
            return

        if self.rotation_state in ('not_started', 'waiting_for_imu'):
            self._start_base_rotation()
            return

        # STEP 4: Rotate base & perform active OCR recognition
        if self.rotation_state == 'rotating':
            col_box, col_digit = self._scan_for_column_number(frame)
            if col_box is not None:
                self.get_logger().info(
                    f"[STEP 4/5] TARGET COLUMN '{col_digit}' RECOGNIZED! Stopping base."
                )
                self.target_column_box = col_box
                self._save_column_image(frame, col_box)
                self._stop_base_rotation()
            else:
                edge_detected = self._check_shelf_edge_and_maybe_stop(depth_image, depth_msg.encoding)
                if edge_detected:
                    self.get_logger().info("[STEP 4] Second shelf edge detected. Stopping base.")
                    self._stop_base_rotation()
                else:
                    twist = Twist()
                    twist.angular.z = self.rotation_direction * self.ROTATE_SPEED
                    self.cmd_vel_pub.publish(twist)
                    return

        # STEP 5+: Target Book Localization & Image 2 Log
        if self.rotation_state == 'done':
            if self.target_column_box is None:
                col_box, col_digit = self._scan_for_column_number(frame)
                if col_box is not None:
                    self.target_column_box = col_box
                    self._save_column_image(frame, col_box)
                    self.get_logger().info(f"[STEP 5] Column '{col_digit}' recognized post-rotation.")

            if self.target_column_box is None:
                self.get_logger().info(
                    f"[STEP 5] Column '{self.shelf_column_number}' not yet recognized in current frame.",
                    throttle_duration_sec=2.0
                )
                return

            x, y, w, h = self.target_column_box
            fh, fw, _ = frame.shape
            roi_y1, roi_y2 = y + h, min(y + h + 180, fh)
            roi_x1, roi_x2 = max(x - 30, 0), min(x + w + 30, fw)

            book_roi = frame[roi_y1:roi_y2, roi_x1:roi_x2]
            hsv_roi = cv2.cvtColor(book_roi, cv2.COLOR_BGR2HSV)

            if self.book_colour in self.color_ranges:
                mask = np.zeros(hsv_roi.shape[:2], dtype=np.uint8)
                for lower, upper in self.color_ranges[self.book_colour]:
                    mask |= cv2.inRange(hsv_roi, np.array(lower), np.array(upper))

                book_contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

                if book_contours:
                    largest_contour = max(book_contours, key=cv2.contourArea)
                    bx, by, bw, bh = cv2.boundingRect(largest_contour)

                    book_cx = int(roi_x1 + bx + bw / 2)
                    book_cy = int(roi_y1 + by + bh / 2)

                    book_bgr = frame[book_cy, book_cx]
                    book_r, book_g, book_b = int(book_bgr[2]), int(book_bgr[1]), int(book_bgr[0])

                    raw_depth = depth_image[book_cy, book_cx]
                    if np.isnan(raw_depth) or raw_depth == 0:
                        window = depth_image[
                            max(0, book_cy - 2) : book_cy + 3,
                            max(0, book_cx - 2) : book_cx + 3,
                        ]
                        valid_pts = window[~np.isnan(window) & (window > 0)]
                        raw_depth = np.mean(valid_pts) if len(valid_pts) > 0 else 0.0

                    depth_m = (
                        float(raw_depth / 1000.0)
                        if depth_msg.encoding == '16UC1'
                        else float(raw_depth)
                    )

                    self.processing_complete = True

                    # ONLY 3D Point coordinates published to ROS topic
                    pose_msg = PointStamped()
                    pose_msg.header = colour_msg.header
                    pose_msg.point.x = float(book_cx)
                    pose_msg.point.y = float(book_cy)
                    pose_msg.point.z = depth_m
                    self.point_pub.publish(pose_msg)

                    # Draw Bounding Boxes
                    cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
                    cv2.putText(
                        frame, f"Col {self.shelf_column_number}", (x, max(0, y - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2
                    )
                    cv2.rectangle(
                        frame,
                        (roi_x1 + bx, roi_y1 + by),
                        (roi_x1 + bx + bw, roi_y1 + by + bh),
                        (255, 255, 0),
                        2,
                    )
                    cv2.circle(frame, (book_cx, book_cy), 5, (0, 0, 255), -1)

                    # Save Image 2 locally & log absolute path to terminal ONLY
                    sim_sec, sim_nanosec = self.get_clock().now().seconds_nanoseconds()
                    timestamp = f'{sim_sec}_{sim_nanosec:09d}'
                    filename = f'detected_book_{timestamp}.png'
                    cv2.imwrite(filename, frame)
                    abs_path = os.path.abspath(filename)

                    self.get_logger().info(
                        f"\n==================================================\n"
                        f"[STEP 9 - TERMINAL LOG ONLY]\n"
                        f" - Column Number Recognized  : '{self.shelf_column_number}'\n"
                        f" - Book Color Recognized     : '{self.book_colour}'\n"
                        f" - Table Relative Position   : '{self.table_position}'\n"
                        f" - Book Pixel Location       : ({book_cx}, {book_cy})\n"
                        f" - Target Point Depth        : {depth_m:.3f} meters\n"
                        f" - Image 1 Saved Path        : Saved on column match\n"
                        f" - Image 2 Saved Path        : '{abs_path}'\n"
                        f"=================================================="
                    )


def main(args=None):
    rclpy.init(args=args)
    node = BookTargetNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()