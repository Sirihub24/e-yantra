#!/usr/bin/env python3
"""
eYRC 2026-27 Strata Cobot - Task 4A (team SC#1877)

Detects the six ores on the real arena with the RealSense camera and
publishes one tf2 transform per ore, parent base_link:
    azurite_ore_1/2, malachite_ore_1/2, vanadinite_ore_1/2

Changes from Task 1A for the hardware:
  * whole frame searched by default (ROI is a parameter, not hard-coded)
  * HSV ranges, size limits and depth limits are ROS parameters
  * depth = median over the inner pixels of the coloured face
  * positions are tracked in base_link and averaged (median) over frames
  * every confirmed ore is republished at a fixed rate, even on frames
    where it is missed, so the transform stays settled
  * no OpenCV window by default (the browser workspace has no display);
    the annotated image is published on ~/debug_image for RViz / rqt
  * no hard-coded file paths
"""

import os

import cv2
import numpy as np

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time

from sensor_msgs.msg import Image, CameraInfo
from geometry_msgs.msg import TransformStamped
from cv_bridge import CvBridge

import tf2_ros

from .detection import (ORE_TYPES, DEFAULT_HSV, build_masks,
                        find_candidates, blob_depth, deproject)
from .tracking import OreTracker


COLOR_TOPIC = '/camera/camera/color/image_raw'
DEPTH_TOPIC = '/camera/camera/aligned_depth_to_color/image_raw'
INFO_TOPIC = '/camera/camera/color/camera_info'
BASE_FRAME = 'base_link'

DRAW_COLOURS = {'azurite': (255, 120, 0),
                'malachite': (0, 220, 0),
                'vanadinite': (0, 140, 255)}


def quat_to_rot(x, y, z, w):
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


class OreDetector(Node):

    def __init__(self):
        super().__init__('ore_detector')

        # ---------------- parameters ----------------
        p = self.declare_parameter
        p('show_window', False)          # True only if a display exists
        p('publish_debug_image', True)
        p('publish_rate', 10.0)          # Hz, TF republish rate
        p('roi', [0.0, 0.0, 1.0, 1.0])   # x1, y1, x2, y2 as fractions
        p('min_area_px', 60)
        p('max_area_px', 20000)
        p('min_solidity', 0.6)
        p('depth_min_m', 0.1)
        p('depth_max_m', 3.0)
        # Reject detections outside this box in base_link (metres).
        # Defaults are wide; narrow them once you know the arena.
        p('base_x_limits', [-5.0, 5.0])
        p('base_y_limits', [-5.0, 5.0])
        p('base_z_limits', [-5.0, 5.0])
        p('track_window', 30)
        p('track_gate_m', 0.04)
        p('track_min_hits', 8)
        p('snapshot_path', '')           # e.g. 'task4a_detection.png'
        for ore in ORE_TYPES:
            lo, hi = DEFAULT_HSV[ore]
            p(f'hsv.{ore}.lower', lo)
            p(f'hsv.{ore}.upper', hi)

        self.show_window = self.get_parameter('show_window').value
        if self.show_window and not os.environ.get('DISPLAY'):
            self.get_logger().warn('show_window=True but no DISPLAY; disabling.')
            self.show_window = False

        # ---------------- state ----------------
        self.bridge = CvBridge()
        self.color = None
        self.color_frame = 'camera_color_optical_frame'
        self.new_color = False
        self.depth = None
        self.depth_scale = 0.001
        self.K = None
        self.snapshot_saved = False

        tw = self.get_parameter('track_window').value
        gate = self.get_parameter('track_gate_m').value
        mh = self.get_parameter('track_min_hits').value
        self.trackers = {ore: OreTracker(window=tw, gate_m=gate, min_hits=mh)
                         for ore in ORE_TYPES}

        # ---------------- ROS I/O ----------------
        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)
        self.tf_broadcaster = tf2_ros.TransformBroadcaster(self)

        self.create_subscription(Image, COLOR_TOPIC, self.color_cb,
                                 qos_profile_sensor_data)
        self.create_subscription(Image, DEPTH_TOPIC, self.depth_cb,
                                 qos_profile_sensor_data)
        self.create_subscription(CameraInfo, INFO_TOPIC, self.info_cb,
                                 qos_profile_sensor_data)

        self.debug_pub = self.create_publisher(Image, '~/debug_image', 1)

        self.create_timer(0.03, self.process)
        rate = float(self.get_parameter('publish_rate').value)
        self.create_timer(1.0 / max(rate, 1.0), self.publish_all)
        self.create_timer(5.0, self.report)

        self.get_logger().info('Task 4A ore detector started.')

    # ---------------- callbacks ----------------
    def color_cb(self, msg):
        try:
            self.color = self.bridge.imgmsg_to_cv2(msg, 'bgr8')
            if msg.header.frame_id:
                self.color_frame = msg.header.frame_id
            self.new_color = True
        except Exception as e:
            self.get_logger().error(f'colour conversion: {e}',
                                    throttle_duration_sec=2.0)

    def depth_cb(self, msg):
        try:
            self.depth = self.bridge.imgmsg_to_cv2(msg, 'passthrough')
            # 16UC1 is millimetres; 32FC1 is metres
            self.depth_scale = 0.001 if msg.encoding in ('16UC1', 'mono16') else 1.0
        except Exception as e:
            self.get_logger().error(f'depth conversion: {e}',
                                    throttle_duration_sec=2.0)

    def info_cb(self, msg):
        # Real camera intrinsics, read at run time
        self.K = (msg.k[0], msg.k[4], msg.k[2], msg.k[5])

    # ---------------- helpers ----------------
    def hsv_ranges(self):
        return {ore: (list(self.get_parameter(f'hsv.{ore}.lower').value),
                      list(self.get_parameter(f'hsv.{ore}.upper').value))
                for ore in ORE_TYPES}

    def camera_to_base(self):
        try:
            t = self.tf_buffer.lookup_transform(BASE_FRAME, self.color_frame, Time())
        except Exception as e:
            self.get_logger().warn(f'waiting for TF {BASE_FRAME} <- '
                                   f'{self.color_frame}: {e}',
                                   throttle_duration_sec=3.0)
            return None
        q = t.transform.rotation
        tr = t.transform.translation
        return quat_to_rot(q.x, q.y, q.z, q.w), np.array([tr.x, tr.y, tr.z])

    def in_limits(self, pb):
        for i, name in enumerate(('base_x_limits', 'base_y_limits', 'base_z_limits')):
            lo, hi = self.get_parameter(name).value
            if not (lo <= pb[i] <= hi):
                return False
        return True

    # ---------------- main processing ----------------
    def process(self):
        if not self.new_color or self.depth is None or self.K is None:
            return
        self.new_color = False

        tf_cb = self.camera_to_base()
        if tf_cb is None:
            return
        R, T = tf_cb

        frame = self.color.copy()
        depth = self.depth
        h, w = frame.shape[:2]
        fx, fy, cx, cy = self.K

        r = self.get_parameter('roi').value
        roi = (int(r[0] * w), int(r[1] * h), int(r[2] * w), int(r[3] * h))
        area = (self.get_parameter('min_area_px').value,
                self.get_parameter('max_area_px').value)
        solidity = self.get_parameter('min_solidity').value
        dmin = self.get_parameter('depth_min_m').value
        dmax = self.get_parameter('depth_max_m').value

        masks = build_masks(frame, self.hsv_ranges())
        dbg = frame
        cv2.rectangle(dbg, roi[:2], roi[2:], (255, 0, 255), 1)

        for ore in ORE_TYPES:
            dets = []
            for c in find_candidates(masks[ore], roi, area_px=area,
                                     min_solidity=solidity):
                z = blob_depth(depth, c['blob'], self.depth_scale, dmin, dmax)
                if z is None:
                    continue
                u, v = c['centre']
                pc = np.array(deproject(u, v, z, fx, fy, cx, cy))
                pb = R @ pc + T
                if not self.in_limits(pb):
                    continue
                dets.append(tuple(pb))
                cv2.drawContours(dbg, [c['contour']], -1, DRAW_COLOURS[ore], 2)
                cv2.circle(dbg, (int(u), int(v)), 3, (0, 0, 255), -1)
            self.trackers[ore].update(dets)

        # Label the published (settled) ores on the debug image
        n_pub = 0
        for ore in ORE_TYPES:
            for idx, pos in self.trackers[ore].published().items():
                n_pub += 1
                pc = R.T @ (np.array(pos) - T)
                if pc[2] <= 0:
                    continue
                u = int(fx * pc[0] / pc[2] + cx)
                v = int(fy * pc[1] / pc[2] + cy)
                cv2.putText(dbg, f'{ore}_ore_{idx}', (u + 6, v - 6),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255),
                            1, cv2.LINE_AA)
        cv2.putText(dbg, f'Published: {n_pub}/6', (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2, cv2.LINE_AA)

        if self.get_parameter('publish_debug_image').value:
            msg = self.bridge.cv2_to_imgmsg(dbg, 'bgr8')
            msg.header.frame_id = self.color_frame
            msg.header.stamp = self.get_clock().now().to_msg()
            self.debug_pub.publish(msg)

        path = self.get_parameter('snapshot_path').value
        if path and n_pub == 6 and not self.snapshot_saved:
            if cv2.imwrite(path, dbg):
                self.get_logger().info(f'Snapshot saved: {path}')
            else:
                self.get_logger().warn(f'Could not save snapshot to {path}')
            self.snapshot_saved = True   # try once only

        if self.show_window:
            try:
                cv2.imshow('Task 4A - ores', dbg)
                cv2.waitKey(1)
            except cv2.error as e:
                self.get_logger().warn(f'imshow failed, disabling: {e}')
                self.show_window = False

    # ---------------- TF output ----------------
    def publish_all(self):
        """Republish every confirmed ore, whether or not it was seen this frame."""
        stamp = self.get_clock().now().to_msg()
        out = []
        for ore in ORE_TYPES:
            for idx, (x, y, z) in self.trackers[ore].published().items():
                t = TransformStamped()
                t.header.stamp = stamp
                t.header.frame_id = BASE_FRAME
                t.child_frame_id = f'{ore}_ore_{idx}'
                t.transform.translation.x = float(x)
                t.transform.translation.y = float(y)
                t.transform.translation.z = float(z)
                t.transform.rotation.w = 1.0
                out.append(t)
        if out:
            self.tf_broadcaster.sendTransform(out)

    def report(self):
        parts = []
        for ore in ORE_TYPES:
            for idx, (x, y, z) in sorted(self.trackers[ore].published().items()):
                parts.append(f'{ore}_ore_{idx}=({x:.3f},{y:.3f},{z:.3f})')
        self.get_logger().info(
            f'{len(parts)}/6 published ' + ' '.join(parts) if parts
            else 'No ores confirmed yet.')


def main(args=None):
    rclpy.init(args=args)
    node = OreDetector()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        cv2.destroyAllWindows()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
