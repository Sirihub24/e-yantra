#!/usr/bin/env python3
"""
HSV tuner - use at HOME with a recorded lab bag (needs a display).

    ros2 bag play <bag> --loop
    ros2 run sc1877_task4a hsv_tuner --ros-args -p ore:=vanadinite

Move the sliders until only that ore's faces are white in the mask,
then press 'p' to print YAML lines to paste into config/params.yaml.
Press 'q' to quit.
"""

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image
from cv_bridge import CvBridge

from .detection import DEFAULT_HSV

WIN = 'hsv_tuner'


class HsvTuner(Node):
    def __init__(self):
        super().__init__('hsv_tuner')
        self.ore = self.declare_parameter('ore', 'azurite').value
        self.bridge = CvBridge()
        self.img = None
        self.create_subscription(Image, '/camera/camera/color/image_raw',
                                 self.cb, qos_profile_sensor_data)
        lo, hi = DEFAULT_HSV[self.ore]
        cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
        for name, val, mx in zip(('H lo', 'S lo', 'V lo', 'H hi', 'S hi', 'V hi'),
                                 lo + hi, (179, 255, 255, 179, 255, 255)):
            cv2.createTrackbar(name, WIN, val, mx, lambda _: None)
        self.create_timer(0.05, self.show)

    def cb(self, msg):
        self.img = self.bridge.imgmsg_to_cv2(msg, 'bgr8')

    def values(self):
        v = [cv2.getTrackbarPos(n, WIN)
             for n in ('H lo', 'S lo', 'V lo', 'H hi', 'S hi', 'V hi')]
        return v[:3], v[3:]

    def show(self):
        if self.img is None:
            return
        lo, hi = self.values()
        hsv = cv2.cvtColor(cv2.GaussianBlur(self.img, (5, 5), 0), cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, np.array(lo, np.uint8), np.array(hi, np.uint8))
        view = np.hstack([self.img, cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)])
        cv2.imshow(WIN, view)
        key = cv2.waitKey(1) & 0xFF
        if key == ord('p'):
            print(f'      {self.ore}:\n'
                  f'        lower: {lo}\n'
                  f'        upper: {hi}', flush=True)
        elif key == ord('q'):
            raise SystemExit


def main(args=None):
    rclpy.init(args=args)
    node = HsvTuner()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, SystemExit):
        pass
    finally:
        cv2.destroyAllWindows()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
