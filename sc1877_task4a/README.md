# sc1877_task4a — Strata Cobot Task 4A ore detector

Publishes `azurite_ore_1/2`, `malachite_ore_1/2` and `vanadinite_ore_1/2` as tf2
transforms with `base_link` as the parent, continuously, from the real RealSense camera.

## In the slot

```bash
# in the 5 minutes before the slot
cd ~/ws/src
git clone <your repo>          # first time; `git pull` after that
cd ~/ws && colcon build --packages-select sc1877_task4a && source install/setup.bash

# when the slot starts
ros2 topic hz /camera/camera/color/image_raw
ros2 run tf2_ros tf2_echo base_link camera_color_optical_frame

ros2 run sc1877_task4a ore_detector --ros-args \
  --params-file ~/ws/install/sc1877_task4a/share/sc1877_task4a/config/params.yaml

# check
ros2 run tf2_ros tf2_echo base_link azurite_ore_1
```

In RViz: set the fixed frame to `base_link` and add a **TF** display. To see what the
detector sees, add an **Image** display on `/ore_detector/debug_image`.

**First slot:** record a bag to tune against at home:

```bash
mkdir -p ~/ws/ros2bag && cd ~/ws/ros2bag
ros2 bag record -o arena1 /camera/camera/color/image_raw \
  /camera/camera/aligned_depth_to_color/image_raw /camera/camera/color/camera_info /tf_static
```

Record for about 10 seconds, then download the folder from VS Code.

## Tuning at home

```bash
ros2 bag play arena1 --loop
ros2 run sc1877_task4a hsv_tuner --ros-args -p ore:=vanadinite   # press p to print YAML
```

Paste the printed ranges into `config/params.yaml`, rebuild, and push.
The node has no TF to `base_link` from a bag unless you recorded `/tf_static`.

Parameters can also be changed while the node is running, without restarting it:

```bash
ros2 param set /ore_detector hsv.vanadinite.lower "[5, 120, 80]"
```

## How it works

1. Each colour frame is split into HSV masks, one per ore colour.
2. Blobs are filtered by area, rotated aspect ratio, solidity and fill ratio.
3. Depth is the median of the face's *inner* pixels, because edges are noisy. Outliers are rejected.
4. Each blob is back-projected with the live `camera_info` intrinsics and transformed to `base_link`.
5. A per-colour tracker matches detections to tracks in 3D. A track is published after 8 hits, as the
   median of its last 30 positions. It keeps being republished at 10 Hz even when a frame misses it.
6. Naming rule: of the two ores of one colour, `_1` has the smaller `y` in `base_link`. The order is
   locked once both are confirmed, so the names never swap.
