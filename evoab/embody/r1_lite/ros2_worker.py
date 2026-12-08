"""Python 3.10 worker for the Galaxea Ubuntu 22.04 / ROS 2 Humble SDK."""

import argparse
import base64
from functools import partial
import json
import sys
import threading
import time

import rclpy
from geometry_msgs.msg import PoseStamped
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import CompressedImage, JointState

ARMS = ("left", "right")
POSE_TARGET = "/motion_target/target_pose_arm_{}"
GRIPPER_TARGET = "/motion_target/target_position_gripper_{}"


class SDK:
    def __init__(self, args):
        self.args = args
        self.cameras_only = bool(args.cameras_only)
        node_name = "evoab_r1_lite_cameras" if self.cameras_only else "evoab_r1_lite"
        self.node = rclpy.create_node(node_name)
        self.samples = {}
        self._samples_lock = threading.Lock()
        self._sample_ready = threading.Condition(self._samples_lock)
        self._stop = threading.Event()
        self._spin_thread = None
        self.last_dispatch_ns = 0
        self.pose_publishers = {}
        self.gripper_publishers = {}
        inputs = {("camera", name): (topic, CompressedImage) for name, topic in args.camera_topics.items()}
        if not self.cameras_only:
            inputs.update({
                **{("pose", side): (f"/motion_control/pose_ee_arm_{side}", PoseStamped) for side in ARMS},
                **{("joints", side): (f"/hdas/feedback_arm_{side}", JointState) for side in ARMS},
                **{("gripper", side): (f"/hdas/feedback_gripper_{side}", JointState) for side in ARMS},
            })
        sensor_qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT,
                                durability=DurabilityPolicy.VOLATILE)
        for key, (topic, kind) in inputs.items():
            self.node.create_subscription(kind, topic, partial(self.receive, key), sensor_qos)
        if args.motion and not self.cameras_only:
            for side in ARMS:
                self.pose_publishers[side] = self.node.create_publisher(PoseStamped, POSE_TARGET.format(side), 1)
                self.gripper_publishers[side] = self.node.create_publisher(JointState, GRIPPER_TARGET.format(side), 1)
        if self.cameras_only:
            self._spin_thread = threading.Thread(target=self._spin_loop, name="r1-lite-camera-spin", daemon=True)
            self._spin_thread.start()

    def _spin_loop(self):
        while not self._stop.is_set() and rclpy.ok():
            rclpy.spin_once(self.node, timeout_sec=0.02)

    def close(self):
        self._stop.set()
        if self._spin_thread is not None:
            self._spin_thread.join(timeout=2.0)

    def receive(self, key, msg):
        stamp = msg.header.stamp
        sample = (stamp.sec * 1_000_000_000 + stamp.nanosec, msg)
        with self._sample_ready:
            self.samples[key] = sample
            self._sample_ready.notify_all()

    def read_cameras(self, cameras):
        keys = [("camera", name) for name in cameras]
        deadline = time.monotonic() + self.args.timeout
        while rclpy.ok() and not self._stop.is_set():
            now = self.node.get_clock().now().nanoseconds
            oldest = now - int(self.args.max_age * 1e9)
            newest = now + 50_000_000
            with self._sample_ready:
                missing = [key for key in keys if not oldest < self.samples.get(key, (0,))[0] <= newest]
                if not missing:
                    stamps = [self.samples[key][0] for key in keys]
                    if max(stamps) - min(stamps) <= 100_000_000:
                        return {
                            "captured_at": min(stamps) / 1e9,
                            "images": {
                                name: base64.b64encode(bytes(self.samples["camera", name][1].data)).decode("ascii")
                                for name in cameras
                            },
                        }
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    if missing:
                        sources = ", ".join(name for _, name in missing)
                        raise RuntimeError(f"Missing fresh camera feedback: {sources}")
                    raise RuntimeError("Camera feedback timestamps differ by more than 100 ms")
                if self._spin_thread is not None:
                    self._sample_ready.wait(timeout=min(remaining, 0.05))
                    continue
            rclpy.spin_once(self.node, timeout_sec=min(remaining, 0.05))
        raise RuntimeError("ROS context closed")

    def read(self, cameras=(), *, after=0):
        keys = [(field, side) for side in ARMS for field in ("pose", "joints", "gripper")]
        keys.extend(("camera", name) for name in cameras)
        deadline = time.monotonic() + self.args.timeout
        while rclpy.ok():
            now = self.node.get_clock().now().nanoseconds
            oldest = max(after, self.last_dispatch_ns, now - int(self.args.max_age * 1e9))
            newest = now + 50_000_000
            missing = [key for key in keys if not oldest < self.samples.get(key, (0,))[0] <= newest]
            if not missing:
                stamps = [self.samples[key][0] for key in keys]
                if max(stamps) - min(stamps) <= 100_000_000:
                    return self.feedback(cameras)
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                if missing:
                    sources = ", ".join(f"{side}/{field}" if side else field for field, side in missing)
                    raise RuntimeError(f"Missing fresh SDK feedback: {sources}")
                raise RuntimeError("SDK feedback timestamps differ by more than 100 ms")
            rclpy.spin_once(self.node, timeout_sec=min(remaining, 0.05))
        raise RuntimeError("ROS context closed")

    def feedback(self, cameras):
        arms = {}
        for side in ARMS:
            _, measured = self.samples["pose", side]
            _, joints = self.samples["joints", side]
            _, grip = self.samples["gripper", side]
            p, q = measured.pose.position, measured.pose.orientation
            arms[side] = {
                "pose": {"position": [p.x, p.y, p.z], "quaternion": [q.w, q.x, q.y, q.z]},
                "frame_id": measured.header.frame_id,
                "joints": list(joints.position[:6]),
                "gripper_mm": grip.position[0],
            }
        stamp = min(self.samples[field, side][0]
                    for side in ARMS for field in ("pose", "joints", "gripper"))
        data = {"arms": arms, "captured_at": stamp / 1e9}
        if cameras:
            data["captured_at"] = min(self.samples["camera", name][0] for name in cameras) / 1e9
            data["images"] = {name: base64.b64encode(bytes(self.samples["camera", name][1].data)).decode("ascii")
                              for name in cameras}
        return data

    def prepare(self, targets, frame_id, stamp):
        if not self.args.motion:
            raise RuntimeError("ROS worker is running in observation mode")
        messages = []
        for side, target in targets.items():
            pose, grip = self.pose_publishers[side], self.gripper_publishers[side]
            for pub, topic in ((pose, POSE_TARGET.format(side)), (grip, GRIPPER_TARGET.format(side))):
                if pub.get_subscription_count() == 0 or self.node.count_publishers(topic) != 1:
                    raise RuntimeError(f"Expected a controller subscriber and one publisher on {topic}")
            command = PoseStamped()
            command.header.frame_id = frame_id
            command.header.stamp = stamp.to_msg()
            x, y, z = target["pose"]["position"]
            w, qx, qy, qz = target["pose"]["quaternion"]
            command.pose.position.x, command.pose.position.y, command.pose.position.z = x, y, z
            command.pose.orientation.x, command.pose.orientation.y = qx, qy
            command.pose.orientation.z, command.pose.orientation.w = qz, w
            messages.append((pose, command))
            if target["send_gripper"]:
                opening = JointState()
                opening.header.stamp = command.header.stamp
                opening.position = [100.0 * target["gripper"]]
                messages.append((grip, opening))
        return messages

    def exchange(self, request):
        dispatched = False
        try:
            if request["operation"] == "read":
                after = self.node.get_clock().now().nanoseconds if request.get("fresh") else 0
                data = self.read(request["cameras"], after=after)
            elif request["operation"] == "read_cameras":
                data = self.read_cameras(request["cameras"])
            elif request["operation"] == "step":
                stamp = self.node.get_clock().now()
                messages = self.prepare(request["targets"], request["frame_id"], stamp)
                dispatched = True
                for pub, message in messages:
                    pub.publish(message)
                self.last_dispatch_ns = self.node.get_clock().now().nanoseconds
                after = self.last_dispatch_ns + int(self.args.period * 1e9)
                data = self.read(after=after)
            else:
                raise ValueError("Unknown SDK worker operation")
            return json.dumps({"data": data}, allow_nan=False)
        except Exception as error:
            return json.dumps({"error": str(error), "dispatched": dispatched})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera-topics", type=json.loads, required=True)
    parser.add_argument("--period", type=float, required=True)
    parser.add_argument("--timeout", type=float, required=True)
    parser.add_argument("--max-age", type=float, required=True)
    parser.add_argument("--motion", action="store_true")
    parser.add_argument("--cameras-only", action="store_true")
    args = parser.parse_args()
    rclpy.init(args=[])
    sdk = SDK(args)
    try:
        for line in sys.stdin:
            print(sdk.exchange(json.loads(line)), flush=True)
    finally:
        sdk.close()
        sdk.node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
