#!/usr/bin/env python3

# One snapshot of the robot kinematics, recorded alongside every saved image by
# every image-recording script in this pipeline (charuco_image_generation.py,
# hand_eye_rodrigues_dataset.py, gt_segmentation_eval.py, image_generation_gt_hand_eye.py
# -- each stores it as the record's 'kinematics'):
#
#   PSM (crtk ARM handle):  measured_jp, local/measured_cp (RCM -> tool tip),
#                           measured_cp (ECM tip -> tool tip, through the SUJ),
#                           shaft end = local forward kinematics of joints 0-3
#   ECM / SUJ (PoseStamped topics, see suj_pose_topics):
#                           World -> ECM tip, ECM RCM -> ECM tip, World -> ECM RCM,
#                           World -> PSM RCM, ECM tip -> PSM RCM
#   joint_states (JointState topics, see joint_state_topics): ECM active joints, PSM
#                           joints + jaw, SUJ joint values of the PSM and the ECM --
#                           optional: a topic that is not published is listed in
#                           'missing_joint_states' (warned once) instead of blocking capture
#   kinematic_chain:        ecm_tip_T_psm_rcm, ecm_tip_T_gripper, ecm_tip_T_shaft_end
#                           -- the uncalibrated camera <- PSM chain (with the nominal
#                           ECM-tip -> camera flip, cam_T_ecm_tip) that markerless
#                           calibration starts from.
#
# Usage (inside a crtk node):
#   rec = KinematicsRecorder(ral, arm_handle, 'PSM1')
#   ...
#   snap = rec.snapshot()          # dict, or raises TimeoutError / RuntimeError
#   record['kinematics'] = snap

import time

import geometry_msgs.msg
import numpy
import sensor_msgs.msg
from scipy.spatial.transform import Rotation

# Nominal dVRK ECM tip frame -> OpenCV camera frame (same as image_generation_gt_hand_eye.CAM_T_ECM_TIP)
CAM_T_ECM_TIP = numpy.diag([-1.0, -1.0, 1.0, 1.0])


def suj_pose_topics(psm_name: str) -> dict:
    return {
        'ecm_measured_cp': '/ECM/measured_cp',                         # World -> ECM tip
        'ecm_local_measured_cp': '/ECM/local/measured_cp',             # ECM RCM -> ECM tip
        'suj_ecm_measured_cp': '/SUJ/ECM/measured_cp',                 # World -> ECM RCM
        'suj_ecm_local_measured_cp': '/SUJ/ECM/local/measured_cp',     # World -> ECM RCM
        'suj_psm_measured_cp': f'/SUJ/{psm_name}/measured_cp',         # ECM tip -> PSM RCM
        'suj_psm_local_measured_cp': f'/SUJ/{psm_name}/local/measured_cp',  # World -> PSM RCM
    }


def joint_state_topics(psm_name: str) -> dict:
    return {
        'psm_measured_js': f'/{psm_name}/measured_js',                 # PSM active joints
        'psm_jaw_measured_js': f'/{psm_name}/jaw/measured_js',         # PSM jaw angle
        'ecm_measured_js': '/ECM/measured_js',                         # ECM active joints (camera)
        'suj_psm_measured_js': f'/SUJ/{psm_name}/measured_js',         # PSM setup joints
        'suj_ecm_measured_js': '/SUJ/ECM/measured_js',                 # ECM setup joints
    }


def joint_state_record(msg, recv_time: float, now: float) -> dict:
    return {
        'name': list(msg.name),
        'position': [float(v) for v in msg.position],
        'velocity': [float(v) for v in msg.velocity],
        'effort': [float(v) for v in msg.effort],
        'stamp': msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9,
        'age': now - recv_time,
    }


def _qp_to_matrix(quat_xyzw, position) -> numpy.ndarray:
    m = numpy.eye(4)
    m[0:3, 0:3] = Rotation.from_quat(quat_xyzw).as_matrix()
    m[0:3, 3] = position
    return m


def kdl_to_matrix(frame) -> numpy.ndarray:
    return _qp_to_matrix(frame.M.GetQuaternion(), (frame.p[0], frame.p[1], frame.p[2]))


def pose_stamped_record(msg, recv_time: float, now: float) -> dict:
    q, p = msg.pose.orientation, msg.pose.position
    return {
        'matrix': _qp_to_matrix((q.x, q.y, q.z, q.w), (p.x, p.y, p.z)).tolist(),
        'frame_id': msg.header.frame_id,
        'stamp': msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9,
        'age': now - recv_time,
    }


class KinematicsRecorder:
    def __init__(self, ral, arm_handle, psm_name: str = 'PSM1', max_pose_age: float = 1.0):
        self.arm = arm_handle
        self.psm_name = psm_name
        self.max_pose_age = max_pose_age
        self.topics = suj_pose_topics(psm_name)
        self.js_topics = joint_state_topics(psm_name)
        self.latest, self.latest_js, self._warned = {}, {}, set()
        node = getattr(ral, '_node', ral)   # a crtk.ral (no public accessor for its rclpy node) or the node itself
        for name, topic in self.topics.items():
            node.create_subscription(geometry_msgs.msg.PoseStamped, topic, self._cb(self.latest, name), 10)
        for name, topic in self.js_topics.items():
            node.create_subscription(sensor_msgs.msg.JointState, topic, self._cb(self.latest_js, name), 10)

    @staticmethod
    def _cb(store, name):
        def cb(msg):
            store[name] = (msg, time.time())
        return cb

    def joint_states(self, now=None):
        """{name: record or None}, [missing names] -- stale or never-received topics are None."""
        now = now or time.time()
        out, miss = {}, []
        for name, topic in self.js_topics.items():
            e = self.latest_js.get(name)
            if e is None or now - e[1] > self.max_pose_age:
                out[name] = None
                miss.append(name)
                if name not in self._warned:
                    self._warned.add(name)
                    print(f'WARNING: joint states {topic} ' + ('not received' if e is None else 'stale') +
                          ' -- recorded as null (missing_joint_states); poses are still recorded')
            else:
                out[name] = joint_state_record(e[0], e[1], now)
        return out, miss

    def missing(self, now=None) -> list:
        now = now or time.time()
        out = []
        for name in self.topics:
            e = self.latest.get(name)
            if e is None:
                out.append(f'{name} (not received)')
            elif now - e[1] > self.max_pose_age:
                out.append(f'{name} (stale, {now - e[1]:.2f}s old)')
        return out

    def snapshot(self) -> dict:
        """All of the above at once. Raises TimeoutError (PSM state stale) or RuntimeError (SUJ/ECM topics
        missing / stale) -- callers skip the frame rather than record it without kinematics."""
        now = time.time()
        miss = self.missing(now)
        if miss:
            raise RuntimeError(f'setup-joint/ECM poses missing or stale: {", ".join(miss)}')
        local_cp, _ = self.arm.local.measured_cp()
        cp, _ = self.arm.measured_cp()
        jp, _ = self.arm.measured_jp()
        shaft_cp = self.arm.local.forward_kinematics(jp[0:4])
        base_T_gripper, base_T_shaft_end = kdl_to_matrix(local_cp), kdl_to_matrix(shaft_cp)
        raw = {name: pose_stamped_record(msg, t, now) for name, (msg, t) in self.latest.items()}
        joint_states, missing_js = self.joint_states(now)
        world_T_ecm_tip = numpy.array(raw['ecm_measured_cp']['matrix'])
        world_T_psm_rcm = numpy.array(raw['suj_psm_local_measured_cp']['matrix'])
        ecm_tip_T_psm_rcm = numpy.linalg.inv(world_T_ecm_tip) @ world_T_psm_rcm
        ecm_tip_T_gripper = ecm_tip_T_psm_rcm @ base_T_gripper
        return {
            'timestamp': now,
            'psm_name': self.psm_name,
            'joint_positions': [float(v) for v in jp],
            'base_T_gripper': base_T_gripper.tolist(),          # PSM RCM -> tool tip (local measured_cp)
            'base_T_shaft_end': base_T_shaft_end.tolist(),      # PSM RCM -> shaft end (FK of joints 0-3)
            'psm_measured_cp': kdl_to_matrix(cp).tolist(),      # ECM tip -> tool tip (console's composition)
            'raw_poses': raw,
            'joint_states': joint_states,                       # ECM / SUJ / PSM + jaw joint values
            'missing_joint_states': missing_js,
            'kinematic_chain': {
                'world_T_ecm_tip': world_T_ecm_tip.tolist(),
                'world_T_psm_rcm': world_T_psm_rcm.tolist(),
                'ecm_tip_T_psm_rcm': ecm_tip_T_psm_rcm.tolist(),
                'ecm_tip_T_gripper': ecm_tip_T_gripper.tolist(),
                'ecm_tip_T_shaft_end': (ecm_tip_T_psm_rcm @ base_T_shaft_end).tolist(),
                'chain_closure_error_mm': float(numpy.linalg.norm(
                    ecm_tip_T_gripper[0:3, 3] - kdl_to_matrix(cp)[0:3, 3]) * 1000.0),
            },
            'cam_T_ecm_tip': CAM_T_ECM_TIP.tolist(),
        }
