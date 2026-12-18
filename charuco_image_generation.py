#!/usr/bin/env python3

# Saves a left/right pair every --interval seconds (default 2) to
# ./charuco_dataset/left-NNNN.png / right-NNNN.png while you move the ChArUco
# board under the endoscope. Frames come straight from the DeckLink cards via
# DecklinkVideoGstreamerClient (start ./start_video_source.sh first). Ctrl+C to stop.
#
# The robot kinematics (PSM joints / poses, ECM and setup-joint poses -- see
# robot_kinematics_recorder.py) are recorded with every pair into
# kinematics.json, like every other image-recording script in this pipeline;
# a pair whose kinematics can't be read is not saved. --no-kinematics records
# images only (no ROS / dVRK needed).

import argparse
import json
import os
import sys
import time

import cv2

import stereo_video_capture as svc


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output-dir', default='charuco_dataset')
    parser.add_argument('--interval', type=float, default=2.0, help='seconds between captures')
    parser.add_argument('--source', default=svc.DEFAULT_SOURCE_NAME, help='video_source -n name')
    parser.add_argument('-p', '--psm-name', default='PSM1', choices=['PSM1', 'PSM2', 'PSM3'])
    parser.add_argument('--no-kinematics', action='store_true',
                        help='record images only (no ROS/dVRK); otherwise every pair is saved with the kinematics')

    ral = rec = None
    if '--no-kinematics' in sys.argv[1:]:
        args = parser.parse_args()
    else:
        import crtk
        import dvrk_camera_registration
        from robot_kinematics_recorder import KinematicsRecorder
        args = parser.parse_args(crtk.ral.parse_argv(sys.argv[1:]))
        ral = crtk.ral('charuco_image_generation')
        arm = dvrk_camera_registration.ARM(ral, arm_name=args.psm_name, expected_interval=0.5)
        rec = KinematicsRecorder(ral, arm, args.psm_name)
        ral.spin()
        ral.check_connections()

    os.makedirs(args.output_dir, exist_ok=True)
    kin_path = os.path.join(args.output_dir, 'kinematics.json')
    kin_records = json.load(open(kin_path)) if (rec and os.path.exists(kin_path)) else []
    print(f'Saving pairs to {args.output_dir}/ as left-NNNN.png / right-NNNN.png every {args.interval}s'
          + (f' (+ robot kinematics in {kin_path})' if rec else ' (no kinematics)'))

    count = 0
    while os.path.exists(f'{args.output_dir}/left-{count:04d}.png'):   # resume numbering
        count += 1
    last_save = 0.0
    with svc.StereoVideoCapture(args.source) as capture:
        print('Waiting for synced image pairs...')
        try:
            while ral is None or not ral.is_shutdown():
                time.sleep(0.01)
                if time.time() - last_save < args.interval:
                    continue
                frame = capture.latest()
                if frame is None:
                    continue
                kin = None
                if rec is not None:
                    try:
                        kin = rec.snapshot()
                    except (TimeoutError, RuntimeError) as e:
                        print(f'Skipping pair, kinematics not available: {e}')
                        last_save = time.time()
                        continue
                last_save = time.time()
                lfname = f'{args.output_dir}/left-{count:04d}.png'
                rfname = f'{args.output_dir}/right-{count:04d}.png'
                cv2.imwrite(lfname, frame.left)
                cv2.imwrite(rfname, frame.right)
                if kin is not None:
                    kin_records.append(dict(frame_index=count, left_image=os.path.basename(lfname),
                                            right_image=os.path.basename(rfname), **kin))
                    with open(kin_path, 'w') as f:
                        json.dump(kin_records, f, indent=1)
                print(f'Saved pair {count}: {lfname}, {rfname}' + (' + kinematics' if kin else ''))
                count += 1
        except KeyboardInterrupt:
            pass
    if ral is not None:
        ral.shutdown()


if __name__ == '__main__':
    main()
