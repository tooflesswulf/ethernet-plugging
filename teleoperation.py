from robot.interrupt_sequence import interrupt     # not agent.utils.robot_utils: that imports torch
from robot import robot_execution
from robot.env import URPose, GRIP_OPEN, GRIP_CLOSED
import argparse
from robot import fdcc
import numpy as np
import time
import os

GRIP_WIDTH_MM = 10
GRIP_FORCE_N = 40
GRIP_SPEED_MMPS = 50
GRIP_PULLBACK_MM = 10
STIFF_Z_K = 3000.0     # [N/m] on base z while Cross is toggled on, to push the plug in (the click)


class Teleoperation(robot_execution.RobotExecution):
    # port_pose = URPose(x=-0.1269, y=0.5979, z=0.0730, rx=1.7296, ry=1.7668, rz=-0.760357)
    # release_pose = URPose(x=-0.0297, y=0.7031, z=0.0813, rx=-2.1029, ry=-2.0230, rz=-0.4256)

    port_pose = URPose(x=-0.1205, y=0.4358, z=0.0489, rx=1.7429, ry=1.5768, rz=-0.7897)
    unplug_pose = URPose(x=-0.1242, y=0.4285, z=0.0053, rx=1.6390, ry=1.6874, rz=-0.7822)
    release_pose1 = URPose(x=0.0120, y=0.7152, z=0.0271, rx=-1.8993, ry=-1.7929, rz=-0.4988)
    release_pose2 = URPose(x=-0.2713, y=0.5808, z=0.0271, rx=-1.8993, ry=-1.7928, rz=-0.4988)
    last_obs = None
    stiff_z = False

    @staticmethod
    def add_args(parser):
        pass

    def args2metadata(self, args):
        meta = {}
        meta['id'] = args.id
        meta['grip_width_mm'] = GRIP_WIDTH_MM
        meta['grip_force_n'] = GRIP_FORCE_N
        meta['grip_speed_mmps'] = GRIP_SPEED_MMPS
        meta['grip_pullback_mm'] = GRIP_PULLBACK_MM

        # RNG for target port selection
        # targ_port = random.randint(1, 4)
        # meta['target_port'] = targ_port
        return meta

    def pre_reset(self):
        """Print info to operator at start of teleop session."""
        # print(f'Target port = {self.data["target_port"]}')
        pass

    def toggle_stiff_z(self):
        """
        Cross: leave force mode (as Triangle does), then base z stiff (STIFF_Z_K), the rest
        at the fdcc.toml gains; again: back. Ramped, and a force held in the port is kept
        (fdcc.py step 2a). The leash still caps the spring push at [teleop] leash_N.
        """
        self.stiff_z = not self.stiff_z
        if self.stiff_z:
            if self.iface.adaptive_mode:    # the z-force loop at 10x K would be 10x faster
                self.iface.adaptive_mode = False
                self.iface.deactivate_adaptive_mode()
            K = fdcc._six(self.env.imp.p.K)
            K[2] = STIFF_Z_K
            self.env.set_gains(K=K, frame='base')
        else:
            self.env.restore_gains()
        print(f'\nstiff z {"ON" if self.stiff_z else "off"}')

    def get_action(self):
        if self.iface.act.get('toggle_stiff_z'):
            self.toggle_stiff_z()
        if self.last_obs and self.last_obs['network_status']:
            print('Autodetected plugin!')
            return self.unplug_and_release()
        if self.iface.dualsense.state.DpadDown:
            return self.move_to_port()
        if self.iface.dualsense.state.DpadUp:
            return self.unplug_and_release()
        des_pose = URPose(*self.iface.target_pose)
        des_gripper = self.iface.gripper_state
        des_zforce = self.iface.target_zforce
        adaptive_mode = self.iface.adaptive_mode
        return des_pose, des_gripper, adaptive_mode, des_zforce

    def move_to_port(self):
        self.stiff_z = False            # the sequence sets its own gains, then restores
        seq = interrupt(self)
        seq.move_relative([0, 0, .02, 0, 0, 0], speed=.05)
        seq.move_to(self.port_pose)
        return self.get_action()

    def unplug_and_release(self):
        self.stiff_z = False
        seq = interrupt(self)
        seq.release()               # let go of the push before the fingers let go of the plug
        seq.gripper(GRIP_OPEN)
        seq.move_to(self.unplug_pose)
        seq.gripper(GRIP_CLOSED)
        seq.move_relative([0, 0, .03, 0, 0, 0], speed=.05)

        r1, r2 = self.release_pose1, self.release_pose2
        rel = np.array(self.release_pose1)
        rel[:2] = np.random.uniform([r1.x, r1.y], [r2.x, r2.y])
        seq.move_to(URPose(*rel))
        seq.gripper(GRIP_OPEN)
        seq.wait(1) \
            .then(lambda _: print('Released! Safe to exit.')) \
            .then(lambda _: self.stop())
        return self.get_action()

    _info_t = 0.

    def runtime_info(self):
        """FDCC diagnostics every 0.5 s, one scrolling line per window (see Env.fdcc_stats)."""
        s = self.env.fdcc_stats()
        net = self.last_obs['network_status']
        # print(f'loop {s['hz']:4.0f} Hz  F {s['F']:4.1f} N', end='\r')
        print(f'Pose {URPose(*self.last_obs['state']['actual_pose'])}', end='\r')
        return

        now = time.perf_counter()
        if now - self._info_t < 0.5:
            return
        self._info_t = now
        s = self.env.fdcc_stats()
        net = self.last_obs['network_status']
        print(f"loop {s['hz']:4.0f} Hz  dt<={s['dt_max_ms']:4.1f} ms  cpu<={s['work_max_ms']:3.1f} ms  slow {s['slow']:3d} | "
              f"F {s['F']:4.1f} N (max {s['F_max']:4.1f})  tau {s['tau']:4.2f} Nm  F@c {s['F_c']:4.1f} N | "
              f"err {s['e_mm']:4.1f} mm {s['e_deg']:4.1f} deg (max {s['e_max_mm']:4.1f} mm)  leash {s['leash_pct']:3.0f}% | "
              f"v {s['v_mm_s']:4.1f} mm/s (max {s['v_max_mm_s']:4.1f})  at vmax {s['vsat_pct']:3.0f}%  ff {s['ff_min']:.2f} | "
              f"{s['state']}  net {int(net)}")

    def __init__(self, args, record_images=True):
        control_freq = 100
        home_pose = URPose(-0.147, 0.612, 0.184, 2.44, 2.44, 0.633)  # low-position (cable easy to see)

        data_path = None if args.debug else args.path
        metadata = self.args2metadata(args)
        super().__init__(home_pose=home_pose, control_freq=control_freq,
                         gforce=GRIP_FORCE_N, gwidth=GRIP_WIDTH_MM,
                         gspeed=GRIP_SPEED_MMPS, gpullback=GRIP_PULLBACK_MM,
                         env_metadata=metadata, show_image=True,
                         path=data_path, record_images=record_images)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Teleoperation script for Ethernet Plugging task')
    parser.add_argument('--path', type=str,
                        default='/home/atkesonlab4/Desktop/YiqiProject/100%_Project/dataset/ethernet_plugin_unplug',
                        help='Base dataset directory')
    parser.add_argument('--id', type=int, default=None,
                        help='Episode ID (default: next available)')
    parser.add_argument('-d', '--debug', action=argparse.BooleanOptionalAction, default=False)
    Teleoperation.add_args(parser)

    args = parser.parse_args()
    if args.id is None and not args.debug:
        indices = [
            int(d.removeprefix('episode'))
            for d in os.listdir(args.path)
            if d.startswith('episode') and d.removeprefix('episode').isdigit()
        ] if os.path.exists(args.path) else []
        args.id = max(indices, default=0) + 1
        print(f'Auto-selected episode ID: {args.id}')

    if not args.debug:
        print(f"Saving data to: {args.path}, Episode {args.id}")
    os.makedirs(args.path, exist_ok=True)
    teleop = Teleoperation(args)
    teleop.run()
