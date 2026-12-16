"""Minimal MuJoCo capsule/sphere regression (not the real drawer scene)."""
import numpy as np
import mujoco
from research.arm_hand.drawer_approach_geometry import DrawerCollisionGeometry


class SyntheticEnv:
    def __init__(self):
        dummy="".join(
            f'<body name="robot-dummy{i}" pos="0 0 {1+i*.1}">'
            '<joint type="hinge" range="-3 3"/>'
            '<inertial pos="0 0 0" mass=".03" diaginertia=".001 .001 .001"/>'
            '</body>' for i in range(22)
        )
        xml=f"""<mujoco><compiler angle="radian"/>
          <worldbody>
            <body name="robot-test">
              <joint type="slide" axis="1 0 0" range="-.1 .1"/>
              <geom name="tip-capsule" type="capsule" size=".012 .01" mass=".1"/>
            </body>
            {dummy}
            <body name="drawer"><joint type="slide" axis="0 1 0" range="0 .16"/>
              <geom name="handle" type="sphere" pos=".05 0 0" size=".009" mass=".4"/>
            </body>
          </worldbody></mujoco>"""
        self.model=mujoco.MjModel.from_xml_string(xml)
        self.data=mujoco.MjData(self.model)
        self.kin_data=mujoco.MjData(self.model)
        self.dadr=np.arange(23)
        self.drawer_dadr=23
        mujoco.mj_forward(self.model,self.data)

    def state(self):
        return self.data.qpos[:23].copy(),self.data.qvel[:23].copy()

    def update_kinematics(self,q):
        self.kin_data.qpos[:]=self.data.qpos
        self.kin_data.qpos[:23]=q
        mujoco.mj_fwdPosition(self.model,self.kin_data)


if __name__=="__main__":
    env=SyntheticEnv()
    geom=DrawerCollisionGeometry(env,margin=.002,activation_distance=.06)
    q=np.zeros(23)
    v=np.zeros(23)
    v[0]=.1
    d,pair=geom.clearance(q)
    assert abs(d-.029)<1e-6,(d,pair)
    rows=geom.rows(q,v)
    assert rows.A.shape==(1,23)
    assert abs(rows.A[0,0]+1)<1e-6,rows.A
    assert abs(rows.b[0]-(.8-16*.027))<1e-5,rows.b
    q[0]=.04
    d,pair=geom.clearance(q)
    assert d<0,(d,pair)
    assert geom.penetrations()
    print("PASS: MuJoCo capsule/sphere signed-distance, witness-point gradient, ECBF row, penetration.")
