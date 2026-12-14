"""The robot: a Franka Emika Panda with the Franka Hand on a mobile chassis with a lift.

    model       the arm, chassis and hand, their parameters, names and MuJoCo model
    kinematics  Robot: configuration, FK, IK, collision queries
    control     joint impedance, chassis tracking, the jaw servo, external torques
    commands    move, grip, wait
    sensors     the robot's own head and wrist cameras
"""
