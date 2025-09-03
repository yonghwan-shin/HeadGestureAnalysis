# %%
from FileHandling import *

# 'time', 'state', 'left_eye_confidence', 'right_eye_confidence',
# 'left_eye_enabled', 'right_eye_enabled', 'HeadEyeAngularOffset',
# 'gazeSD', 'headAverageAngularVelocity', 'movementIndicator',
# 'triggeredGestureDirection', 'tiltAngle', 'GestureDirection',
# 'GestureMode', 'offsetMag', 'eyeAverageVelocity', 'eyeCurrentVelocity',
# 'gazeUnderVelocity', 'gazeUnderSD', 'gazeOnTarget', 'headPosition_x',
# 'headPosition_y', 'headPosition_z', 'headRotation_x', 'headRotation_y',
# 'headRotation_z', 'headRotation_w', 'headForward_x', 'headForward_y',
# 'headForward_z', 'left_eye_position_x', 'left_eye_position_y',
# 'left_eye_position_z', 'right_eye_position_x', 'right_eye_position_y',
# 'right_eye_position_z', 'left_eye_direction_x', 'left_eye_direction_y',
# 'left_eye_direction_z', 'right_eye_direction_x',
# 'right_eye_direction_y', 'right_eye_direction_z', 'targetPosition_x',
# 'targetPosition_y', 'targetPosition_z', 'offset_x', 'offset_y'
# %%
data = read_file(3, "CROSS", 0, 0)
# data.eyeAverageVelocity.plot()
# data.HeadEyeAngularOffset.plot()
# plt.show()

total_trial_time: float = data.time.values[-1]


# %% # TODO: An algorithm for detecting gestures and states.
# %%
def print_hi(name):
    # Use a breakpoint in the code line below to debug your script.
    print(f"Hi, {name}")  # Press ⌘F8 to toggle the breakpoint.
    d = read_file(0, "CROSS", 0, 0)
    print(d)


# Press the green button in the gutter to run the script.
if __name__ == "__main__":
    print_hi("PyCharm")
