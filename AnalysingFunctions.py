from scipy.spatial.transform import Rotation as R
import numpy as np
import math


def get_signed_angular_offset(current_head_rotation, armed_forward):
    """
    Calculates yaw/pitch offset from a current rotation to a target forward direction.
    """
    # Convert the world-space 'armed_forward' vector into the head's local space.
    # This tells us where the 'armed_forward' is relative to where we are currently looking.
    local_offset_vector = current_head_rotation.inv().apply(armed_forward)

    # In Unity's coordinate system:
    # Yaw is rotation around the Y-axis, determined by the vector's X and Z components.
    yaw = np.arctan2(local_offset_vector[0], local_offset_vector[2]) * 180 / np.pi
    # Pitch is rotation around the X-axis, determined by the vector's Y and Z components.
    pitch = np.arctan2(local_offset_vector[1], local_offset_vector[2]) * 180 / np.pi

    return np.array([yaw, pitch])


def get_direction(offset):
    """
    Determines the primary direction ("Up", "Down", "Left", "Right") from an offset.
    """
    # offset[0] is yaw (Left/Right), offset[1] is pitch (Up/Down)
    if np.abs(offset[0]) > np.abs(offset[1]):
        return "Right" if offset[0] < 0 else "Left"
    else:
        return "Up" if offset[1] < 0 else "Down"


def project_on_plane(vector_to_project, plane_normal):
    """
    Projects a vector onto a plane defined by a normal (equivalent to Vector3.ProjectOnPlane).
    """
    # Formula: v_proj = v - (v . n / ||n||^2) * n
    return (
        vector_to_project
        - np.dot(vector_to_project, plane_normal)
        / np.dot(plane_normal, plane_normal)
        * plane_normal
    )


def signed_angle(vec1, vec2, axis):
    """
    Calculates the signed angle in degrees between two vectors around an axis.
    """
    # Normalize the input vectors to be safe
    vec1_norm = vec1 / np.linalg.norm(vec1)
    vec2_norm = vec2 / np.linalg.norm(vec2)

    # Calculate the angle using the dot product
    unsigned_angle_rad = np.arccos(np.clip(np.dot(vec1_norm, vec2_norm), -1.0, 1.0))

    # Determine the sign using the cross product
    cross_product = np.cross(vec1_norm, vec2_norm)
    if np.dot(axis, cross_product) < 0:
        return -np.degrees(unsigned_angle_rad)
    else:
        return np.degrees(unsigned_angle_rad)


def calculate_gesture_data(df):
    """
    Calculates offset and tilt angle for a DataFrame of Unity head tracking data.

    The first row is treated as the "armed" state.

    Args:
        df (pd.DataFrame): DataFrame with columns for head rotation quaternions.
                           Expected columns: ['headRotation_x', 'headRotation_y',
                                             'headRotation_z', 'headRotation_w']

    Returns:
        pd.DataFrame: The original DataFrame with new columns for the calculated data.
    """
    # Define base vectors in Unity's local coordinate system
    local_forward = np.array([0, 0, 1])
    local_up = np.array([0, 1, 0])

    # --- 1. Establish the "Armed" State from the first row ---
    armed_state = df.iloc[0]
    armed_quat = armed_state[
        ["headRotation_x", "headRotation_y", "headRotation_z", "headRotation_w"]
    ].values

    # Create the rotation object for the armed state.
    # Scipy's from_quat expects [x, y, z, w], which matches the column order.
    armed_rotation = R.from_quat(armed_quat)

    # Calculate and store the world-space vectors for the armed state.
    # It's more robust to derive these from the quaternion than to use the separate headForward columns.
    armed_forward = armed_rotation.apply(local_forward)
    armed_up = armed_rotation.apply(local_up)

    # Prepare lists to store the results
    offsets = [np.array([0, 0])]  # First row has no offset relative to itself
    directions = ["Start"]
    tilt_angles = [0.0]

    # --- 2. Iterate through the rest of the DataFrame ---
    for i in range(1, len(df)):
        current_state = df.iloc[i]
        current_quat = current_state[
            ["headRotation_x", "headRotation_y", "headRotation_z", "headRotation_w"]
        ].values

        # Create the rotation object for the current state
        current_head_rotation = R.from_quat(current_quat)

        # Derive current forward and up vectors
        current_head_forward = current_head_rotation.apply(local_forward)
        current_head_up = current_head_rotation.apply(local_up)

        # --- 3. Run Calculations for the current row ---

        # Calculate yaw/pitch offset
        offset = get_signed_angular_offset(current_head_rotation, armed_forward)
        offsets.append(offset)

        # Determine gesture direction
        directions.append(get_direction(offset))

        # Calculate tilt angle
        ref_up = project_on_plane(armed_up, armed_forward)
        cur_up = project_on_plane(current_head_up, current_head_forward)
        tilt = signed_angle(ref_up, cur_up, armed_forward)
        tilt_angles.append(tilt)

    # --- 4. Add results as new columns to the DataFrame ---
    df_results = df.copy()
    df_results[["offset_yaw", "offset_pitch"]] = offsets
    df_results["gesture_direction"] = directions
    df_results["tilt_angle"] = tilt_angles
    df_results["offset"] = (
        df_results["offset_yaw"] ** 2 + df_results["offset_pitch"] ** 2
    ).apply(math.sqrt)

    return df_results
