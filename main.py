# %%
import itertools
import math

import matplotlib.pyplot
import matplotlib.pyplot as plt

from AnalysingFunctions import *
from FileHandling import *
import seaborn as sns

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

subjects = range(17)
# subjects = range(5)
repetitions = [1, 2, 3]
summary = pd.DataFrame(
    columns=[
        "subject",
        "repetition",
        "fixation_count",
        "data",
        "duration",
        "direction",
        "offset",
        "offset_yaw",
        "offset_pitch",
        "tilt_angle",
    ]
)
for s, r in itertools.product(subjects, repetitions):
    try:
        data = read_second_file(s, r)
        data["armed"] = data["gazeUnderVelocity"] & data["gazeUnderSD"]
        starts = data.index[
            (data["armed"] == True) & (data["armed"].shift(1, fill_value=None) != True)
        ]
        ends = data.index[
            (data["armed"] != True) & (data["armed"].shift(1, fill_value=None) == True)
        ]

        # If the last chunk ends at the end of the dataframe, add an extra end index
        if len(ends) < len(starts):
            ends = ends.append(pd.Index([data.index[-1] + 1]))

        # Pair start and end-1 (inclusive end) for each chunk
        armed_chunks = list(zip(starts, ends - 1))
        fixation_count = 0
        for chunk in armed_chunks:
            d = data.loc[chunk[0] : chunk[1]]
            if d.time.values[-1] - d.time.values[0] > 0.3:  # 300 ms

                # print(d.time.values[-1] - d.time.values[0])
                d_gesture = d[d.time > d.time.values[0] + 0.3]
                result_df = calculate_gesture_data(d_gesture)
                row = result_df.offset.argmax()
                direction = result_df.gesture_direction.values[row]
                offset = result_df.offset.values[row]
                offset_yaw = result_df.offset_yaw.values[row]
                offset_pitch = result_df.offset_pitch.values[row]
                tilt_row = result_df.tilt_angle.abs().argmax()
                tilt_angle = result_df.tilt_angle.values[tilt_row]
                trial_summary = {
                    "subject": s,
                    "repetition": r,
                    "fixation_count": fixation_count,
                    "data": result_df,
                    "duration": d.time.values[-1] - d.time.values[0],
                    "direction": direction,
                    "offset": offset,
                    "offset_yaw": offset_yaw,
                    "offset_pitch": offset_pitch,
                    "tilt_angle": tilt_angle,
                }
                summary.loc[len(summary)] = trial_summary
                fixation_count += 1

    # trial_summary = {
    #     "subject": s,
    #     "repetition": r,
    #     "fixation_count": fixation_count,
    # }

    except Exception as e:
        print(s, r)

summary = summary[summary.duration < 6]
summary = summary[summary.offset < 40]
summary = summary[summary.direction != "Start"]


# %%
def dwell_config(d, dir, th_d):

    if dir == "Up":
        # mask = d[d.offset_pitch < -th_d]
        mask = d.offset_pitch < -th_d
    elif dir == "Down":
        mask = d.offset_pitch > th_d
    elif dir == "Left":
        mask = d.offset_yaw > th_d
    elif dir == "Right":
        mask = d.offset_yaw < -th_d
    else:
        return None

    groups = (mask != mask.shift()).cumsum()
    valid_groups = d[mask].groupby(groups[mask])
    durations = valid_groups["time"].agg(lambda x: x.iloc[-1] - x.iloc[0])
    if len(durations) == 0:
        return None
    return durations.max()


def dwell_config_tilt(d, th_d):
    if d.tilt_angle.mean() > 0:
        mask = d.tilt_angle > th_d
    else:
        mask = d.tilt_angle < -th_d

    groups = (mask != mask.shift()).cumsum()
    valid_groups = d[mask].groupby(groups[mask])
    durations = valid_groups["time"].agg(lambda x: x.iloc[-1] - x.iloc[0])
    if len(durations) == 0:
        return None
    return durations.max()


# temp_data["distances"] = temp_data.apply(
#     lambda x: np.sqrt(
#         (point_x - x.horizontal_offset) ** 2 + (point_y - x.vertical_offset) ** 2
#     ),
#     axis=1,
# )
for i in range(20):
    summary["dwell_time_" + str(i)] = summary.apply(
        lambda y: dwell_config(y.data, y.direction, i),
        axis=1,
    )
# %%

cols = [f"dwell_time_{i}" for i in range(1, 20)]
df_melt = summary[cols].melt(var_name="dwell_index", value_name="value")
df_melt["dwell_index"] = (
    df_melt["dwell_index"].str.replace("dwell_time_", "").astype(int)
)

sns.boxplot(data=df_melt, x="dwell_index", y="value", showfliers=False)
plt.show()

# %%
print(summary.groupby([summary.repetition]).fixation_count.count())
print(summary.groupby([summary.direction]).fixation_count.count())

# sns.histplot(data=summary, x="duration", bins=200)
# plt.xlim(0, 6)
# plt.title("duration")
# plt.show()
#
# sns.histplot(data=summary, x="offset", bins=200)
# plt.xlim(0, 40)
# plt.title("Offset")
# plt.show()
plt.figure(figsize=(4, 8))
sns.histplot(
    data=summary,
    x="offset_yaw",
    bins=200,
    alpha=0.4,
    label="Yaw",
    kde=True,
    stat="density",
)
# plt.xlim(-20, 20)
# plt.title("Offset_Yaw")
# plt.show()

sns.histplot(
    data=summary,
    x="offset_pitch",
    bins=200,
    alpha=0.4,
    label="Pitch",
    kde=True,
    stat="density",
)
# summary.offset_pitch.hist(
#     bins=200,
# )
# plt.xlim(-20, 20)
# plt.title("Offset_Pitch")
# plt.show()

sns.histplot(
    data=summary,
    x="tilt_angle",
    bins=200,
    alpha=0.4,
    label="Tilt",
    kde=True,
    stat="density",
)
plt.xlim(-20, 20)
plt.title("Offset_tilt")
plt.legend()
plt.show()
# %%


for c in ["offset_yaw", "offset_pitch", "tilt_angle"]:
    sns.histplot(
        data=summary,
        x=c,
        hue="repetition",
        kde=True,
        bins=100,
        palette="bright",
        stat="density",
        alpha=0.2,
        # cumulative=True,
        common_norm=False,
        # log_scale=True
    )
    plt.xlim(-20, 20)

    plt.title(c)

    plt.rcParams["figure.figsize"] = (10, 5)
    plt.show()
# %%

pd.set_option("display.max_column", 500)
pd.set_option("display.max_rows", 500)

for i in [1, 2, 3]:
    pc = (
        summary[summary.repetition == i]
        .describe(percentiles=[0.05, 0.25, 0.5, 0.75, 0.95])
        .T
    )
    pc["IQR"] = pc["75%"] - pc["25%"]
    print(i)
    print(pc[["mean", "std", "5%", "25%", "50%", "75%", "95%", "IQR"]])
# from scipy.stats import shapiro
#
# for i in [1, 2, 3]:
#     for c in ["offset_yaw", "offset_pitch", "tilt_angle"]:
#         w, p = shapiro(summary[summary.repetition == i][c])
#         print(i, c, w, p)
pc = summary.describe(percentiles=[0.05, 0.25, 0.5, 0.75, 0.95]).T
pc["IQR"] = pc["75%"] - pc["25%"]
print(i)
print(pc[["mean", "std", "5%", "25%", "50%", "75%", "95%", "IQR"]])
# %%
from itertools import combinations
from scipy.stats import ttest_ind
from scipy.stats import norm


# Cliff’s delta
def cohens_d(x, y):
    nx, ny = len(x), len(y)
    pooled_sd = np.sqrt(
        ((nx - 1) * np.var(x, ddof=1) + (ny - 1) * np.var(y, ddof=1)) / (nx + ny - 2)
    )
    return (np.mean(x) - np.mean(y)) / pooled_sd


def cliffs_delta(x, y):
    import numpy as np

    x = np.array(x)
    y = np.array(y)
    return (np.sum(x[:, None] > y) - np.sum(x[:, None] < y)) / (len(x) * len(y))


# activities = ["Reading", "Searching", "Puzzle"]
metrics = ["offset", "offset_yaw", "offset_pitch", "tilt_angle"]
groups = [1, 2, 3]

rows = []
for metric in metrics:
    for g1 in groups:
        for g2 in groups:
            if g1 < g2:
                x = summary[summary["repetition"] == g1][metric]
                y = summary[summary["repetition"] == g2][metric]
                rows.append(
                    {
                        "metric": metric,
                        "group1": g1,
                        "group2": g2,
                        "cohens_d": cohens_d(x, y),
                        "cliffs_delta": cliffs_delta(x, y),
                    }
                )

effect_df = pd.DataFrame(rows)
print(effect_df)
# %%d
df = summary.copy()
# df.rename(columns={"repetition": "activity"}, inplace=True)
df["activity"] = df["repetition"].replace({1: "Reading", 2: "Searching", 3: "Puzzle"})
df["Yaw Offset"] = df["offset_yaw"]
df["Pitch Offset"] = df["offset_pitch"]
df["Tilt Angle"] = df["tilt_angle"]


metrics = [
    # "offset",
    # "offset_yaw",
    # "offset_pitch",
    # "tilt_angle",
    "Yaw Offset",
    "Pitch Offset",
    "Tilt Angle",
]
df_long = df.melt(
    id_vars=["activity"], value_vars=metrics, var_name="metric", value_name="value"
)

sns.set_context("paper", font_scale=1.2)
sns.set_style("whitegrid")


plt.figure(figsize=(12, 8))
sns.boxenplot(
    data=df_long,
    x="value",
    y="metric",
    hue="activity",
    orient="h",
    linewidth=0.8,
    showfliers=True,
)
plt.xlabel("Value")
plt.ylabel("Metric")
plt.title("Horizontal Boxen Plots for Each Activity")
plt.tight_layout()
# plt.show()
plt.savefig("Activity.pdf", dpi=300, bbox_inches="tight")
# plt.figure(figsize=(14, 10))
# for i, metric in enumerate(metrics, 1):
#     plt.subplot(2, 2, i)
#     # sns.boxplot(data=summary, x="repetition", y=metric)
#     # sns.ecdfplot(data=summary, x=metric, hue="repetition")
#     # joypy.joyplot(summary,by='repetition',column=metric,alpha=0.6)
#     sns.boxenplot(data=summary, x="repetition", y=metric, orient="h")
#     plt.title(metric)
#     plt.xlabel("Activity (1=Reading, 2=Searching, 3=Puzzle)")
# plt.tight_layout()
# plt.show()
# %%
df = summary.copy()

df["StartPoint"] = df.apply(
    lambda x: get_signed_angular_offset(
        R.from_quat(
            x.data[
                ["headRotation_x", "headRotation_y", "headRotation_z", "headRotation_w"]
            ].values[0]
        ),
        x.data[
            ["left_eye_direction_x", "left_eye_direction_y", "left_eye_direction_z"]
        ].values[0],
    ),
    axis=1,
)
df[["StartYaw", "StartPitch"]] = pd.DataFrame(df["StartPoint"].tolist(), index=df.index)
df["StartYaw"] = df["StartYaw"] - 3
df["activity"] = df["repetition"].replace({1: "Reading", 2: "Searching", 3: "Puzzle"})
# %%
df["distance"] = ((df["StartYaw"] ** 2) + (df["StartPitch"] ** 2)).apply(math.sqrt)
# %%
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse


def confidence_ellipse(x, y, ax, n_std=2.0, **kwargs):
    """
    Draw a confidence ellipse of width/height equal to `n_std` standard deviations.
    n_std = 2.0 ≈ 95% confidence for normal distributions
    """
    if x.size != y.size:
        raise ValueError("x and y must be the same size")

    cov = np.cov(x, y)
    pearson = cov[0, 1] / np.sqrt(cov[0, 0] * cov[1, 1])

    # Ellipse radii in x, y
    ell_radius_x = np.sqrt(1 + pearson)
    ell_radius_y = np.sqrt(1 - pearson)

    ellipse = Ellipse(
        (0, 0), width=ell_radius_x * 2, height=ell_radius_y * 2, fill=False, **kwargs
    )

    scale_x = np.sqrt(cov[0, 0]) * n_std
    scale_y = np.sqrt(cov[1, 1]) * n_std

    ellipse.set_transform(
        plt.matplotlib.transforms.Affine2D()
        .rotate_deg(45)
        .scale(scale_x, scale_y)
        .translate(np.mean(x), np.mean(y))
        + ax.transData
    )

    return ax.add_patch(ellipse)


fig, ax = plt.subplots(figsize=(6, 6))
ax.scatter(df["StartYaw"], df["StartPitch"], alpha=0.1, marker="x")

plt.xlim(-30, 30)
plt.ylim(-30, 30)

ax.set_aspect("equal", "box")
ax.scatter(
    np.mean(df["StartYaw"].values),
    np.mean(df["StartPitch"].values),
    color="red",
    s=80,
    marker="x",
)
confidence_ellipse(
    df["StartYaw"].values,
    df["StartPitch"].values,
    ax,
    n_std=2.0,
    edgecolor="red",
    facecolor="none",
    linewidth=2,
)
ax.axvline(np.mean(df["StartYaw"].values), color="gray", linestyle="--", linewidth=1)
ax.axhline(np.mean(df["StartPitch"].values), color="gray", linestyle="--", linewidth=1)

ax.set_xlabel("Yaw (deg)")
ax.set_ylabel("Pitch (deg)")
ax.set_title("Yaw and Pitch of Start Point")
plt.savefig("StartPoint.pdf", dpi=300, bbox_inches="tight")
# plt.show()

# %% Plot : yaw and pitch
from matplotlib.patches import Rectangle

df = summary.copy()
fig, ax = plt.subplots(figsize=(6, 6))
ax.scatter(df["offset_yaw"], df["offset_pitch"], alpha=0.1, marker="x")

ax.set_aspect("equal", "box")
confidence_ellipse(
    df["offset_yaw"].values,
    df["offset_pitch"].values,
    ax,
    n_std=2.0,
    edgecolor="red",
    facecolor="none",
    linewidth=2,
    label=r"$2\sigma$",
)
confidence_ellipse(
    df["offset_yaw"].values,
    df["offset_pitch"].values,
    ax,
    n_std=3.0,
    edgecolor="orange",
    facecolor="none",
    linewidth=2,
    label=r"$3\sigma$",
)
ax.scatter(
    np.mean(df["offset_yaw"].values),
    np.mean(df["offset_pitch"].values),
    color="red",
    s=80,
    marker="x",
)
rect = Rectangle(
    (-25, -15),  # (x,y) bottom-left corner
    50,  # width  (25 - (-25))
    27.5,  # height (12.5 - (-15))
    fill=False,
    edgecolor="blue",
    linestyle=":",
    linewidth=2,
)
ax.add_patch(rect)
ax.text(
    -25 + 50 / 2,  # x center
    -15 + 27.5 + 0.5,  # slightly above top
    "Long Threshold",
    ha="center",
    va="bottom",
    fontsize=10,
    color="blue",
)
rect2 = Rectangle(
    (-25 / 2, -15 / 2),  # (x,y) bottom-left corner
    50 / 2,  # width  (25 - (-25))
    27.5 / 2,  # height (12.5 - (-15))
    fill=False,
    edgecolor="blue",
    linestyle=":",
    linewidth=2,
)
ax.add_patch(rect2)
ax.text(
    0,  # x center
    -15 / 2 + 27.5 / 2 + 0.5,  # slightly above top
    "Short Threshold",
    ha="center",
    va="bottom",
    fontsize=10,
    color="blue",
)
plt.xlim(-30, 30)
plt.ylim(-30, 30)
ax.set_title("Yaw and Pitch of Head Movement with Confidence Ellipses")
ax.legend()
# plt.show()
plt.savefig("HeadMovement.pdf", dpi=300, bbox_inches="tight")
# %%
activities = df["activity"].unique()

fig, ax = plt.subplots(figsize=(6, 6))

# Optional: define colors if you want fixed ones
colors = ["tab:blue", "tab:orange", "tab:green"]

for i, act in enumerate(activities):
    sub = df[df["activity"] == act]
    x = sub["StartYaw"].values
    y = sub["StartPitch"].values

    # Scatter for this activity
    ax.scatter(x, y, alpha=0.7, s=20, label=f"{act}", color=colors[i % len(colors)])

    # Ellipse for this activity
    confidence_ellipse(
        x, y, ax, n_std=2.0, edgecolor=colors[i % len(colors)], linewidth=2
    )

    # Mean marker
    mean_x = x.mean()
    mean_y = y.mean()
    ax.scatter(mean_x, mean_y, marker="x", s=120, color=colors[i % len(colors)])

    ax.axvline(mean_x, color=colors[i % len(colors)], linestyle="--", linewidth=1)
    ax.axhline(mean_y, color=colors[i % len(colors)], linestyle="--", linewidth=1)

ax.set_aspect("equal", "box")
ax.set_xlabel("Yaw (deg)")
ax.set_ylabel("Pitch (deg)")
ax.set_title("Yaw–Pitch of Start Point by Activity")
plt.xlim(-30, 30)
plt.ylim(-30, 30)

ax.legend()
plt.tight_layout()
# plt.savefig("StartPoint_by_Activity.pdf", dpi=300, bbox_inches="tight")
plt.show()

# %%
df = summary.copy()
# Left
left = df[df.direction == "Left"]
right = df[df.direction == "Right"]
up = df[df.direction == "Up"]
down = df[df.direction == "Down"]
print("left", len(left))
print("right", len(right))
print("up", len(up))
print("down", len(down))
print("direction total", len(left) + len(up) + len(down) + len(right))
print("tiltleft", len(df[df.tilt_angle > 0]))
print("tiltright", len(df[df.tilt_angle <= 0]))

# %%
# tilt_left = df[df.direction == "Tilt"]
# right = df[df.direction == "Right"]
print("-------------HALF threshold-------------")
print("left", len(left[left.offset_yaw > 25 / 2]) / 240)
print(
    "right",
    len(right[right.offset_yaw < -25 / 2]) / 240,
)
print(
    "up",
    len(up[up.offset_pitch < -15 / 2]) / 240,
)
print(
    "down",
    len(down[down.offset_pitch > 12.5 / 2]) / 240,
)
print(
    "tilt_left",
    len(df[df.tilt_angle > 22.5 / 2]) / 240,
)
print(
    "tilt_right",
    len(df[df.tilt_angle < -22.5 / 2]) / 240,
)

print("-------------LONG threshold-------------")
print(
    "left",
    len(left[left.offset_yaw > 25]) / 240,
)
print(
    "right",
    len(right[right.offset_yaw < -25]) / 240,
)
print(
    "up",
    len(up[up.offset_pitch < -15]) / 240,
)
print(
    "down",
    len(down[down.offset_pitch > 12.5]) / 240,
)
print(
    "tilt_left",
    len(df[df.tilt_angle > 22.5]) / 240,
)
print(
    "tilt_right",
    len(df[df.tilt_angle < -22.5]) / 240,
)

# %%
for i in [25, 15, 12.5, 7.5, 6.25]:
    summary["dwell_time_" + str(i)] = summary.apply(
        lambda y: dwell_config(y.data, y.direction, i),
        axis=1,
    )
for i in [22.5, 11.25]:
    summary["tilt_dwell_time" + str(i)] = summary.apply(
        lambda y: dwell_config_tilt(y.data, i),
        axis=1,
    )
# %%
print("-------------HALF threshold-------------")
print(
    "left",
    len(left[(left.offset_yaw > 25 / 2) & (left["dwell_time_12.5"] > 0.5)]) / 240,
)
print(
    "right",
    len(right[(right.offset_yaw < -25 / 2) & (right["dwell_time_12.5"] > 0.5)]) / 240,
)
print("up", len(up[(up.offset_pitch < -7.5) & (up["dwell_time_7.5"] > 0.5)]) / 240)
print(
    "down",
    len(down[(down.offset_pitch > -6.25) & (down["dwell_time_6.25"] > 0.5)]) / 240,
)
print(
    "tilt_left",
    len(df[(df.tilt_angle > 22.5 / 2) & (df["tilt_dwell_time11.25"] > 0.5)]) / 240,
)
print(
    "tilt_right",
    len(df[(df.tilt_angle < -22.5 / 2) & (df["tilt_dwell_time11.25"] > 0.5)]) / 240,
)
print("-------------LONG threshold-------------")
print("left", len(left[(left.offset_yaw > 25) & (left.dwell_time_25 > 0.5)]) / 240)
print("right", len(right[(right.offset_yaw < -25) & (right.dwell_time_25 > 0.5)]) / 240)
print("up", len(up[(up.offset_pitch < -15) & (up["dwell_time_15"] > 0.5)]) / 240)
print(
    "down",
    len(down[(down.offset_pitch > -12.5) & (down["dwell_time_12.5"] > 0.5)]) / 240,
)
print(
    "tilt_left",
    len(df[(df.tilt_angle > 22.5) & (df["tilt_dwell_time22.5"] > 0.5)]) / 240,
)
print(
    "tilt_right",
    len(df[(df.tilt_angle < -22.5) & (df["tilt_dwell_time22.5"] > 0.5)]) / 240,
)
# right[right.offset_yaw < -25].dwell_time_25.hist()
# plt.show()
# %%Radar Plot for false activation rate
import numpy as np
import matplotlib.pyplot as plt

# ---- Original data ----
cross_half_raw = {
    "left": 11.51012891344383,
    "right": 13.985507246376812,
    "up": 14.492753623188406,
    "down": 15.481832543443918,
    "tilt_left": 5.333333333333333,
    "tilt_right": 3.715670436187399,
}

cross_long_raw = {
    "left": 2.4861878453038675,
    "right": 3.8405797101449277,
    "up": 4.140786749482402,
    "down": 6.161137440758294,
    "tilt_left": 0.17391304347826086,
    "tilt_right": 0.7539041464728056,
}

dwell_half_raw = {
    "left": 2.6703499079189688,
    "right": 5.36231884057971,
    "up": 3.7267080745341614,
    "down": 8.688783570300158,
    "tilt_left": 1.6231884057971016,
    "tilt_right": 1.7770597738287561,
}

dwell_long_raw = {
    "left": 0.4604051565377532,
    "right": 1.0869565217391304,
    "up": 1.0351966873706004,
    "down": 3.6334913112164298,
    "tilt_left": 0.057971014492753624,
    "tilt_right": 0.2154011847065159,
}

# ---- Compass Order ----
labels = ["Right", "Tilt Right", "Up", "Tilt Left", "Left", "Down"]


def arrange(raw):
    return [
        raw["right"],
        raw["tilt_right"],
        raw["up"],
        raw["tilt_left"],
        raw["left"],
        raw["down"],
    ]


cross_half = arrange(cross_half_raw)
cross_long = arrange(cross_long_raw)
dwell_half = arrange(dwell_half_raw)
dwell_long = arrange(dwell_long_raw)

# ---- Angles ----
angles_deg = np.array([0, 45, 90, 135, 180, 270])
angles = np.deg2rad(angles_deg)


def close(values):
    return values + values[:1]


angles_closed = np.append(angles, angles[0])

cross_half_c = close(cross_half)
cross_long_c = close(cross_long)
dwell_half_c = close(dwell_half)
dwell_long_c = close(dwell_long)

# ---- Plot ----
fig, ax = plt.subplots(figsize=(10, 8), subplot_kw=dict(polar=True))

ax.plot(
    angles_closed, cross_half_c, linewidth=2.5, linestyle="--", label="CROSS – Half"
)
ax.plot(angles_closed, cross_long_c, linewidth=2.5, linestyle="-", label="CROSS – Long")
ax.plot(
    angles_closed, dwell_half_c, linewidth=2.5, linestyle="--", label="DWELL – Half"
)
ax.plot(
    angles_closed,
    dwell_long_c,
    linewidth=2.5,
    linestyle="-",
    label="DWELL – Long",
)

# ---- Set Labels & Text Size ----
ax.set_thetagrids(angles_deg, labels, fontsize=16)
ax.tick_params(axis="both", labelsize=14)

ax.set_title("False Activation Rate per Direction", fontsize=20, pad=25)

ax.set_rlabel_position(90)
max_val = max(cross_half + cross_long + dwell_half + dwell_long)
ax.set_ylim(0, max_val * 1.1)

ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.15), fontsize=12)
# ax.legend(fontsize=14)
plt.tight_layout()
plt.show()
# plt.savefig("FalseActivation_Radar.pdf", dpi=300, bbox_inches="tight")

# %% New false activation plot
import matplotlib.pyplot as plt
import numpy as np

# Axes order following the circle (CCW) with orthogonal cardinals:
labels = ["Right", "Tilt-Right", "Up", "Tilt-Left", "Left", "Down"]

# Angles in radians (0° = Right, 90° = Up, 180° = Left, 270° = Down)
angles_map = {
    "Right": 0.0,
    "Tilt-Right": np.deg2rad(45),
    "Up": np.deg2rad(90),
    "Tilt-Left": np.deg2rad(135),
    "Left": np.deg2rad(180),
    "Down": np.deg2rad(270),
}

angles = np.array([angles_map[l] for l in labels])
angles = np.concatenate((angles, [angles[0]]))  # close the polygon

# ----- Data (counts per minute) -----
# HALF threshold, no dwell
half = {
    "Up": 0.2916666666666667,
    "Right": 0.8041666666666667,
    "Down": 0.4083333333333333,
    "Left": 0.5208333333333334,
    "Tilt-Left": 0.38333333333333336,
    "Tilt-Right": 0.2875,
}

# LONG threshold, no dwell
long_ = {
    "Up": 0.08333333333333333,
    "Right": 0.22083333333333333,
    "Down": 0.1625,
    "Left": 0.1125,
    "Tilt-Left": 0.0125,
    "Tilt-Right": 0.058333333333333334,
}

# HALF threshold + dwell
half_dwell = {
    "Up": 0.075,
    "Right": 0.30833333333333335,
    "Down": 0.22916666666666666,
    "Left": 0.12083333333333333,
    "Tilt-Left": 0.11666666666666667,
    "Tilt-Right": 0.1375,
}

# LONG threshold + dwell
long_dwell = {
    "Up": 0.020833333333333332,
    "Right": 0.0625,
    "Down": 0.09583333333333334,
    "Left": 0.020833333333333332,
    "Tilt-Left": 0.004166666666666667,
    "Tilt-Right": 0.016666666666666666,
}


def values_for(labels, d):
    vals = [d[label] for label in labels]
    return np.array(vals + [vals[0]])  # close the polygon


data_series = {
    "CROSS/Short": values_for(labels, half),
    "Dwell/Short": values_for(labels, half_dwell),
    "Cross/Long": values_for(labels, long_),
    "Dwell/Long": values_for(labels, long_dwell),
}

# Determine radial max with a small margin
max_val = max(v.max() for v in data_series.values())
radius_max = max_val * 1.1

fig, ax = plt.subplots(subplot_kw={"projection": "polar"}, figsize=(8, 6))

# Plot each series (no fill, just lines)
for name, vals in data_series.items():
    if "Dwell" in name:
        ax.plot(angles, vals, linewidth=2, label=name)
    else:
        ax.plot(angles, vals, linewidth=2, label=name, linestyle="dotted")

# Axis labels at their angles
ax.set_xticks([angles_map[l] for l in labels])
ax.set_xticklabels(labels, fontsize=12)

# Radial limits and ticks
ax.set_ylim(0, radius_max)
# Optionally show radial ticks:
# ax.set_yticks([0.2, 0.4, 0.6, 0.8])
# ax.set_yticklabels(['0.2', '0.4', '0.6', '0.8'], fontsize=10)

ax.set_title("False Activation Rates (counts/min)", fontsize=14, pad=20)
ax.legend(loc="upper right", bbox_to_anchor=(1.25, 1.1), fontsize=9)

plt.tight_layout()
# plt.show()

plt.savefig("FalseActivation_Radar.pdf", dpi=300, bbox_inches="tight")
# %%
import matplotlib.pyplot as plt
import numpy as np

# ---- Base data (counts per minute) ----
half = {
    "Up": 0.2916666666666667,
    "Right": 0.8041666666666667,
    "Down": 0.4083333333333333,
    "Left": 0.5208333333333334,
    "Tilt-Left": 0.38333333333333336,
    "Tilt-Right": 0.2875,
}

long_ = {
    "Up": 0.08333333333333333,
    "Right": 0.22083333333333333,
    "Down": 0.1625,
    "Left": 0.1125,
    "Tilt-Left": 0.0125,
    "Tilt-Right": 0.058333333333333334,
}

half_dwell = {
    "Up": 0.075,
    "Right": 0.30833333333333335,
    "Down": 0.22916666666666666,
    "Left": 0.12083333333333333,
    "Tilt-Left": 0.11666666666666667,
    "Tilt-Right": 0.1375,
}

long_dwell = {
    "Up": 0.020833333333333332,
    "Right": 0.0625,
    "Down": 0.09583333333333334,
    "Left": 0.020833333333333332,
    "Tilt-Left": 0.004166666666666667,
    "Tilt-Right": 0.016666666666666666,
}


def directional_and_tilt_sums(d):
    directional = d["Up"] + d["Right"] + d["Down"] + d["Left"]
    tilt = d["Tilt-Left"] + d["Tilt-Right"]
    return directional, tilt


half_dir, half_tilt = directional_and_tilt_sums(half)
half_d_dir, half_d_tilt = directional_and_tilt_sums(half_dwell)
long_dir, long_tilt = directional_and_tilt_sums(long_)
long_d_dir, long_d_tilt = directional_and_tilt_sums(long_dwell)

conditions = ["CROSS/Short", "DWELL/Short", "CROSS/Long", "DWELL/Long"]
directional_values = [half_dir, half_d_dir, long_dir, long_d_dir]
tilt_values = [half_tilt, half_d_tilt, long_tilt, long_d_tilt]

# ---- Bar plot ----
x = np.arange(len(conditions))
width = 0.35  # bar width

fig, ax = plt.subplots(figsize=(6, 4))

bars_dir = ax.bar(x - width / 2, directional_values, width, label="Directional")
bars_tilt = ax.bar(x + width / 2, tilt_values, width, label="Tilt")

ax.set_xticks(x)
ax.set_xticklabels(conditions, rotation=0, fontsize=10)
ax.set_ylabel("Counts per minute")
ax.set_title("Overall False Activation Rates")
ax.legend(fontsize=12)


# ---- Add numeric labels above bars ----
def add_bar_labels(bars, values):
    for bar, val in zip(bars, values):
        height = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            height,
            f"{val:.2f}",
            ha="center",
            va="bottom",
            fontsize=9,
        )


add_bar_labels(bars_dir, directional_values)
add_bar_labels(bars_tilt, tilt_values)

plt.tight_layout()
# plt.show()
plt.savefig("FalseActivation_overall.pdf", dpi=300, bbox_inches="tight")
# %%
sns.scatterplot(
    data=summary,
    x="offset_yaw",
    y="offset_pitch",
    hue="direction",
    alpha=0.4,
    marker="x",
)
plt.xlim(-40, 40)
plt.ylim(-40, 40)
plt.gca().set_aspect("equal")

plt.show()
# %%
summary[(summary.direction == "Up") & (summary.offset_pitch)]
# %%
d = summary.iloc[2].data
max_pitch_idx = d["offset_pitch"].abs().idxmax()
max_yaw_idx = d["offset_yaw"].abs().idxmax()
# print(d[["offset_yaw", "offset_pitch", "gesture_direction"]],d.offset_yaw.max)

# %%
ax = sns.barplot(
    # data=success_trials,
    data=summary,
    x="repetition",
    y="fixation_count",
    # hue="gesture_direction"
)
plt.show()
# TODO : distinguish cross/dwell based on the movement

# %% Subjective Rankings
data = {
    "participant": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
    "rank1": [1, 1, 1, 1, 2, 1, 2, 1, 1, 1, 1, 3, 1, 1, 3, 1],
    "rank2": [3, 2, 2, 2, 3, 3, 1, 2, 2, 2, 2, 1, 2, 2, 2, 2],
    "rank3": [2, 3, 3, 3, 1, 2, 3, 3, 3, 3, 3, 2, 3, 3, 1, 3],
    "rank4": [4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4],
}
df = pd.DataFrame(data)


# Mapping numeric codes → condition names
mapping = {1: "CORSS/Short", 2: "CROSS/long", 3: "DWELL/Short", 4: "DWELL/Long"}
rank_cols = ["rank1", "rank2", "rank3", "rank4"]
df[rank_cols] = df[rank_cols].replace(mapping)

# Convert wide → long format
df_long = df.melt(
    id_vars="participant",
    value_vars=rank_cols,
    var_name="rank_position",
    value_name="condition",
)
df_long["rank"] = df_long["rank_position"].str.extract("(\d)").astype(int)

# Count and compute percentages
rank_counts = df_long.groupby(["condition", "rank"]).size().unstack(fill_value=0)
rank_perc = rank_counts.div(rank_counts.sum(axis=1), axis=0) * 100

# Fixed condition order (top → bottom)
condition_order = ["CORSS/Short", "CROSS/long", "DWELL/Short", "DWELL/Long"]
rank_perc = rank_perc.reindex(condition_order)

# Colors: green → yellow → orange → red
colors = ["#4CAF50", "#FFC107", "#FF9800", "#F44336"]  # 1st→4th

# Plot
fig, ax = plt.subplots(figsize=(8, 5))
rank_perc.plot(
    kind="barh", stacked=True, color=colors, ax=ax, legend=False
)  # disable default legend

# Add percentage labels inside bars
for i, condition in enumerate(rank_perc.index):
    left = 0
    for j, perc in enumerate(rank_perc.loc[condition]):
        if perc > 3:  # Only label if segment is wide enough
            ax.text(
                left + perc / 2,
                i,
                f"{perc:.1f}%",
                va="center",
                ha="center",
                color="black",
                fontsize=10,
            )
        left += perc

# Style
plt.title("Rank Distribution by Condition", fontsize=14)
plt.xlabel("Percentage of Participants (%)", fontsize=12)
plt.ylabel("Condition", fontsize=12)
plt.xlim(0, 100)
# plt.legend(
#     title='Rank (1st = Best → 4th = Worst)',
#
#     bbox_to_anchor=(1.05, 1),
#     loc='upper left'
# )
# Create custom legend (below, horizontal)
rank_labels = ["1st (Best)", "2nd", "3rd", "4th (Worst)"]
handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in colors]
fig.legend(
    handles,
    rank_labels,
    # title='Rank Order',
    loc="lower center",
    ncol=4,
    bbox_to_anchor=(0.5, -0.00),
    frameon=False,
    fontsize=10,
    title_fontsize=11,
)

plt.tight_layout(rect=[0, 0.07, 1, 1])  # leave space for bottom legend
# plt.show()
plt.savefig("rank_distribution.pdf", dpi=300, bbox_inches="tight")
# %% wilcoxon test for preferences

import pandas as pd
import numpy as np
from scipy import stats
from itertools import combinations
import warnings


def convert_rankings_to_numeric(df, conditions):
    """
    Convert text-based rankings to numeric values (1=best, 4=worst).

    Args:
        df: DataFrame with ranking data
        conditions: List of condition names

    Returns:
        DataFrame with numeric rankings for each condition
    """
    numeric_ranks = pd.DataFrame(index=df["participant"], columns=conditions)

    for condition in conditions:
        for idx, row in df.iterrows():
            for rank_val in range(1, 5):
                if row[f"rank{rank_val}"] == condition:
                    numeric_ranks.loc[idx, condition] = rank_val
                    break

    numeric_ranks = numeric_ranks.astype(int)
    return numeric_ranks


def calculate_cliffs_delta(x, y):
    """
    Calculate Cliff's delta effect size for paired data.

    Cliff's delta = (number of concordant pairs - number of discordant pairs) / total pairs
    Range: -1 to 1
    Interpretation:
      |δ| < 0.15: negligible
      0.15-0.30: small
      0.30-0.45: medium
      > 0.45: large

    Args:
        x, y: Paired ranking vectors

    Returns:
        Cliff's delta value
    """
    n = len(x)
    concordant = sum(
        1
        for i in range(n)
        for j in range(i + 1, n)
        if (x[i] - x[j]) * (y[i] - y[j]) > 0
    )
    discordant = sum(
        1
        for i in range(n)
        for j in range(i + 1, n)
        if (x[i] - x[j]) * (y[i] - y[j]) < 0
    )
    total_pairs = n * (n - 1) / 2

    if total_pairs == 0:
        return 0

    cliffs_delta = (concordant - discordant) / total_pairs
    return cliffs_delta


def classify_effect_size(delta):
    """Classify Cliff's delta as negligible, small, medium, or large."""
    abs_delta = abs(delta)
    if abs_delta < 0.15:
        return "negligible"
    elif abs_delta < 0.30:
        return "small"
    elif abs_delta < 0.45:
        return "medium"
    else:
        return "large"


# ============================================================================
# STEP 2: PAIRWISE WILCOXON SIGNED-RANK TESTS WITH BONFERRONI CORRECTION
# ============================================================================


def run_pairwise_wilcoxon_tests(numeric_ranks, conditions, alpha=0.05):
    """
    Run pairwise Wilcoxon signed-rank tests with Bonferroni correction.

    Args:
        numeric_ranks: DataFrame with numeric rankings for each condition
        conditions: List of condition names
        alpha: Significance level (default 0.05)

    Returns:
        DataFrame with test results for each pair
    """
    pairs = list(combinations(conditions, 2))
    n_comparisons = len(pairs)
    bonferroni_alpha = alpha / n_comparisons

    results = []

    for cond1, cond2 in pairs:
        ranks1 = numeric_ranks[cond1].values
        ranks2 = numeric_ranks[cond2].values

        # Perform Wilcoxon signed-rank test
        statistic, p_value = stats.wilcoxon(ranks1, ranks2)

        # Calculate Cliff's delta
        cliffs_delta = calculate_cliffs_delta(ranks1, ranks2)
        effect_classification = classify_effect_size(cliffs_delta)

        # Determine which is preferred (lower mean rank = more preferred)
        mean_rank1 = np.mean(ranks1)
        mean_rank2 = np.mean(ranks2)
        preferred = cond1 if mean_rank1 < mean_rank2 else cond2

        # Check significance with Bonferroni correction
        significant = "Yes" if p_value < bonferroni_alpha else "No"

        results.append(
            {
                "Comparison": f"{cond1} vs {cond2}",
                "Mean Rank (Cond1)": f"{mean_rank1:.2f}",
                "Mean Rank (Cond2)": f"{mean_rank2:.2f}",
                "Preferred": preferred,
                "W": f"{statistic:.1f}",
                "p-value": f"{p_value:.6f}",
                "Bonferroni α": f"{bonferroni_alpha:.4f}",
                "Significant": significant,
                "Cliff's δ": f"{cliffs_delta:.3f}",
                "Effect Size": effect_classification,
            }
        )

    results_df = pd.DataFrame(results)
    return results_df, bonferroni_alpha


# ============================================================================
# STEP 3: FRIEDMAN OMNIBUS TEST
# ============================================================================


def run_friedman_test(numeric_ranks, conditions):
    """
    Run Friedman test for overall preference differences (omnibus test).

    Args:
        numeric_ranks: DataFrame with numeric rankings for each condition
        conditions: List of condition names

    Returns:
        Dictionary with Friedman test results and Kendall's W effect size
    """
    # Perform Friedman test
    friedman_stat, friedman_p = stats.friedmanchisquare(
        *[numeric_ranks[col].values for col in conditions]
    )

    # Calculate Kendall's W (effect size)
    # W = 12*S / (k*(n^3 - n))
    k = len(conditions)
    n = len(numeric_ranks)

    rank_sums = numeric_ranks.sum(axis=0)
    mean_rank_sum = rank_sums.mean()
    S = sum((rank_sums - mean_rank_sum) ** 2)

    kendalls_w = (12 * S) / (k * (n**3 - n))

    # Classify effect size
    if kendalls_w < 0.13:
        effect_class = "negligible"
    elif kendalls_w < 0.36:
        effect_class = "small"
    elif kendalls_w < 0.71:
        effect_class = "medium"
    else:
        effect_class = "large"

    return {
        "test": "Friedman",
        "chi_squared": f"{friedman_stat:.2f}",
        "p_value": f"{friedman_p:.6f}",
        "significant": "Yes" if friedman_p < 0.05 else "No",
        "kendalls_w": f"{kendalls_w:.2f}",
        "effect_size": effect_class,
    }


# ============================================================================
# STEP 4: PREFERENCE DISTRIBUTION
# ============================================================================


def get_preference_distribution(numeric_ranks, conditions):
    """
    Calculate distribution of rankings (how many participants ranked each condition 1st, 2nd, 3rd, 4th).

    Args:
        numeric_ranks: DataFrame with numeric rankings
        conditions: List of condition names

    Returns:
        DataFrame showing preference distribution
    """
    preference_dist = pd.DataFrame(
        index=conditions,
        columns=["Rank 1 (Best)", "Rank 2", "Rank 3", "Rank 4 (Worst)"],
    )

    for condition in conditions:
        for rank_val in range(1, 5):
            count = (numeric_ranks[condition] == rank_val).sum()
            percentage = (count / len(numeric_ranks)) * 100

            if rank_val == 1:
                col = "Rank 1 (Best)"
            elif rank_val == 4:
                col = "Rank 4 (Worst)"
            else:
                col = f"Rank {rank_val}"

            preference_dist.loc[condition, col] = f"{count} ({percentage:.1f}%)"

    return preference_dist


# ============================================================================
# STEP 5: SUMMARY STATISTICS
# ============================================================================


def get_summary_statistics(numeric_ranks, conditions):
    """Calculate mean and SD for each condition."""
    summary = []

    for condition in conditions:
        mean_rank = numeric_ranks[condition].mean()
        std_rank = numeric_ranks[condition].std()
        summary.append(
            {
                "Condition": condition,
                "Mean Rank": f"{mean_rank:.2f}",
                "Std Dev": f"{std_rank:.2f}",
                "Interpretation": (
                    "More Preferred" if mean_rank < 2.5 else "Less Preferred"
                ),
            }
        )

    return pd.DataFrame(summary)


warnings.filterwarnings("ignore")
conditions = ["Cross_short", "Cross_long", "Dwell_short", "Dwell_long"]

# numeric_ranks = convert_rankings_to_numeric(df, conditions)

# Run all analyses
# results_df, alpha = run_pairwise_wilcoxon_tests(numeric_ranks, conditions)
# friedman = run_friedman_test(numeric_ranks, conditions)
# pref_dist = get_preference_distribution(numeric_ranks, conditions)
# summary = get_summary_statistics(numeric_ranks, conditions)
print("=" * 80)
print("WILCOXON SIGNED-RANK TEST ANALYSIS FOR PREFERENCE DATA")
print("=" * 80 + "\n")

# Define conditions
conditions = ["Cross_short", "Cross_long", "Dwell_short", "Dwell_long"]

# Load data
# df = load_preference_data()
print("Data loaded successfully.")
print(f"Number of participants: {len(df)}\n")

# Convert to numeric rankings
numeric_ranks = convert_rankings_to_numeric(df, conditions)
print("Rankings converted to numeric values (1=best, 4=worst)\n")

# Run pairwise Wilcoxon tests
print("=" * 80)
print("PAIRWISE WILCOXON SIGNED-RANK TESTS (with Bonferroni Correction)")
print("=" * 80 + "\n")
results_df, bonferroni_alpha = run_pairwise_wilcoxon_tests(numeric_ranks, conditions)
print(f"Bonferroni-corrected α = {bonferroni_alpha:.4f}\n")
print(results_df.to_string(index=False))
results_df.to_csv("wilcoxon_results.csv", index=False)
print(f"\nResults saved to 'wilcoxon_results.csv'\n")

# Run Friedman omnibus test
print("=" * 80)
print("FRIEDMAN TEST (Omnibus)")
print("=" * 80 + "\n")
friedman_results = run_friedman_test(numeric_ranks, conditions)
for key, value in friedman_results.items():
    print(f"{key.replace('_', ' ').title()}: {value}")
print()

# Preference distribution
print("=" * 80)
print("PREFERENCE DISTRIBUTION BY RANK POSITION")
print("=" * 80 + "\n")
pref_dist = get_preference_distribution(numeric_ranks, conditions)
print(pref_dist.to_string())
pref_dist.to_csv("preference_distribution.csv")
print(f"\nPreference distribution saved to 'preference_distribution.csv'\n")

# Summary statistics
print("=" * 80)
print("SUMMARY STATISTICS")
print("=" * 80 + "\n")
summary = get_summary_statistics(numeric_ranks, conditions)
print(summary.to_string(index=False))
print()

print("=" * 80)
print("ANALYSIS COMPLETE")
print("=" * 80)
# %%
import pingouin as pg
import warnings

warnings.simplefilter(action="ignore", category=FutureWarning)

data = pd.read_csv("subjective.csv")
data["Overall"] = data.apply(
    lambda x: (
        x["Mental"]
        + x["Physical"]
        + x["Temporal"]
        + x["Performance"]
        + x["Effort"]
        + x["Frustration"]
    )
    / 6,
    axis=1,
)
for c in [
    "Mental",
    "Physical",
    "Temporal",
    "Performance",
    "Effort",
    "Frustration",
    "Overall",
    "Borg-21",
]:
    aov = pg.rm_anova(
        dv=c,
        within=["trigger", "threshold"],
        subject="Subject",
        data=data,
        detailed=True,
        effsize="ng2",
        correction=True,
    )
    aov.round(3)
    print(
        c.upper(),
    )
    pg.print_table(aov)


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
