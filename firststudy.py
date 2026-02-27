# %%
import itertools

import matplotlib.pyplot

from AnalysingFunctions import *
from FileHandling import *
import seaborn as sns

# %% 1st study


subjects = range(17)
gesture_types = ["CROSS", "DWELL", "CROSS_HALF", "DWELL_HALF"]
target_numbers = range(10)
repetitions = range(1, 6)
summary_first = pd.DataFrame(
    columns=[
        "subject",
        "gesture_type",
        "gesture_direction",
        "target_num",
        "repetition",
        "gazed_time",
        "armed_time",
        "total_time",
        "gesture_time",
        "time_over",
        "lock_count",
        "no_drop",
    ]
)
for s, g, t, r in itertools.product(
    subjects, gesture_types, target_numbers, repetitions
):
    try:
        data = read_file(s, g, t, r)
        total_trial_time: float = data.time.values[-1]
        gazed_time = data[data.state == "Gazed"].time.values[0]
        armed_time = data[data.state == "Armed"].time.values[0]
        time_over = total_trial_time > 9.9

        starts = data.index[
            (data["state"] == "Armed")
            & (data["state"].shift(1, fill_value=None) != "Armed")
        ]
        ends = data.index[
            (data["state"] != "Armed")
            & (data["state"].shift(1, fill_value=None) == "Armed")
        ]

        # If the last chunk ends at the end of the dataframe, add an extra end index
        if len(ends) < len(starts):
            ends = ends.append(pd.Index([data.index[-1] + 1]))

        # Pair start and end-1 (inclusive end) for each chunk
        armed_chunks = list(zip(starts, ends - 1))
        # Sliced frame : data.loc[start:end]
        lock_count = len(starts) - 1
        no_drop = lock_count > 0
        trial_summary_first = {
            "subject": s,
            "gesture_type": g,
            "gesture_direction": data.GestureDirection.values[0],
            "target_num": t,
            "repetition": r,
            "gazed_time": gazed_time,
            "armed_time": armed_time,
            "total_time": total_trial_time,
            "gesture_time": total_trial_time - armed_time,
            "time_over": time_over,
            "lock_count": lock_count,  # or maybe trial that has more than one drop?
            "no_drop": no_drop,
        }
        summary_first.loc[len(summary_first)] = trial_summary_first
    except Exception as e:
        print(s, g, t, r, e)
# %%
# summary_first.groupby(['gesture_type','gesture_direction'])
success_trials = summary_first[summary_first.time_over == False].copy()
# success_trials = summary_first.copy()
success_trials["Gesture Type"] = success_trials["gesture_type"].replace(
    {
        "CROSS": "CROSS/Long",
        "CROSS_HALF": "CROSS/Short",
        "DWELL": "DWELL/Long",
        "DWELL_HALF": "DWELL/Short",
    }
)
success_trials["Total Time"] = success_trials["total_time"]
success_trials["Activation Count"] = success_trials["lock_count"]
ivs = [
    # "Total Time",
    "Activation Count"
]
for iv in ivs:
    s = (
        success_trials.groupby(
            [
                success_trials.subject,
                success_trials["Gesture Type"],
                # success_trials.gesture_direction,
            ]
        )[iv]
        .mean()
        .reset_index()
    )
    ax = sns.boxplot(
        data=s,
        # data=summary_first,
        x="Gesture Type",
        y=iv,
        # hue="gesture_direction",
        showmeans=True,
        meanprops={
            "marker": "o",
            "markerfacecolor": "lightgrey",
            "markeredgecolor": "black",
            "markersize": "10",
        },
        showfliers=False,
        linewidth=2,
        fill=False,
        showcaps=False,
        width=0.4,
        dodge=True,
        # legend = (False,)
        # dodge = (True,)
    )
    # for p in ax.patches:
    #     ax.text(
    #         p.get_x() + p.get_width() / 2,  # x position (center)
    #         0.01,  # y position (slightly above bar)
    #         f"{p.get_height():.2f}",  # label text
    #         ha="center",
    #         va="bottom",
    #         fontsize=10,
    #     )

    plt.title(iv)
    if iv == "Activation Count":
        plt.ylabel("Activation Count per Trial")
    else:
        plt.ylabel("Total Time (s)")
    plt.tight_layout()
    plt.savefig(f"{iv}.pdf", dpi=300, bbox_inches="tight")
    # plt.show()
# %%
success_trials = summary_first[summary_first.time_over == False]
ivs = ["total_time", "lock_count"]
for iv in ivs:
    sns.barplot(
        data=success_trials,
        # x="gesture_type",
        y=iv,
        x="gesture_direction",
        # showmeans=True,
        # meanprops={
        #     "marker": "o",
        #     "markerfacecolor": "lightgrey",
        #     "markeredgecolor": "black",
        #     "markersize": "10",
        # },
        # showfliers=False,
        # linewidth=2,
        # fill=False,
        # showcaps=False,
        # width=0.4,
        # dodge=True,
    )
    plt.title("")
    plt.show()

# %%
import pingouin as pg

success_trials = summary_first[summary_first.time_over == False]
dataset = success_trials.copy()
dataset["trigger"] = dataset["gesture_type"].replace(
    {"CROSS_HALF": "CROSS", "DWELL_HALF": "DWELL"}
)

dataset["threshold"] = dataset["gesture_type"].map(
    lambda x: "Short" if "HALF" in x else "Large"
)

# dataset["Cursor"] = dataset["Cursor"].map({"Head": 0, "MM": 1})
# dataset["Selection"] = dataset["Selection"].map({"Dwell": 0, "Score": 1})
# dataset.loc[:, "Cursor"] = dataset["Cursor"].astype(int)
# dataset.loc[:, "Selection"] = dataset["Selection"].astype(int)
for c in [
    # "total_time",
    # "gesture_time", "armed_time",
    "lock_count",
]:
    aov = pg.rm_anova(
        dv=c,
        within=["trigger", "threshold"],
        # within=["trigger", "gesture_direction"],
        subject="subject",
        data=dataset,
        detailed=True,
        effsize="ng2",
        correction=True,
    )
    aov.round(3)
    print(
        c.upper(),
    )
    pg.print_table(aov)
