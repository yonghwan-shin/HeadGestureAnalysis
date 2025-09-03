from pathlib import Path
import pandas as pd
from matplotlib import pyplot as plt


# log_Subject_3_Gesture_CROSS_Repetition_0_Target_2__20250902_111316
def read_file(subject, gesture, target, repetition):
    root = Path(__file__).resolve().parent / "Dataset" / str(subject)

    trial_detail = f"Subject_{str(subject)}_Gesture_{gesture}_Repetition_{repetition}_Target_{target}"
    files = root.rglob("*" + trial_detail + "*.json")
    for file in files:
        if trial_detail in file.name:
            with open(file) as f:
                output = pd.read_json(f)
                return organise_raw_file(output)
    return None


def organise_raw_file(data):
    output = pd.json_normalize(data.frames, sep="_")
    output.time = output.time - output.time[0]
    return output
