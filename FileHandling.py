from pathlib import Path
import pandas as pd
from matplotlib import pyplot as plt


def read_file(subject, gesture, target, repetition):
    root = Path(__file__).resolve().parent / "Dataset" / "First" / str(subject)

    trial_detail = f"Subject_{str(subject)}_Gesture_{gesture}_Repetition_{repetition}_Target_{target}"
    files = root.rglob("*" + trial_detail + "*.json")
    for file in files:
        if trial_detail in file.name:
            with open(file) as f:
                output = pd.read_json(f)
                return organise_raw_file(output)
    return None


def read_second_file(subject, repetition):
    root = Path(__file__).resolve().parent / "Dataset" / "Second" / str(subject)
    trial_detail = f"Subject_{str(subject)}_Scene{repetition}"
    files = root.rglob("*" + trial_detail + "*.json")
    for file in files:
        if trial_detail in file.name:
            with open(file) as f:
                output = pd.read_json(f)
                data = organise_raw_file(output)
                return data
    return None


def organise_raw_file(data):
    output = pd.json_normalize(data.frames, sep="_")
    output.time = output.time - output.time[0]
    return output
