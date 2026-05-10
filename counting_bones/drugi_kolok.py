import sys
import os
import time

import cv2
import pandas as pd

"""
Code places where I used ChatGPT:
[1] Use Median instead of Gaussian blur
"""


def solution(path):
    dataset = _load_videos(path)
    _load_true_bone_amounts(dataset, path)
    total_absolute_error = 0

    for video_name in dataset:
        # print(video_name)
        bone_amount = _calculate_bone_amount(dataset[video_name]["video"])
        # print(bone_amount)
        total_absolute_error += abs(bone_amount - dataset[video_name]["true_bone_amount"])

    return total_absolute_error / len(dataset)


def _load_videos(path):
    dataset = {}
    extension = ".mp4"

    for file_name in os.listdir(path):
        if file_name.endswith(extension):
            video_path = os.path.join(path, file_name)
            video = _load_video(video_path)
            dataset[file_name] = {
                "video" : video,
                "true_bone_amount" : 0
            }

    return dataset


def _load_video(path):
    return cv2.VideoCapture(path)


def _load_true_bone_amounts(dataset, path):
    df = pd.read_csv(path + "/count.csv")
    for index, row in df.iterrows():
        dataset[row["video"] + ".mp4"]["true_bone_amount"] = row["count"]


def _calculate_bone_amount(video):
    return _process_video(video)


def _process_video(cap):
    x1, y1 = 330, 240
    x2, y2 = 520, 460

    total_circles = 0
    frame_num = 0

    while True:
        grabbed, frame = cap.read()
        if not grabbed:
            break

        frame_num += 1

        character_frame_cut = frame[y1:y2, x1:x2]
        cut_grayscale_blurred = cv2.medianBlur(cv2.cvtColor(character_frame_cut, cv2.COLOR_BGR2GRAY), 5) # [1]

        circles = cv2.HoughCircles(
            cut_grayscale_blurred,
            cv2.HOUGH_GRADIENT,
            dp=1.2,
            minDist=100,
            param1=60,
            param2=80,
            minRadius=10,
            maxRadius=100
        )

        if circles is not None:
            total_circles += 1
            frame_num += 3
            cap.set(1, frame_num)

    cap.release()

    return total_circles


if __name__ == "__main__":
    # now = time.time()
    print(solution(sys.argv[1]))
    # print(time.time() - now) # must be under 2 mins