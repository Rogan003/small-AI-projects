import sys
import os
import time

import cv2
import pandas as pd

"""
Code places where I used ChatGPT:
[1] Loading pictures from the passed folder (file listing logic inside of _load_images)
[2] Counting superpixels with average color in a given range (_count_superpixels_in_specific_color_range)
"""


def solution(path):
    dataset = _load_images(path)
    _load_true_coin_values(dataset, path) # this isn't very clean, because this method has side effects and no return value, think about that later
    total_absolute_error = 0

    for img_name in dataset:
        print(img_name)
        coin_value = _calculate_coin_value(dataset[img_name]["img"])
        print(coin_value)
        total_absolute_error += abs(coin_value - dataset[img_name]["true_coin_value"])

    return total_absolute_error / len(dataset)


def _load_images(path):
    dataset = {}
    extension = ".jpg"

    for file_name in os.listdir(path): # [1]
        if file_name.endswith(extension):
            image_path = os.path.join(path, file_name)
            img = _load_image(image_path)
            dataset[file_name] = {
                "img" : img,
                "true_coin_value" : 0
            }

    return dataset


def _load_image(path):
    return cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)


def _load_true_coin_values(dataset, path):
    df = pd.read_csv(path + "/coin_value_count.csv")
    for index, row in df.iterrows():
        dataset[row["image_name"]]["true_coin_value"] = row["coins_value"]


def _calculate_coin_value(img):
    # CALCULATE PER FORMULA: 1 * number_of_gold_coins + 2 * number_of_red_coins + 5 * number_of_star_coins
    import numpy as np

    # Mask out the top-left corner to avoid Mario/Luigi characters
    img_copy = img.copy()
    img_copy[0:150, 0:200] = [0, 0, 0]

    # Apply Gaussian blur to reduce noise
    blurred = cv2.GaussianBlur(img_copy, (3, 3), 0)

    # Convert to HSV for better color segmentation
    hsv = cv2.cvtColor(blurred, cv2.COLOR_RGB2HSV)

    gold_lower = np.array([20, 140, 70])
    gold_upper = np.array([32, 255, 225])
    # if I use this below, I get MAE = 1, but it has more false positives
    # gold_lower = np.array([20, 140, 55])
    # gold_upper = np.array([32, 255, 225])

    red_lower = np.array([4, 140, 100])
    red_upper = np.array([10, 230, 200])

    # Create masks
    gold_mask = cv2.inRange(hsv, gold_lower, gold_upper)
    red_mask = cv2.inRange(hsv, red_lower, red_upper)

    # Morphological operations - open first to separate, then close to fill
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    gold_mask = cv2.morphologyEx(gold_mask, cv2.MORPH_CLOSE, kernel, iterations=1)
    red_mask = cv2.morphologyEx(red_mask, cv2.MORPH_CLOSE, kernel, iterations=1)

    # Find contours for gold coins
    gold_contours, _ = cv2.findContours(gold_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    # Separate star coins from regular gold coins
    number_of_gold_coins = 0
    number_of_star_coins = 0

    for contour in gold_contours:
        area = cv2.contourArea(contour)

        if area > 400:
            perimeter = cv2.arcLength(contour, True)
            if perimeter > 0:
                circularity = 4 * np.pi * area / (perimeter * perimeter)
                x, y, w, h = cv2.boundingRect(contour)
                aspect_ratio = float(w) / h if h > 0 else 0

                if area > 2100:
                    if circularity > 0.5 and 0.97 < aspect_ratio < 1.02:
                        number_of_star_coins += 1
                        cx, cy = x + w // 2, y + h // 2
                        cv2.circle(img_copy, (cx, cy), int(max(w, h) / 2), (0, 255, 0), 3)
                else:
                    if circularity > 0.47:
                        number_of_gold_coins += 1
                        cx, cy = x + w // 2, y + h // 2
                        cv2.circle(img_copy, (cx, cy), int(max(w, h) / 2), (0, 0, 255), 3)

        # Red coins
    red_contours, _ = cv2.findContours(red_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    number_of_red_coins = 0

    for contour in red_contours:
        area = cv2.contourArea(contour)
        if area > 400:
            perimeter = cv2.arcLength(contour, True)
            if perimeter > 0:
                circularity = 4 * np.pi * area / (perimeter * perimeter)
                x, y, w, h = cv2.boundingRect(contour)
                aspect_ratio = float(w) / h if h > 0 else 0

                if circularity > 0.47 and 0.65 < aspect_ratio < 1.55:
                    number_of_red_coins += 1
                    cx, cy = x + w // 2, y + h // 2
                    cv2.circle(img_copy, (cx, cy), int(max(w, h) / 2), (255, 0, 0), 3)

    # Calculate total value
    total_value = number_of_gold_coins * 1 + number_of_red_coins * 2 + number_of_star_coins * 5

    return total_value

if __name__ == "__main__":
    now = time.time()
    print(solution(sys.argv[1]))
    print(time.time() - now) # must be under 3 mins :(