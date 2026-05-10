import math
import sys
import os
import time

import cv2
import numpy as np
import pandas as pd
from keras import Sequential, Input
from keras.src.optimizers import SGD
from scipy import ndimage
from tensorflow.keras.layers import Dense

"""
Code places where I used Codex (OpenAI agent in IDE):
[1] Calculating distance between two strings
[2] Method to merge bounding boxes for contours
[3] Creating outputs for training with a possibility for more than one training example per character 
"""


def solution(path):
    dataset = _load_images(path)
    _load_true_image_texts(dataset, path)
    sum_of_distances = 0

    ann_model, alphabet = _train_model(dataset)

    for img_name in dataset:
        # print(img_name)
        img_text = _retrieve_image_text(dataset[img_name]["img"], ann_model, alphabet)
        # print(img_text)
        sum_of_distances += _calculate_string_distance(img_text, dataset[img_name]["true_image_text"])

    return sum_of_distances


def _load_images(path):
    dataset = {}
    extension = ".png"

    for file_name in os.listdir(path):
        if file_name.endswith(extension):
            image_path = os.path.join(path, file_name)
            img = _load_image(image_path)
            dataset[file_name] = {
                "img" : img,
                "true_image_text" : ""
            }

    return dataset


def _load_image(path):
    return cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2GRAY)


def _load_true_image_texts(dataset, path):
    df = pd.read_csv(path + "/texts.csv", sep="|")
    for index, row in df.iterrows():
        dataset[row["image"]]["true_image_text"] = row["text"]


def _train_model(dataset):
    chars = []
    labels = []

    for img_name in dataset:
        img = _preprocess_image(dataset[img_name]["img"])
        # img_display = cv2.merge([img, img, img])  # Convert to 3 channels - shape (H, W, 3), good for display
        selected_regions, sorted_regions, _ = _select_roi_with_distances(img.copy(), img)

        chars.extend(sorted_regions)
        labels.extend(
            ch for ch in dataset[img_name]["true_image_text"] if not ch.isspace()
        )

    alphabet = sorted(set(labels))
    inputs = _prepare_for_ann(chars)
    outputs = _convert_output(labels, alphabet)

    ann = _create_ann(output_size=len(alphabet))
    return _train_ann(ann, inputs, outputs, epochs=750), alphabet


def _preprocess_image(img):
    img_gray_rot = _rotate(img)
    img = _image_bin(img_gray_rot)
    return _erode(img)


def _rotate(img_gray):
    img_edges = cv2.Canny(img_gray, 100, 100, apertureSize=3)
    kernel = np.ones((3, 3), np.uint8)
    img_edges = cv2.dilate(img_edges, kernel, iterations=5)
    img_edges = cv2.erode(img_edges, kernel, iterations=1)
    lines = cv2.HoughLinesP(
        img_edges,
        rho=1,
        theta=np.pi / 180,
        threshold=100,
        minLineLength=40,
        maxLineGap=5
    )

    angles = []

    for [[x1, y1, x2, y2]] in lines:
        angle = math.degrees(math.atan2(y2 - y1, x2 - x1))
        angles.append(angle)

    median_angle = np.median(angles)
    return ndimage.rotate(img_gray, median_angle)


def _image_bin(image_gs, thresh=127, maxval=255):
    ret, image_bin = cv2.threshold(image_gs, thresh, maxval, cv2.THRESH_BINARY)
    return image_bin


def _erode(image, iterations=1):
    kernel = np.ones((2, 2)) # strukturni element 2x2 blok
    return cv2.erode(image, kernel, iterations=iterations)


def _resize_region(region):
    return cv2.resize(region, (28, 28), interpolation=cv2.INTER_NEAREST)


def _select_roi_with_distances(image_orig, image_bin):
    contours, _ = cv2.findContours(image_bin.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = [cv2.boundingRect(c) for c in contours]
    boxes = _merge_bounding_boxes(boxes, x_overlap_min=5, y_gap=8) # needed for the % sign (it isn't made out of only 1 contour)

    regions_array = []
    for (x, y, w, h) in boxes:
        region = image_bin[y:y + h + 1, x:x + w + 1]
        regions_array.append([_resize_region(region), (x, y, w, h)])
        cv2.rectangle(image_orig, (x, y), (x + w, y + h), (0, 255, 0), 2)

    regions_array = sorted(regions_array, key=lambda x: x[1][0])

    sorted_regions = [region[0] for region in regions_array]
    sorted_rectangles = [region[1] for region in regions_array]
    region_distances = []
    # izdvojiti sortirane parametre opisujucih pravougaonika
    # izracunati rastojanja izmedju svih susednih regiona po X osi i dodati ih u niz rastojanja
    for index in range(0, len(sorted_rectangles) - 1):
        current = sorted_rectangles[index]
        next_rect = sorted_rectangles[index + 1]
        distance = next_rect[0] - (current[0] + current[2])  # x_next - (x_current + w_current)
        region_distances.append(distance)

    return image_orig, sorted_regions, region_distances


def _merge_bounding_boxes(boxes, x_overlap_min=5, y_gap=8): # [2]
    if not boxes:
        return []

    boxes = sorted(boxes, key=lambda b: (b[0], b[1]))
    merged = True
    while merged:
        merged = False
        new_boxes = []
        for box in boxes:
            if not new_boxes:
                new_boxes.append(box)
                continue

            x1, y1, w1, h1 = new_boxes[-1]
            x2, y2, w2, h2 = box
            x1_max, y1_max = x1 + w1, y1 + h1
            x2_max, y2_max = x2 + w2, y2 + h2
            overlap = min(x1_max, x2_max) - max(x1, x2)
            dy = max(0, max(y2 - y1_max, y1 - y2_max))

            if overlap >= x_overlap_min and dy <= y_gap:
                x_min = min(x1, x2)
                y_min = min(y1, y2)
                x_max = max(x1_max, x2_max)
                y_max = max(y1_max, y2_max)
                new_boxes[-1] = (x_min, y_min, x_max - x_min, y_max - y_min)
                merged = True
            else:
                new_boxes.append(box)

        boxes = new_boxes

    return boxes


def _prepare_for_ann(regions):
    ready_for_ann = []
    for region in regions:
        scale = _scale_to_range(region)
        ready_for_ann.append(_matrix_to_vector(scale))
    return ready_for_ann


def _scale_to_range(image):
    return image/255


def _matrix_to_vector(image):
    return image.flatten()


def _convert_output(labels, alphabet): # [3]
    nn_outputs = []
    class_to_index = {ch: idx for idx, ch in enumerate(alphabet)}
    for ch in labels:
        output = np.zeros(len(alphabet))
        output[class_to_index[ch]] = 1
        nn_outputs.append(output)
    return np.array(nn_outputs)


def _create_ann(output_size):
    ann = Sequential()
    ann.add(Input(shape=(784, )))
    ann.add(Dense(128, activation='sigmoid')) # sto 128? isprobavali vise stvari pa ispalo da 128 radi fino.
    # kako poboljsati mrezu? ili vise neurona u ovom skrivenom sloju ili jos vise slojeva
    # parametri? skriveni ima najvise parametara, tezina (i bias?)
    ann.add(Dense(output_size, activation='sigmoid'))

    return ann


def _train_ann(ann, X_train, y_train, epochs):
    X_train = np.array(X_train, np.float32)  # dati ulaz
    y_train = np.array(y_train, np.float32)  # zeljeni izlazi na date ulaze

    sgd = SGD(learning_rate=0.01,
              momentum=0.9)  # momentum? moze i bez toga, ovo daje pocetno ubrzanje treniranju, skuplja gradijente iz ranijih epoch-a i daje neku srednju vrednost daljim epoch-ama, npr smanji sa 10k epoch-a na 2k, sluzi iskljucivo ubrzanju gradijenta u pravom pravcu
    ann.compile(loss='mean_squared_error', optimizer=sgd)
    ann.fit(X_train, y_train, epochs=epochs, batch_size=1, verbose=0,
            shuffle=False)  # batch_size - koliko ulaznih podataka obradjuje u jednom epoch-u, obicno bude stepen broja 2, al mi imamo mali dataset pa cemo 1
    # verbose - da li da ispisuje za svaki epoch koliki je loss
    # shuffle - mesa podatke pre treninga, ako je veliki dataset, ovo treba

    return ann


def _retrieve_image_text(img, model, alphabet):
    img = _preprocess_image(img)
    # img_display = cv2.merge([img, img, img])  # Convert to 3 channels - shape (H, W, 3), good for display
    selected_regions, sorted_regions, distances = _select_roi_with_distances(img.copy(), img)

    inputs = _prepare_for_ann(sorted_regions)
    results = model.predict(np.array(inputs, np.float32), verbose=0)

    return _display_result_with_spaces(results, alphabet, distances)


def _display_result_with_spaces(outputs, alphabet, distances, space_threshold=9):
    result = alphabet[_winner(outputs[0])]
    # iterativno dodavanje prepoznatih elemenata
    # dodavanje space karaktera ako je rastojanje izmedju dva slova odgovara rastojanju izmedju reci
    for idx, output in enumerate(outputs[1:, :]):
        if distances[idx] > space_threshold:
            result += ' '
        result += alphabet[_winner(output)]
    return result


def _winner(output):
    return max(enumerate(output), key=lambda x: x[1])[0]


def _calculate_string_distance(img_text, true_image_text): # [1]
    min_len = min(len(img_text), len(true_image_text))
    distance = 0

    for i in range(min_len):
        if img_text[i] != true_image_text[i]:
            distance += 1

    distance += abs(len(img_text) - len(true_image_text))
    return distance

if __name__ == "__main__":
    # now = time.time()
    print(solution(sys.argv[1]))
    # print(time.time() - now) # must be under 5 mins
