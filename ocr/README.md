# OCR - Optical Character Recognition

This project implements a simple Optical Character Recognition (OCR) system to extract text from images.

## Description
The system consists of several stages:
1. **Preprocessing**: Image rotation correction using Hough Line Transform, binarization, and erosion to prepare the text for segmentation.
2. **Segmentation**: Detecting individual characters using contour detection and region of interest (ROI) extraction.
3. **Classification**: A simple Neural Network (NN) built with Keras/TensorFlow to classify the segmented characters.
4. **Evaluation**: Calculating the edit distance between the predicted text and the ground truth.

## How to Run
To run the OCR script, provide the path to the directory containing the images and the `texts.csv` file:

```bash
python treci_kolok.py <path_to_data_directory>
```

Example:
```bash
python treci_kolok.py ./data
```
