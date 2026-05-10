# Counting Bones

This project uses computer vision to count the number of bones visible in video files.

## Description
The project utilizes OpenCV to process video frames and identify bones based on their shape and features. It specifically employs the Hough Circle Transform (`cv2.HoughCircles`) to detect and count circular features that correspond to bone cross-sections or specific markers in the videos.

## How to Run
To run the counting script, provide the path to the directory containing the video files:

```bash
python drugi_kolok.py <path_to_data_directory>
```

Example:
```bash
python drugi_kolok.py ./data
```
