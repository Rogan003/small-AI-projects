# Counting Coins

This project uses computer vision to detect and calculate the total value of coins in images.

## Description
The script identifies different types of coins (e.g., gold, red, star coins) based on their color ranges and geometric properties like circularity and aspect ratio. It calculates the total monetary value based on the count of each identified coin type.

## How to Run
To run the coin counting script, provide the path to the directory containing the coin images:

```bash
python final_submit.py <path_to_data_directory>
```

Example:
```bash
python final_submit.py ./data
```
