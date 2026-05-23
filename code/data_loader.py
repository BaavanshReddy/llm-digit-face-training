# data_loader.py
# This file reads the digit pictures and the face pictures.
# The pictures are just text. Each pixel is a space, a + or a #.
# I turn each pixel into 0 (if space) or 1 (if + or #).

import numpy as np
import os

# size of one digit picture
DIGIT_ROWS = 28
DIGIT_COLS = 28

# size of one face picture
FACE_ROWS = 70
FACE_COLS = 60


def read_images(filename, rows, cols):
    # open the file and read all the lines
    f = open(filename, "r")
    all_lines = f.readlines()
    f.close()

    # how many pictures are in the file
    num_pics = len(all_lines) // rows

    # we will collect all pictures here
    pictures = []

    for i in range(num_pics):
        # the lines that belong to picture number i
        start = i * rows
        end = start + rows
        my_lines = all_lines[start:end]

        # turn this picture into a list of 0/1
        one_picture = []
        for line in my_lines:
            # if the line is too short, add spaces so we always get cols pixels
            while len(line) < cols:
                line = line + " "
            for j in range(cols):
                ch = line[j]
                if ch == " ":
                    one_picture.append(0)
                else:
                    one_picture.append(1)

        pictures.append(one_picture)

    # numpy array makes the math fast later
    return np.array(pictures, dtype=np.float32)


def read_labels(filename):
    # each line is one number (the label)
    f = open(filename, "r")
    lines = f.readlines()
    f.close()

    labels = []
    for line in lines:
        line = line.strip()
        if line == "":
            continue
        labels.append(int(line))

    return np.array(labels)


def load_digits(folder):
    # load the digit data
    train_x = read_images(os.path.join(folder, "trainingimages"), DIGIT_ROWS, DIGIT_COLS)
    train_y = read_labels(os.path.join(folder, "traininglabels"))
    test_x = read_images(os.path.join(folder, "testimages"), DIGIT_ROWS, DIGIT_COLS)
    test_y = read_labels(os.path.join(folder, "testlabels"))
    return train_x, train_y, test_x, test_y


def load_faces(folder):
    # load the face data. labels are 0 (not face) or 1 (face)
    train_x = read_images(os.path.join(folder, "facedatatrain"), FACE_ROWS, FACE_COLS)
    train_y = read_labels(os.path.join(folder, "facedatatrainlabels"))
    test_x = read_images(os.path.join(folder, "facedatatest"), FACE_ROWS, FACE_COLS)
    test_y = read_labels(os.path.join(folder, "facedatatestlabels"))
    return train_x, train_y, test_x, test_y


# small test if you run this file directly
if __name__ == "__main__":
    import sys
    folder = sys.argv[1] if len(sys.argv) > 1 else "../../"

    print("loading digits...")
    a, b, c, d = load_digits(os.path.join(folder, "digitdata"))
    print("train shape:", a.shape, "test shape:", c.shape)

    print("loading faces...")
    a, b, c, d = load_faces(os.path.join(folder, "facedata"))
    print("train shape:", a.shape, "test shape:", c.shape)
