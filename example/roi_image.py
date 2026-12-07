import os
import cv2

from AITools import imread, imwrite


def roi_image(path, w, h):
    im = imread(path)
    print(im.shape)
    im = im[:h, :w]
    print(im.shape)
    imwrite(path, im)



if __name__ == '__main__':
    p = r"E:\ds\Anomaly\FOD_V2_dual_images_anno\FOD_20261106\baseline\JID26_thumb_0_002.png"
    w = 6728
    h = 7434
    roi_image(p, w, h)