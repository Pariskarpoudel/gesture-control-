import cv2 as cv 
import mediapipe as mp 
import time 
import handtrackingmodule as htm 

detector = htm.handDetector()   # detector is the obj of handDetector class 
# i could also have done , from handtrackingmodule import handDetector , and then detector = handDetector() , same thing 

