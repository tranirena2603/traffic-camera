import cv2
import os
import time
from datetime import datetime
from flask import Flask, Response, render_template, jsonify
from ultralytics import YOLO

model = YOLO("model/license_plate_detector.pt")
print(model.names)