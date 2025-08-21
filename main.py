import base64
import ctypes
import os.path
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import cv2 as cv
import numpy as np
import pyautogui as pt
import pygetwindow
import requests
import torch
import dxcam  # 替换mss为dxcam
from loguru import logger
from ultralytics import YOLO


class _log:
    def __init__(self, url: str = None):
        self.url = url

    def _sendLog(self, level, message):
        if self.url:
            requests.post(self.url, json={
                "level": level,
                "message": base64.b64encode(message.encode()).decode()
            })

    def debug(self, message):
        self._sendLog("DEBUG", message)

    def info(self, message):
        self._sendLog("INFO", message)

    def warning(self, message):
        self._sendLog("WARNING", message)

    def error(self, message):
        self._sendLog("ERROR", message)

    def critical(self, message):
        self._sendLog("CRITICAL", message)


def press(code, press_time: float = 0.0):
    driver.key_down(code)
    if press_time:
        time.sleep(press_time)
    driver.key_up(code)


if len(sys.argv) == 2:
    log = _log("http://localhost:60721/log")
else:
    log = _log()

model = YOLO('D:\\VSyuanma\\idv-auto-player-main\\best.pt')
zoom = 1

if os.path.exists(r".\ghub_device.dll"):
    driver = ctypes.CDLL(r'.\ghub_device.dll')
    if driver.device_open() != 1:
        press = pt.press
        log.info("Use pyautogui")
    else:
        log.info("Use logic dll")
else:
    press = pt.press
    log.info("Use pyautogui")

window_title = "MuMu模拟器12"
window = pygetwindow.getWindowsWithTitle(window_title)
if not window:
    print("未找到窗口")
    exit(1)
window = window[0]

device = torch.device("cuda:0")
# device = torch.device("cpu")
model.to(device)
line_rect = None
key_press_time = 0

if __name__ == '__main__':
    # 初始化DXCam对象（在循环外部创建，避免重复初始化）
    cam = dxcam.create(output_color="BGR")  # 直接输出BGR格式

    with ThreadPoolExecutor() as pool:
        while True:

            if window:
                # 计算窗口区域
                x, y, width, height = window.left, window.top, window.width, window.height
                x, y, width, height = x * zoom, y * zoom, width * zoom, height * zoom

                # 跳过无效坐标
                if x < 0 or y < 0 or width <= 0 or height <= 0:
                    log.warning(f"Invalid window area: x={x}, y={y}, w={width}, h={height}")
                    continue

                # 使用DXCam截图替代mss
                try:
                    # 截图区域 (left, top, right, bottom)
                    region = (int(x), int(y), int(x + width), int(y + height))
                    img_array = cam.grab(region=region)

                    if img_array is None:
                        log.warning("DXCam截图失败，重试中...")
                        time.sleep(0.1)
                        continue

                    # DXCam直接返回BGR格式的numpy数组，无需转换
                    image_src = img_array

                    # 获取原始尺寸
                    size_x, size_y = image_src.shape[1], image_src.shape[0]

                    # 调整尺寸用于YOLO推理
                    image_det = cv.resize(image_src, (320, 320))

                    # YOLO目标检测
                    result = model.predict(source=image_det, imgsz=320, conf=0.3, save=False)

                except Exception as e:
                    log.error(f"截图异常: {str(e)}")
                    continue


            @logger.catch
            def _run():
                global key_press_time
                global image_src
                global image_det  # 添加全局变量引用
                global line_rect

                # 处理检测结果
                raw_boxes = result[0].boxes
                raw_boxes = sorted(raw_boxes, key=lambda x: x.xywhn[0][0])
                items = {}

                # 在检测区域上绘制边界框
                for box in raw_boxes:
                    class_id = int(box.cls[0])
                    class_name = model.names[class_id]
                    box_coords = box.xywhn[0]

                    # 计算边界框坐标（在检测区域坐标系中）
                    pt1 = (int((box_coords[0] - box_coords[2] / 2) * 320),
                           int((box_coords[1] - box_coords[3] / 2) * 320))
                    pt2 = (int((box_coords[0] + box_coords[2] / 2) * 320),
                           int((box_coords[1] + box_coords[3] / 2) * 320))

                    items[class_id] = {
                        "name": class_name,
                        "xywh": (pt1, pt2)
                    }

                    # 在检测区域图像上绘制边界框
                    cv.rectangle(image_det, pt1, pt2, color=(255, 255, 0), thickness=2)

                # 识别特定对象
                blue_note_rect = None
                red_note_rect = None
                for class_id, item in items.items():
                    if item["name"] == "Blue note":
                        blue_note_rect = item["xywh"]
                    elif item["name"] == "line" and not line_rect:
                        log.info("Set line successful")
                        line_rect = item["xywh"]
                    elif item["name"] == "Red note":
                        red_note_rect = item["xywh"]

                def is_overlap(rect1, rect2):
                    """检查两个矩形是否重叠"""
                    x1_min, y1_min = rect1[0]
                    x1_max, y1_max = rect1[1]
                    x2_min, y2_min = rect2[0]
                    x2_max, y2_max = rect2[1]

                    # 检查重叠条件
                    return (x1_max >= x2_min and
                            y1_min >= y2_min and
                            y1_max <= y2_max)

                # 蓝色音符处理逻辑
                if blue_note_rect and line_rect and is_overlap(blue_note_rect, line_rect):
                    log.info("Blue note 与 line 重叠，执行按键操作")
                    if time.time() - key_press_time > 0.2:
                        key_press_time = time.time()
                        # 根据颜色决定按键
                        # color = image_det[int(320 * 0.5), int(320 * 0.3)]
                        # if color[0] < 130:
                        log.info("Press d")
                        press("d")
                        # else:
                        #     log.info("Press f")
                        #     press("f")

                # 红色音符处理逻辑
                if red_note_rect and line_rect and is_overlap(red_note_rect, line_rect):
                    log.info("Red note 与 line 重叠，执行按键操作")
                    if time.time() - key_press_time > 0.2:
                        key_press_time = time.time()
                        log.info("Press a")
                        press("a")

                # 显示处理结果 - 直接显示YOLO检测区域
                display_img = cv.resize(image_det, (320, 320))  # 放大到640x640显示
                cv.imshow("YOLO Detection Area", display_img)
                cv.resizeWindow("YOLO Detection Area", 320, 320)

                # 退出检测
                if cv.waitKey(1) == ord('q'):
                    return


            # 提交任务到线程池
            pool.submit(_run)
