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
import dxcam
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
model.to(device)
line_rect = None
key_press_time = 0

# 添加用于绘制检测区域的变量
detection_area_color = (0, 255, 0)  # 绿色
detection_area_thickness = 2
text_color = (0, 255, 255)  # 黄色
text_scale = 0.5
text_thickness = 1

if __name__ == '__main__':
    # 初始化DXCam对象
    cam = dxcam.create(output_color="BGR")

    # 创建显示窗口
    cv.namedWindow("Detection Results", cv.WINDOW_NORMAL)
    cv.resizeWindow("Detection Results", 640, 342)

    with ThreadPoolExecutor() as pool:
        while True:
            start_time = time.time()
            if window:
                # 计算窗口区域
                x, y, width, height = window.left, window.top, window.width, window.height
                x, y, width, height = x * zoom, y * zoom, width * zoom, height * zoom

                # 跳过无效坐标
                if x < 0 or y < 0 or width <= 0 or height <= 0:
                    log.warning(f"Invalid window area: x={x}, y={y}, w={width}, h={height}")
                    continue

                # 使用DXCam截图
                try:
                    region = (int(x), int(y), int(x + width), int(y + height))
                    img_array = cam.grab(region=region)

                    if img_array is None:
                        log.warning("DXCam截图失败，重试中...")
                        time.sleep(0.1)
                        continue

                    # DXCam直接返回BGR格式的numpy数组
                    image_src = img_array.copy()  # 创建副本用于显示
                    detection_img = img_array.copy()  # 用于检测的图像

                    # 获取原始尺寸
                    size_x, size_y = detection_img.shape[1], detection_img.shape[0]

                    # 调整尺寸用于YOLO推理
                    image_det = cv.resize(detection_img, (320, 320))

                    # YOLO目标检测
                    result = model.predict(source=image_det, imgsz=320, conf=0.3, save=False)

                except Exception as e:
                    log.error(f"截图异常: {str(e)}")
                    continue


            @logger.catch
            def _run():
                global key_press_time
                global line_rect
                global image_src  # 使用原始图像副本进行绘制

                # 处理检测结果
                if len(result) > 0 and result[0] is not None:
                    # 在图像上绘制检测区域边界框
                    cv.rectangle(image_src, (0, 0), (size_x - 1, size_y - 1),
                                 detection_area_color, detection_area_thickness)

                    # 添加检测区域信息文本
                    cv.putText(image_src, f"Detection Area: {size_x}x{size_y}", (10, 30),
                               cv.FONT_HERSHEY_SIMPLEX, text_scale, text_color, text_thickness)

                    raw_boxes = result[0].boxes
                    if raw_boxes is not None:
                        items = {}
                        for box in raw_boxes:
                            class_id = int(box.cls[0])
                            class_name = model.names[class_id]
                            box_coords = box.xywhn[0]
                            conf = float(box.conf[0])  # 获取置信度

                            # 计算边界框坐标
                            pt1 = (int((box_coords[0] - box_coords[2] / 2) * size_x),
                                   int((box_coords[1] - box_coords[3] / 2) * size_y))
                            pt2 = (int((box_coords[0] + box_coords[2] / 2) * size_x),
                                   int((box_coords[1] + box_coords[3] / 2) * size_y))

                            items[class_id] = {
                                "name": class_name,
                                "xywh": (pt1, pt2),
                                "confidence": conf
                            }

                            # 在图像上绘制边界框和置信度
                            cv.rectangle(image_src, pt1, pt2, color=(255, 255, 0), thickness=2)

                            # 绘制置信度文本
                            conf_text = f"{class_name}: {conf:.2f}"
                            cv.putText(image_src, conf_text, (pt1[0], pt1[1] - 5),
                                       cv.FONT_HERSHEY_SIMPLEX, text_scale, (0, 255, 0), text_thickness)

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

                            return (x1_max >= x2_min and
                                    y1_min >= y2_min and
                                    y1_max <= y2_max)

                        # 蓝色音符处理逻辑
                        if blue_note_rect and line_rect and is_overlap(blue_note_rect, line_rect):
                            log.info("Blue note 与 line 重叠，执行按键操作")
                            if time.time() - key_press_time > 0.2:
                                key_press_time = time.time()
                                color = image_det[int(320 * 0.93), int(320 * 0.96)]
                                if color[0] < 130:
                                    log.info("Press d")
                                    press("d")
                                else:
                                    log.info("Press f")
                                    press("f")

                        # 红色音符处理逻辑
                        if red_note_rect and line_rect and is_overlap(red_note_rect, line_rect):
                            log.info("Red note 与 line 重叠，执行按键操作")
                            if time.time() - key_press_time > 0.2:
                                key_press_time = time.time()
                                log.info("Press a")
                                press("a")

                # 计算并显示FPS
                fps = 1.0 / (time.time() - start_time)
                cv.putText(image_src, f'FPS: {fps:.1f}', (10, size_y - 10),
                           cv.FONT_HERSHEY_SIMPLEX, text_scale, (255, 0, 255), text_thickness)

                # 调整图像尺寸用于显示
                display_img = cv.resize(image_src, (640, 342))

                # 显示处理结果
                cv.imshow("Detection Results", display_img)

                # 退出检测
                if cv.waitKey(1) == ord('q'):
                    return True

                return False


            # 提交任务到线程池并检查退出
            future = pool.submit(_run)
            if future.result():
                break

    # 清理资源
    cv.destroyAllWindows()