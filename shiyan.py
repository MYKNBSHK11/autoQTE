import cv2
import numpy as np
import win32gui
import win32con  # 新增：用于窗口置顶功能
from mss import mss
from ultralytics import YOLO
import time  # 新增：用于控制输出频率

def get_active_window_rect(target_width=1280, target_height=720):
    """获取指定窗口位置并调整截图尺寸"""
    hwnd = win32gui.FindWindow("Qt5156QWindowIcon", "MuMu模拟器12")
    if not hwnd:
        raise Exception("未找到目标窗口！")
    
    rect = win32gui.GetWindowRect(hwnd)
    center_x = (rect[0] + rect[2]) // 2
    center_y = (rect[1] + rect[3]) // 2
    
    return {
        'top': max(0, center_y - target_height // 2),
        'left': max(0, center_x - target_width // 2),
        'width': target_width,
        'height': target_height
    }

def set_window_topmost(window_name):
    """设置窗口置顶功能[1,5](@ref)"""
    hwnd = win32gui.FindWindow(None, window_name)
    if hwnd:
        win32gui.SetWindowPos(
            hwnd, 
            win32con.HWND_TOPMOST,  # 设置为最顶层窗口
            0, 0, 0, 0,
            win32con.SWP_NOMOVE | win32con.SWP_NOSIZE
        )

def main():
    # 初始化
    model = YOLO('D:\VSyuanma\\idv-auto-player-main\\best.pt')
    sct = mss()
    
    # 新增：结果输出控制参数
    PRINT_INTERVAL = 1.0  # 结果打印间隔(秒)
    last_print_time = 0
    last_detected_classes = set()  # 存储上一帧检测结果
    
    # 设置目标截图尺寸
    SCREENSHOT_WIDTH = 1280
    SCREENSHOT_HEIGHT = 720
    
    # 创建OpenCV窗口
    cv2.namedWindow('YOLOv8 Detection', cv2.WINDOW_NORMAL)
    
    while True:
        try:
            # 动态获取窗口位置并设置截图区域
            monitor = get_active_window_rect(SCREENSHOT_WIDTH, SCREENSHOT_HEIGHT)
            
            # 截取指定区域
            sct_img = sct.grab(monitor)
            frame = np.array(sct_img)
            frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
            
            # YOLOv8目标检测
            results = model(frame, imgsz=640)
            annotated_frame = results[0].plot()
            
            # 显示分辨率信息
            cv2.putText(annotated_frame, f"Capture: {SCREENSHOT_WIDTH}x{SCREENSHOT_HEIGHT}", 
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            # 提取检测类别
            current_classes = set()
            for result in results:
                for box in result.boxes:
                    cls_id = int(box.cls[0])
                    class_name = model.names[cls_id]
                    current_classes.add(class_name)
            
            # 新增：控制结果输出频率和变化检测
            current_time = time.time()
            if current_time - last_print_time >= PRINT_INTERVAL:
                # 只输出新出现的物体
                new_classes = current_classes - last_detected_classes
                if new_classes:
                    print(f"新检测到: {', '.join(new_classes)}")
                
                # 记录当前状态
                last_detected_classes = current_classes.copy()
                last_print_time = current_time
            
            # 显示检测结果
            cv2.imshow('YOLOv8 Detection', annotated_frame)
            
            # 新增：设置窗口置顶[1,5](@ref)
            set_window_topmost('YOLOv8 Detection')
            
            # 退出检测(按ESC键)
            if cv2.waitKey(1) & 0xFF == 27:
                break
                
        except Exception as e:
            print(f"发生错误: {str(e)}")
            break

    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()