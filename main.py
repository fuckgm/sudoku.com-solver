import cv2
import skimage
import skimage.segmentation
import numpy as np
import pandas as pd
from sklearn.neighbors import KNeighborsClassifier
import pyautogui
from SudokuSolver import SudokuSolver

def main():
    # 开启安全边界锁：在挂机跑的时候如果想退出，手速拉满把鼠标直接甩到屏幕任意最左上角即可立即自动终止退出
    pyautogui.FAILSAFE = True 

    # ======= [第一部分：初始切换至浏览器窗口] =======
    # 模拟键盘按键 Command + Tab，自动从终端切到数独所在的浏览器界面
    pyautogui.hotkey("command", "tab", interval=0.1)
    pyautogui.sleep(0.5)
    
    # ======= [第二部分：全自动挂机核心无限循环] =======
    while True:
        print("\n================ 开启新一轮自动化巡航 ================")
        
        # 抓取当前 Mac 逻辑全屏幕截图
        screenshot = pyautogui.screenshot()
        # 将原始截图转换为 OpenCV 能够处理的 BGR 颜色标准像素矩阵
        screenshot = cv2.cvtColor(np.array(screenshot), cv2.COLOR_RGB2BGR)
        
        # 处理 Mac 独有的 Retina 视网膜屏幕物理像素双倍放大机制
        h_orig, w_orig = screenshot.shape[:2]
        w = w_orig // 2
        h = h_orig // 2
        # 将截图分辨率等比缩小 50%，实现图像像素坐标与系统的物理点击坐标 1:1 完全对齐
        screenshot = cv2.resize(screenshot, (w, h), interpolation=cv2.INTER_AREA)

        # 🎯 🚀 [核心拦截器：优先检测“第二次机会”错误挂机弹窗] 🎯
        # 根据你提供的截图，当3次错误失败时，屏幕中央会出现该弹窗。
        # 我们检测逻辑坐标 y=410, x=1000 处的特定定位像素色值。
        # 注意：为了防止数组越界，进行边界保护
        check_y, check_x = min(410, h - 1), min(1000, w - 1)
        specific_pixel = screenshot[check_y, check_x]
        sb, sg, sr = int(specific_pixel[0]), int(specific_pixel[1]), int(specific_pixel[2])
        
        # 精准匹配阴影/遮罩或按钮特定色域（根据截图该处的全局背景被调暗）
        # 如果触发了“3次错误”的游戏结束弹窗：
        if 130 <= sb <= 160 and 110 <= sg <= 135 and 90 <= sr <= 115:
            print("📡 [绝对坐标注入] 确认触发 [3次错误挂机] 弹窗，正在极速点击【第二次机会】按钮...")
            # 安全点击防撞墙保护
            target_x, target_y = min(1001, w - 2), min(488, h - 2)
            pyautogui.click(target_x, target_y, clicks=2, interval=0.01)
            print("等待 2.5 秒让页面状态彻底稳定回复...")
            pyautogui.sleep(2.5)
            continue # 立即结束本轮，重新截图巡航

        # ======= [第三部分：常规数独盘面解题状态检测] =======
        # 使用灰度、高斯模糊及自适应大津二值化对全屏画面进行核心提取预处理
        preprocessed = preprocess(screenshot)
        # 在全屏所有图像闭合边缘中过滤匹配出符合特定长宽比特征的数独正方形网格
        square_contour = find_sudoku_contour(preprocessed)
        
        # 只要在屏幕上找到了数独的正方形棋盘大框
        if square_contour is not None and isinstance(square_contour, np.ndarray):
            # 🎯 核心新增要求：发现数独棋盘后，强制在这里硬性睡眠等待 2.0 秒！
            # 作用：留出完美的时间缓冲区，确保网页的转场动画完毕、盘面完全渲染清晰后再去识别
            print("👁️ 盘面已加载！强制等待 2 秒以确保数字完全稳定渲染...")
            pyautogui.sleep(4.0)
            
            # 由于经历过两秒的等待，需要重新截取最新无遮挡的屏幕像素，防止转场残影导致算法识别报错
            screenshot = pyautogui.screenshot()
            screenshot = cv2.cvtColor(np.array(screenshot), cv2.COLOR_RGB2BGR)
            screenshot = cv2.resize(screenshot, (w_orig // 2, h_orig // 2), interpolation=cv2.INTER_AREA)
            
            print("✅ 状态稳定！正式开始分析棋盘并读取数字特征生成矩阵...")
            # 利用 OpenCV 的轮廓边界函数对数独所在的正方形大盘范围进行精细裁剪
            cropped_grid = crop_grid(screenshot, square_contour)
            # 在空间上把棋盘均等纵横切片，彻底分割剥离出 81 个独立的单元格图像
            squares_images = split_grid(cropped_grid)
            # 将处理完成的 81 个小格子图片序列送入机器学习预测器
            sudoku = squares_images_to_sudoku(squares_images)
            
            # 判断识别出的矩阵：如果全部被解析为 0 说明是空白无数字的异常状态
            if not np.all(sudoku == 0):
                print("正在计算数独终盘答案...")
                # 调用项目底层的 SudokuSolver 回溯算法包，在内存中毫秒级解算整个数独
                solver = SudokuSolver(sudoku)
                try:
                    solved = solver.solve()
                    # 算法解算出 9x9 正确二维矩阵结果后，立即触发驱动级模拟连击将其填满
                    solve_on_website(square_contour, solved)
                    # 极速填空完毕后休息 1.5 秒，让网站充分加载出最终的 Congratulations 评分和结算图层
                    pyautogui.sleep(1.5)
                    continue
                except Exception as e:
                    print("❌ 算法解算冲突（可能是个别数字识别偏移），跳过此盘并等待重试...")
            else:
                print("⚠️ 棋盘格子全为空白，可能在转场或加载大盘中...")
        
        # ======= [第四部分：无大盘时的业务结算与大厅转场状态机] =======
        else:
            # 根据最新全景大图，日历页面和结算页面最底部的“每日数独”正文是否被深蓝色遮罩层挡住是唯一绝对线索
            # 直接对屏幕正下方（y=85%, x=50%）的特定定位像素进行高精度色值检测
            bottom_pixel = screenshot[int(h * 0.85), int(w * 0.5)]
            b, g, r = int(bottom_pixel[0]), int(bottom_pixel[1]), int(bottom_pixel[2])
            
            # 如果最底部的像素不是纯高亮的白网页背景色（说明有深蓝色全局遮罩遮挡，即代表处于结算页面）
            if not (b > 240 and g > 240 and r > 240):
                print("📡 [绝对坐标注入] 确认触发结算弹窗，正在极速点击【继续】按钮...")
                # 边界防御：确保点击坐标在缩放后的屏幕合法范围内，防止撞墙触发 FailSafeException
                click_x = min(1069, w - 2)
                click_y = min(700, h - 2)
                pyautogui.click(click_x, click_y, clicks=2, interval=0.01)
                pyautogui.sleep(1.2) # 留出页面关闭过渡时间
            else:
                # 底部恢复纯白网页底纸，说明遮罩消失，页面来到了每日挑战日历选择大厅
                print("📡 [绝对坐标注入] 确认触发日历界面，正在极跨点击【开始游戏】按钮...")
                click_x = min(1073, w - 2)
                click_y = min(619, h - 2)
                pyautogui.click(click_x, click_y, clicks=2, interval=0.01)
                pyautogui.sleep(1.5) # 给日历跳转并生成新棋盘留出过渡时间
                
            continue

# ======= [第五部分：底层核心图形预处理辅助模块] =======
def preprocess(screenshot):
    # 灰度化处理
    gray = cv2.cvtColor(screenshot, cv2.COLOR_BGR2GRAY)
    # 高斯滤波平滑图像，有效消除杂斑与噪点干扰
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    # 反色二值化 + 大津自适应阈值分割技术，将整个盘面提纯为只有 0 和 255 的纯净文字骨架黑白图
    _, thresh = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    return thresh

def find_sudoku_contour(preprocessed):
    # 提取全屏黑白拓扑网格的所有外层物理闭合轮廓
    contours, _ = cv2.findContours(preprocessed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    squares = []
    for contour in contours:
        # 对每一个轮廓进行几何外形粗过滤筛选
        if is_square(contour):
            squares.append(contour)
    # 按照轮廓所占用的真实像素面积进行从大到小降序排列
    squares = sorted(squares, key=cv2.contourArea, reverse=True)
    if len(squares) == 0:
        return None
    # 稳定返回列表里的第一个，也就是全屏面积最大、最贴合数独大框的单个矩阵元素本身
    return squares[0]

def is_square(contour):
    # 轮廓多边形几何形状逼近校准
    approx = cv2.approxPolyDP(contour, 0.01 * cv2.arcLength(contour, True), True)
    # 如果该闭合圈具备完美的 4 个顶点
    if len(approx) == 4:
        _, _, w, h = cv2.boundingRect(approx)
        aspect_ratio = w / float(h) if h > 0 else 0
        # 只要整体面积足够大（排除广告图标和按钮小方框），且长宽比接近标准的 1:1 纯正方形，判定为合法数独棋盘
        if w > 200 and h > 200 and abs(aspect_ratio - 1) < 0.05:
            return True
    return False

def crop_grid(screenshot, square):
    # 根据计算出的棋盘位置返回标准的切片区域
    x, y, w, h = cv2.boundingRect(square)
    cropped = screenshot[y:y+h, x:x+w]
    return cropped

def split_grid(cropped_grid):
    # 对剥离出来的数独棋盘进行二次骨架灰度提纯
    img = preprocess(cropped_grid)
    # 去除和网格边缘严重粘连贴合的大框线像素干扰
    img = skimage.segmentation.clear_border(img)
    # 翻转像素将数字重新调整为算法核心最喜欢的色域状态
    img = 255 - img
    height, _ = img.shape
    # 将整个方块网格在物理维度上精确平分成 9 块单元大小
    square_size = height // 9
    squares = []
    # 由左至右、由上到下，通过滑窗对 81 个坐标位置进行切片提取
    for i in range(9):
        for j in range(9):
            square_img = img[i*square_size:(i+1)*square_size, j*square_size:(j+1)*square_size]
            # 如果某个小单元格切成了空白或越界变成空数据，使用黑图保底，防止 resize 环节抛出 Bad argument 崩溃
            if square_img is None or square_img.size == 0:
                square_img = np.zeros((55, 55), dtype=np.uint8)
            else:
                # 强行缩放到机器学习模型预存的 55x55 统一标准维度分辨率
                square_img = cv2.resize(square_img, (55, 55), interpolation=cv2.INTER_AREA)
            squares.append(square_img)
    return squares

# ======= [第六部分：KNN机器学习数字特征库预测模块] =======
def squares_images_to_sudoku(squares_images):
    # 启动本地已经预存好的数字模型分类器
    knn = create_knn_model()
    sudoku = np.zeros((81), dtype=int)
    # 遍历当前网页上的 81 个单元切片
    for i, image in enumerate(squares_images):
        sudoku[i] = predict_digit(image, knn)
    # 恢复为标准的 9x9 纯数理可计算矩阵格式
    return sudoku.reshape(9, 9)

def predict_digit(img, knn):
    # 将 55x55 的图像数据展平为一维特征向量并转换为标量数值进行分类匹配预测，精准识别出格子里的数字 (1-9 或 空白0)
    img_vec = img.reshape(1, -1)
    prediction = knn.predict(img_vec)[0]
    return prediction

def create_knn_model():
    # 读取同级目录下预置的数字点阵特征样本数据集 csv 文件并训练分类器，构建预测能力
    df = pd.read_csv("dataset.csv")
    X = df.iloc[:, :-1].values
    y = df.iloc[:, -1].values
    knn = KNeighborsClassifier(n_neighbors=1)
    knn.fit(X, y)
    return knn

# ======= [第七部分：最高速度数字高速注入填空总线] =======
def solve_on_website(square_contour, solved):
    x, y, w, h = cv2.boundingRect(square_contour)
    square_size = h // 9

    # 保持恢复最原始、最高速的输入注入总线
    # 纯直接硬件点击，移除耗时的 moveTo 轨迹模拟和独立的按下弹起事件，实现一瞬间高速通关
    for i in range(9):
        for j in range(9):
            click_x = x + j * square_size + square_size // 2
            click_y = y + i * square_size + square_size // 2
            # 瞬间点击网页单元格位置
            pyautogui.click(click_x, click_y, _pause=False)
            # 瞬间按下对应数字，极速刷分
            pyautogui.press(str(solved[i, j]), _pause=False)
            # 🎯【核心修复二】：在每次高频点击事件间注入 0.005 秒微秒级微休眠
            # 作用：防止网页输入流发生事件重叠导致数字填错格子，确保 100% 填对
            pyautogui.sleep(0.005)

if __name__ == '__main__':
    main()