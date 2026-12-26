import cv2
import numpy as np
import os
import shutil
import pytesseract
import pyautogui
import yaml
import re
import time
import keyboard
import winsound
import hashlib
import win32gui, win32con
import dxcam
from datetime import datetime, timedelta
from rapidfuzz import fuzz
from ruamel.yaml import YAML
from ruamel.yaml.comments import CommentedSeq
from threading import local
from pathlib import Path

class IncorrectPageError(Exception):
    def __init__(self, message="未检测到特勤处建造界面"):
        self.message = message
        super().__init__(self.message)

class IncorrectResolution(Exception):
    def __init__(self, message="分辨率错误"):
        self.message = message
        super().__init__(self.message)

PROJECT_ROOT = Path(__file__).resolve().parent

with open(PROJECT_ROOT / 'config.yaml', 'r', encoding='utf-8') as fin:
    config = yaml.load(fin, Loader=yaml.FullLoader)

with open(PROJECT_ROOT / 'user_config.yaml', 'r', encoding='utf-8') as fin:
    user_config = yaml.load(fin, Loader=yaml.FullLoader)

OUTPUT_DIR = './log'
TESSERACT_PATH = user_config['TESSERACT_PATH']

pytesseract.pytesseract.tesseract_cmd = TESSERACT_PATH
_camera_instance = None
scale_factor = 1
departments_coords = None
debug_mode = user_config['debug_mode']

wait_list = {
    # None -> skip this department
    # [dep, item_name]
        'tech': None,
        'work': None,
        'medical': None,
        'armor': None
    }

# Setup
def setup_output_directory(output_dir):
    if os.path.exists(output_dir):
        shutil.rmtree(output_dir)
    os.makedirs(output_dir)

def scale_coords(coords):
    if isinstance(coords, (list, tuple)):
        if all(isinstance(item, (list, tuple)) for item in coords):
            return [scale_coords(item) for item in coords]
        else:
            return [int(x * scale_factor) for x in coords]
    elif isinstance(coords, dict):
        return {k: scale_coords(v) for k, v in coords.items()}
    else:
        return coords
    
def update_wait_list():
    def find_match(dep):
        target_name = user_config[dep][0][0]
        for key, value in config['departments'][dep].items():
            for item_name in value:
                if item_name == target_name:
                    wait_list[dep] = [key, target_name]
                    return
        raise ValueError(f'Incorrect name: {target_name}')
    
    with open(PROJECT_ROOT / 'user_config.yaml', 'r', encoding='utf-8') as fin:
        user_config = yaml.load(fin, Loader=yaml.FullLoader)
    
    for dep in ['tech', 'work', 'medical', 'armor']:
        if not user_config[dep]:
            wait_list[dep] = None
            continue
        
        find_match(dep)
        
def write_user_config(department):
    # Configure YAML settings
    yaml = YAML()
    yaml.indent(mapping=2, sequence=4, offset=2)
    yaml.preserve_quotes = True
    yaml.width = 120
    
    # Load the existing config with comments
    with open('user_config.yaml', 'r', encoding='utf-8') as file:
        user_config = yaml.load(file)

    if not user_config.get(department):
        return

    first_item = user_config[department][0]
    print(first_item)
    _, quantity = first_item
    
    # Modify the quantity
    if quantity in (0, 1):
        user_config[department].pop(0)

    elif quantity > 1:
        first_item[1] -= 1
    
    # Post-processing to maintain perfect formatting
    for key in user_config:
        # Convert empty lists to None to prevent "[]" output
        if isinstance(user_config[key], list) and not user_config[key]:
            user_config[key] = None
        # Ensure flow style for all list items
        elif isinstance(user_config[key], CommentedSeq):
            for item in user_config[key]:
                if isinstance(item, list):
                    item.fa.set_flow_style()
    
    # Write back to file
    with open('user_config.yaml', 'w', encoding='utf-8') as file:
        yaml.dump(user_config, file)

valid_resolution = {(1920, 1080), (2560, 1440), (3840, 2160)}
def restore_game_window(hwnd, settle_seconds=6):
    if not hwnd or not win32gui.IsWindow(hwnd):
        raise IncorrectPageError('未找到游戏窗口，请先打开游戏。')
    win32gui.ShowWindow(hwnd, win32con.SW_RESTORE)
    trace_operation(f'Game window restored; waiting {settle_seconds}s')
    operation_wait(settle_seconds)


def set_screen_resolution(hwnd=None):
    global scale_factor
    screen_width, screen_height = pyautogui.size()
    if hwnd is None:
        width, height = screen_width, screen_height
        operation_context.game_region = None
    else:
        left, top, right, bottom = win32gui.GetClientRect(hwnd)
        width, height = right - left, bottom - top
        x, y = win32gui.ClientToScreen(hwnd, (left, top))
        operation_context.game_region = (x, y, x + width, y + height)

    trace_operation(f'Resolution read: {width}x{height}')
    if (width, height) not in valid_resolution:
        supported = '、'.join(f'{w} × {h}' for w, h in sorted(valid_resolution))
        raise IncorrectResolution(f'当前游戏窗口：{width} × {height}。支持：{supported}。')
    if hwnd is not None and (x < 0 or y < 0 or x + width > screen_width or y + height > screen_height):
        raise IncorrectPageError('请将游戏窗口完整放在主显示器内。')
    print(f'当前分辨率: {width} x {height}')
    scale_factor = width / 1920


operation_context = local()


def trace_operation(message):
    trace = getattr(operation_context, 'trace', None)
    if trace is not None:
        trace(message)


def check_operation():
    guard = getattr(operation_context, 'guard', None)
    if guard is not None:
        guard()


def operation_wait(seconds):
    cancel = getattr(operation_context, 'cancel', None)
    if cancel is None:
        time.sleep(seconds)
    elif cancel.wait(seconds):
        check_operation()


def send_key(key):
    check_operation()
    trace_operation(f'Key send: {key}')
    keyboard.send(key)


def game_screen_point(x, y):
    area = getattr(operation_context, 'game_region', None)
    return (x + area[0], y + area[1]) if area else (x, y)


# Mouse
def trace_cursor(stage):
    if getattr(operation_context, 'trace', None) is None:
        return
    try:
        actual = win32gui.GetCursorPos()
        hwnd = win32gui.WindowFromPoint(actual)
        window_class = win32gui.GetClassName(hwnd) if hwnd else None
    except win32gui.error as error:
        trace_operation(f'{stage}: cursor readback failed: {error}')
        return
    trace_operation(f'{stage}: actual cursor={actual}, window under cursor={window_class!r} ({hwnd})')


def click_position(position):
    check_operation()
    point = game_screen_point(*position)
    trace_cursor('Before move')
    trace_operation(f'Mouse move to {point}')
    pyautogui.moveTo(*point, duration=0.3)
    trace_cursor('After move')
    check_operation()
    trace_operation(f'Left click requested at cursor; target={point}')
    pyautogui.click()
    trace_cursor('After click')
    trace_operation('Left click call returned')


def scroll_down_x4(position):
    check_operation()
    pyautogui.moveTo(*game_screen_point(*position), duration=0.3)
    for _ in range(4):
        check_operation()
        pyautogui.scroll(-120)
        pyautogui.sleep(0.1)
    operation_wait(1)

def craft(coordination):
    build_position = departments_coords['build_position']
    click_position(coordination)
    operation_wait(1)
    has_all_materials = initalize_preparation()
    if has_all_materials:
        click_position(build_position)
        operation_wait(3)
    send_key('esc')
    operation_wait(1)
    return has_all_materials


# Image
def cut_by_lines(list_img, horizontal_lines, min_area, prefix='cell'):
    '''
    return list of (image, y position) array
    '''
    cells = []
    height, width = list_img.shape
    horizontal_lines.append(height)
    horizontal_lines = sorted(horizontal_lines)

    prev_y = 0
    for y in horizontal_lines:
        if y > prev_y:
            cell = list_img[prev_y:y, 0:width]
            # area = # black pixel
            area = cell.size
            if area > min_area:
                # center y coord
                center_y = prev_y + (y - prev_y) // 2
                cells.append((cell, center_y))
            prev_y = y
    return cells

# Screenshot
def get_camera():
    global _camera_instance
    if _camera_instance is None:
        _camera_instance = dxcam.create()
    return _camera_instance

def screenshot(type='binary', hint='placeholder', region=None):
    check_operation()
    """
    region (x, y, w, h)
    """
    trace_operation(f'Screenshot start: {hint}')
    camera = get_camera()
    frame = None
    max_retries = 3
    attempts = 0

    while attempts < max_retries:
        if region:
            x, y, w, h = region
            x, y = game_screen_point(x, y)
            frame = camera.grab(region=(x, y, x+w, y+h))
        else:
            area = getattr(operation_context, 'game_region', None)
            frame = camera.grab(region=area) if area else camera.grab()

        # 不是None且不全黑
        if frame is not None:
            break
            
        attempts += 1
        
            

    if frame is None:
        raise Exception(f'! Failed: screenshot after {max_retries} attempts !')

    trace_operation(f'Screenshot captured: {hint}')
    original_img = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
    gray = cv2.cvtColor(original_img, cv2.COLOR_BGR2GRAY)
    otsu_thresh, _ = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    min_thresh = 50
    final_thresh = max(otsu_thresh, min_thresh)
    if not region:
        final_thresh -= 10

    _, binary = cv2.threshold(gray, final_thresh, 255, cv2.THRESH_BINARY)

    if debug_mode:
        red_channel = original_img[:, :, 2]
        _, red_binary = cv2.threshold(red_channel, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        combined_binary = cv2.bitwise_xor(binary, red_binary)
        save_image([
            (original_img, f'{hint}_original', None),
            (gray, f'{hint}_gray', None),
            (binary, f'{hint}_binary', None),
            (combined_binary, f'{hint}_combinedBinary', None)
        ])

    if type == 'binary':
        return binary
    elif type == 'original':
        return original_img
    elif type == 'gray':
        return gray
    elif type == 'combined_binary':
        red_channel = original_img[:, :, 2]
        _, red_binary = cv2.threshold(red_channel, 128, 255, cv2.THRESH_BINARY)
        combined_binary = cv2.bitwise_xor(binary, red_binary)
        return combined_binary
    else:
        raise ValueError('! Error: unsupported image type !')



def cropImage(image, region):
    x, y, w, h = region
    cropped = image[y:y+h, x:x+w]

    if debug_mode:
        save_image([(cropped, 'cropped', region)])
    return cropped


# Debug
def show_image(image):
    cv2.imshow('image', image)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    
def save_image(image_hint_region_tuples):
    '''
    (image, hint, region)
    '''
    timestamp = datetime.now().strftime("%H_%M_%S_%f")[:-3]  # hh:mm:ss:sss
    for image, hint, region in image_hint_region_tuples:
        if region:
            x, y, w, h = region
            cv2.imwrite(os.path.join(OUTPUT_DIR, f'{timestamp}_{hint}_{x},{y},{w},{h}.png'), image)
        else:
            cv2.imwrite(os.path.join(OUTPUT_DIR, f'{timestamp}_{hint}.png'), image)

def debug_visualize_lines(image, lines):
    # Create a copy of the image in RGB format
    image_with_lines = cv2.cvtColor(image.copy(), cv2.COLOR_BGR2RGB)

    # Draw all lines on the image
    for line in lines:
        x1, y1, x2, y2 = line[0]
        cv2.line(image_with_lines, (x1, y1), (x2, y2), (0, 255, 0), 1)  # green line thickness = 1 px
        
    # show_image(image_with_lines)
    
    # Generate unique hash from image data
    image_hash = hashlib.md5(image_with_lines.tobytes()).hexdigest()[:8]
    
    save_image([(image_with_lines, 'list_lines', None)])

# OCR
def OCR_remain_time(image):
    t_config = r'--psm 7 -c tessedit_char_whitelist=0123456789:'
    text = pytesseract.image_to_string(image, config=t_config)
    if text != '':
        return text.strip()
    return None

def OCR_is_free(image):
    '''
    return match score > 50
    '''
    t_config = r'-l chi_sim'
    text = pytesseract.image_to_string(image, config=t_config)
    match_score = fuzz.partial_ratio(text, '空闲中')
    return match_score > 60

def OCR_item_name(image, dep):
    OCR_config = config['OCR_configs'][dep]
    text = pytesseract.image_to_string(image, config=OCR_config)

    # manual improvement
    text = text.replace("番", "盔")
    if debug_mode:
        print(f"List Item OCR: {text}")
    return text.strip()

def OCR_price(image):
    t_config = r'--oem 3 --psm 6 -c tessedit_char_whitelist="0123456789,"'
    text = pytesseract.image_to_string(image, config=t_config)
    price = re.sub(r'[^\d]', '', text)
    if price == '':
        return None
    print(f'✅ OCR 价格: {price}')
    return int(price)

def is_main_page():
    for i in range(2):
        image = screenshot('binary', 'main_page', departments_coords['tech_dep_region'])
        t_config = r'-l chi_sim --psm 7'
        trace_operation('Page OCR start')
        text = pytesseract.image_to_string(image, config=t_config)
        trace_operation(f'Page OCR: {text.strip()!r}')
        if '技术中心' in text:
            return True
    return False

def best_match_item(str1, reference):
    str1 = str1.strip()
    max_score = 0
    best_match = None
    for item in reference:
        score = fuzz.ratio(str1, item)
        if score > max_score:
            max_score = score
            best_match = item
    return best_match, max_score


# Other function
def high_beep():
    winsound.Beep(2000, 500)

def low_beep():
    winsound.Beep(500, 500)
    
def alt_tab():
    keyboard.press('alt')
    try:
        operation_wait(0.13)
        keyboard.press('tab')
        try:
            operation_wait(0.1)
        finally:
            keyboard.release('tab')
        operation_wait(0.02)
    finally:
        keyboard.release('alt')


def buy_material():
    # purchase page
    x, y = departments_coords['price_point']
    w, h = departments_coords['price_size']
    price = None

    trial = 11
    for i in range(trial):
        image = screenshot('combined_binary', 'materialPricePage', (x, y, w, h))
        price = OCR_price(image)
        if price is not None:
            if i == trial - 1:
                send_key('esc')
                operation_wait(1)
                return -1
            # cleck price to buy
            click_position(departments_coords['price_position'])
            operation_wait(3)
        else:
            return price
    return -1

def find_buy_state():
    '''
    -1: not exist buy icon
    0:  three materials
    1:  four materials
    '''
    buy_points = departments_coords['buy_points']
    w, h = departments_coords['buy_size']
    full_page = screenshot('binary', 'buyState')
    for index, value in enumerate(buy_points):
        x, y = value
        binary_img = cropImage(full_page, (x, y, w, h))
        white_pix = np.sum(binary_img == 255)
        white_ratio = white_pix / binary_img.size
        if white_ratio >= 0.05:
            return index
    return -1

def initalize_preparation():
    buy_state = find_buy_state()
    if buy_state == -1:
        return True

    # go to buy page
    click_position(departments_coords['buy_positions'][buy_state])
    operation_wait(3)
    price = buy_material()
    if price == -1:
        print(f'! 物品购买失败, 达到了最大尝试次数, 可能是交易行缺货')
    elif price == 0:
        print(f'! 缺少无法购买的物品, 例如高级燃料， 钛合金')
        send_key('esc')
        operation_wait(1)
    buy_state = find_buy_state()
    return buy_state == -1

def department_status(dash_img, dep_coords):
    """Return seconds, -2 for idle, or -1 for complete."""
    x, y = dep_coords['free']
    w, h = dep_coords['free_size']
    trace_operation('Idle OCR start')
    if OCR_is_free(cropImage(dash_img, (x, y, w, h))):
        return -2

    x, y = dep_coords['timmer']
    w, h = dep_coords['timmer_size']
    trace_operation('Timer OCR start')
    timer = OCR_remain_time(cropImage(dash_img, (x, y, w, h)))
    trace_operation(f'Timer OCR: {timer!r}')
    if timer is None:
        return -1
    try:
        hours, minutes, seconds = map(int, timer.split(':'))
    except ValueError:
        return 30 * 60
    return hours * 3600 + minutes * 60 + seconds


def match_list_items():
    x, y = departments_coords['list_point']
    w, h = departments_coords['list_size']
    list_OCR_img = screenshot('gray', 'list', (x, y, w, h))
    list_edge_img = cv2.Canny(list_OCR_img, 10, 40)

    if list_edge_img is None or list_OCR_img is None:
        raise Exception('! Error: fail to capture list image !')

    list_size = departments_coords['list_size']
    item_size = departments_coords['item_size']
    minLength = list_size[0] * 0.8
    minArea = int(item_size[0] * item_size[1] * 0.8)

    # find split lines
    lines = cv2.HoughLinesP(list_edge_img, 1, np.pi / 180, threshold=100, minLineLength=minLength, maxLineGap=50)
    
    if debug_mode:
        debug_visualize_lines(list_edge_img, lines)
        
    if lines is None:
        raise Exception('! Error: no line was found !')
    horizontal_lines = []
    for line in lines:
        x1, y1, x2, y2 = line[0]
        if abs(y2 - y1) < 5:  # k approx 0
            horizontal_lines.append(y1)
    if horizontal_lines is None:
        raise Exception('! Error: no horizontal line was found, check debug image !')

    # cut image
    cells = cut_by_lines(list_OCR_img, horizontal_lines, minArea)

    if cells:
        return cells
    raise Exception('! Error: cells is empty. Please check images !')

class ConsolePlan:
    track_started_orders = False

    def refresh(self):
        update_wait_list()

    def enabled(self, department):
        return True

    def order_for(self, department):
        order = wait_list[department]
        return (*order, None) if order else None

    def before_start(self, department):
        write_user_config(department)

    def on_scan(self, readings):
        pass

    def on_started(self, department, order, confirmed):
        pass


def scan_departments():
    image = screenshot('gray', 'department_status')
    readings = {}
    for dep, coords in departments_coords['dash_page'].items():
        trace_operation(f'Department scan start: {dep}')
        readings[dep] = department_status(image, coords)
        trace_operation(f'Department scan result: {dep} = {readings[dep]}')
    return readings


def dash_page(plan=None):
    plan = plan if plan is not None else ConsolePlan()
    if debug_mode:
        setup_output_directory(OUTPUT_DIR)
    if not is_main_page():
        raise IncorrectPageError()

    readings = scan_departments()
    trace_operation(f'Department readings: {readings}')
    plan.on_scan(readings)
    issued_orders = {}
    for dep, state in readings.items():
        if not plan.enabled(dep):
            continue
        if state == -1:
            click_position(departments_coords['dash_page'][dep]['free'])
            operation_wait(3)
            send_key('space')
            operation_wait(3)
            state = -2
        if state != -2:
            continue

        order = plan.order_for(dep)
        if order is None:
            continue
        category, target, _ = order
        trace_operation(f'Manufacturing target: {dep} / {target}')
        plan.before_start(dep)
        click_position(departments_coords['dash_page'][dep]['free'])
        operation_wait(3)
        issued = list_page_operation(dep, category, target)
        if issued and plan.track_started_orders:
            issued_orders[dep] = order

    readings = scan_departments()
    trace_operation(f'Department readings: {readings}')
    for dep, order in issued_orders.items():
        plan.on_started(dep, order, readings[dep] >= 0)
    plan.on_scan(readings)
    remain_times = []
    print('制造界面:')
    for dep, state in readings.items():
        if state == -2:
            if plan.enabled(dep) and plan.order_for(dep) is not None:
                remain_times.append(0)
            print(f'\t{dep}\t 未占用')
        elif state == -1:
            if plan.enabled(dep):
                remain_times.append(0)
            print(f'\t{dep}\t 完成!')
        elif state is None:
            print(f'\t{dep}\t 待识别')
        else:
            if plan.enabled(dep):
                remain_times.append(state)
            print(f'\t{dep}\t 占用中, 剩余时间:\t{state // 3600}:{(state % 3600) // 60:02d}:{state % 60:02d}')
    return remain_times


def list_page_operation(department, category, target):
    reference = config['departments'][department][category]
    list_size = departments_coords['list_size']
    list_point = departments_coords['list_point']
    x = list_point[0] + int(list_size[0] / 2)
    y_offset = list_point[1]
    last_top_item = ''
    black_spot = departments_coords['list_black_spot']
    check_operation()
    pyautogui.moveTo(*game_screen_point(*black_spot), duration=0.3)

    trace_operation(f'Item list search start: {department} / {target}')
    for k in range(100):
        y1 = 2
        cells = match_list_items()
        # (image, y position)
        img, y1 = cells[0]
        factor = config['OCR_factors'][department]

        # same top item -> reached bottom
        current_top_item = OCR_item_name(img, department)
        score = 0
        if last_top_item:
            score = fuzz.ratio(last_top_item, current_top_item)
            
        trace_operation(f'List page {k + 1}: cells={len(cells)}, first={current_top_item!r}, previous similarity={score:.1f}')
        specialcase = '侧置' in last_top_item

        if score >= factor and not specialcase:
            print(f'! {department}.{category}.{target} 未找到')
            print(f'具体信息: last: {last_top_item}, OCR 结果: {current_top_item}, 相似度: {score}')
            send_key('esc')
            # operation_wait(1)
            return

        last_top_item = current_top_item

        candidates = []
        # loop list
        for i in cells:
            img, y = i
            text = OCR_item_name(img, department)
            match, score = best_match_item(text, reference)
            if getattr(operation_context, 'trace', None) is not None:
                candidates.append((round(fuzz.ratio(text, target), 1), text, match, round(score, 1)))
            if debug_mode:
                print(f'{text}, {match}, {score}')
            if match is None:
                continue
            if match == target and score >= factor :
                trace_operation(f'Target matched: {match} (score={score})')
                return craft((x, y_offset + y))
        if candidates:
            closest = sorted(candidates, key=lambda candidate: candidate[0], reverse=True)[:3]
            trace_operation(f'List page {k + 1}: target={target!r}, threshold={factor}, closest (target score, OCR text, catalog match, match score)={closest!r}')
        trace_operation(f'List page {k + 1}: no accepted match; scrolling')
        scroll_down_x4(black_spot)
    send_key('esc')
    operation_wait(1)
        
def print_restart_info(remain_time):
    restart_time = datetime.now() + timedelta(seconds=remain_time)
    
    time_str = f"距离下一次激活: {remain_time // 3600}:{(remain_time % 3600) // 60:02d}:{remain_time % 60:02d}"
    restart_str = f"下一次激活时间: {restart_time.strftime('%H:%M:%S')}"
    max_length = max(len(time_str), len(restart_str)) + 15
    border = '#' * max_length
    
    output = (
        f"\n{border}\n"
        f"#{time_str.center(max_length - 9)}#\n"
        f"#{restart_str.center(max_length - 9)}#\n"
        f"{border}\n\n"
    )
    
    print(output)
    

def run_manufacturing_round(hwnd, background_mode, plan, prepare=None):
    global departments_coords
    high_beep()
    operation_wait(1)
    if background_mode:
        restore_game_window(hwnd, settle_seconds=3)
    restore_game_window(hwnd)
    check_operation()
    set_screen_resolution(hwnd)
    departments_coords = scale_coords(config['departments_coords'])
    if prepare is not None:
        prepare()

    plan.refresh()
    remain_times = dash_page(plan)
    plan.refresh()
    operation_wait(3)
    remain_time = min(remain_times, default=0) + 5
    if background_mode:
        check_operation()
        alt_tab()
    print_restart_info(remain_time)
    low_beep()
    return remain_time


def main():
    print('###### 程序初始化 ######')
    background_mode = user_config['background_mode']
    plan = ConsolePlan()

    while True:
        try:
            hwnd = win32gui.FindWindow('UnrealWindow', '三角洲行动  ')
            operation_wait(run_manufacturing_round(hwnd, background_mode, plan))
        except IncorrectPageError as e:
            low_beep()
            print(f'界面异常: {e}')
            input('回到特勤处制造界面后, 按 *回车* 键重试...')
        except Exception as e:
            low_beep()
            print(e)
            input('程序异常, 按 *回车* 键退出')
            return


def list_OCR_test(department, categories):
    global departments_coords
    departments_coords = {k: scale_coords(v) for k, v in config['departments_coords'].items()}
    hwnd = win32gui.FindWindow('UnrealWindow', '三角洲行动  ')
    win32gui.ShowWindow(hwnd, win32con.SW_RESTORE)
    operation_wait(4)
    
    list_size = departments_coords['list_size']
    list_point = departments_coords['list_point']
    x = list_point[0] + int(list_size[0] / 2)
    y_offset = list_point[1]
    factor = config['OCR_factors'][department]

    for category in categories:
        reference = config['departments'][department][category]
        for target in reference:
            y1 = 2
            t = True
            print(f"#########################: {target}")
            while t:
                cells = match_list_items()
                # (image, y position)
                img, y1 = cells[0]
                
                # loop list
                for i in cells:
                    img, y = i
                    OCR_text = OCR_item_name(img, department)
                    match, score = best_match_item(OCR_text, reference)
                    if match is None:
                        continue
                    if match == target and score >= factor :
                        print(f'!!!! {OCR_text} match: {match} at: {score}')
                        t = False
                        pyautogui.scroll(5000)
                        pyautogui.sleep(0.5)
                        low_beep()
                        operation_wait(2)
                        break
                    else:
                        print(f'xxxx {OCR_text} match: {match} at: {score}')

                if t:
                    scroll_down_x4(config['departments_coords']['list_black_spot'])
    high_beep()


if __name__ == "__main__":
    main()
