import dashscope
from dashscope import MultiModalConversation
import os
import json
import cv2
import pyrealsense2 as rs
import numpy as np
import json
import re
import time
# 1. 设置 API Key
dashscope.api_key = os.getenv("DASHSCOPE_API_KEY")

# 与 infer_bridge_node.py 共享的指令文件 (同目录下)
INSTRUCTION_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "task_instruction.json")

# 合法状态及固定的环形转移顺序: 只能按此顺序依次转移，不允许跳跃或回退
STATE_ORDER = [
    "Take the item from the table and place it in the basket",
    "Place the basket on the table onto the shelf at the corner of the table",
    "Ringing the bell",
]
NEXT_STATE = {state: STATE_ORDER[(i + 1) % len(STATE_ORDER)] for i, state in enumerate(STATE_ORDER)}

# 自动拍照分析间隔（秒）
CAPTURE_INTERVAL_SEC = 10.0


def write_instruction(instruction):
    with open(INSTRUCTION_FILE, "w", encoding="utf-8") as f:
        json.dump({"instruction": instruction}, f, ensure_ascii=False, indent=2)


def apply_state_transition(current_instruction, new_instruction):
    """只允许沿固定环形状态机转移一步；非法转移(跳跃/回退/未知指令)则忽略，保持当前指令"""
    if new_instruction not in STATE_ORDER:
        print(f"模型输出指令不在合法状态集合内: {new_instruction}，已忽略")
        return current_instruction

    if new_instruction == current_instruction:
        return current_instruction

    if new_instruction == NEXT_STATE[current_instruction]:
        print(f"状态转移: {current_instruction} -> {new_instruction}")
        return new_instruction

    print(f"检测到非法状态转移: {current_instruction} -> {new_instruction}，已忽略，保持当前指令")
    return current_instruction

def generate_instruction_from_image(image_path):
    messages = [
        {
            "role": "user",
            "content": [
                {"image": f"file://{image_path}"},
                # {"text": """你是一个高精度的机器人视觉分析系统。请根据以下【环境定义】和【规则】分析图像。

                # ### 环境定义（视觉锚点）：
                # 1. 主桌面（Main Table）：表面颜色为【卡其色/淡黄色】。
                # 2. 置物架（Shelf）：表面材质为【原木色/木纹】，通常位于主桌面的一角或上方。

                # ### 逻辑规则：
                # - 规则1：如果【卡其色主桌面】上有零食 -> "Take the item from the table and place it in the basket"
                # - 规则2：如果【卡其色主桌面】上没有零食，且【篮子】正放在【卡其色主桌面】上 -> "Place the basket on the table onto the shelf at the corner of the table"
                # - 规则3：如果【篮子】已经放在【原木色置物架】上，且【卡其色主桌面】是空的 -> "Ringing the bell"

                # ### 输出要求：
                # 请直接以 JSON 格式回复，严禁输出任何额外解释：
                # {
                # "surface_detected": "描述篮子下方表面的颜色和材质（卡其色桌面 或 原木色置物架）",
                # "table_status": "主桌面是否有零食？",
                # "rule_matched": 匹配到的规则编号,
                # "instruction": "最终指令"
                # }"""}

                # {
                # "text": """你是一个高精度的机器人视觉分析系统。请根据【环境定义】和【逻辑链条】严谨分析图像。

                # ### 环境定义（视觉锚点）：
                # 1. 主桌面（Main Table）：覆盖有【卡其色/淡黄色布料】的平整表面。
                # 2. 置物架（Shelf）：位于图像边缘或角落，呈现【亮黄色木纹/原木色】的木板。
                # 3. 篮子（Basket）：编织材质的圆形容器。
                # 4. 散落零食（Scattered Snacks）：指直接放置在【卡其色布料】上、且**完全位于篮子外部**的小包装物体。

                # ### 视觉分析逻辑链条：
                # 步骤 1：识别篮子下方的物理表面——是卡其色布料（桌面）还是木纹表面（置物架）？
                # 步骤 2：扫描整个卡其色布料区域，忽略篮子内部的物体。
                # 步骤 3：判定是否有任何零食的包装直接接触到了卡其色布料表面？

                # ### 逻辑规则：
                # - **规则 1**：若【卡其色主桌面】上有散落零食（无论篮子在何处） -> "Take the item from the table and place it in the basket"
                # - **规则 2**：若【卡其色主桌面】没有任何散落零食，且【篮子】正下方是【卡其色桌面】 -> "Place the basket on the table onto the shelf at the corner of the table"
                # - **规则 3**：若【卡其色主桌面】没有任何散落零食，且【篮子】正下方是【原木色置物架】 -> "Ringing the bell"

                # ### 输出要求：
                # 请直接以 JSON 格式回复，不包含任何外部解释。JSON 结构如下：
                # {
                # "basket_position": "描述篮子位置（在卡其色桌面上 / 在原木色置物架上 / 未发现篮子）",
                # "scattered_snacks_on_khaki_surface": "布尔值，仅当有零食直接接触卡其色布面且在篮子外时为 true",
                # "visual_evidence": "简述判断理由（例如：检测到4个散落包装在布面上 / 桌面布面完全干净）",
                # "rule_matched": 匹配到的规则编号,
                # "instruction": "最终指令"
                # }"""
                # }

                # {
                # "text": """你是一个高精度的机器人视觉分析系统。请根据【环境定义】和【状态判定准则】严谨分析图像。

                # ### 环境定义：
                # 1. 主桌面：白色/淡黄色布面区域。
                # 2. 机械臂/夹爪：画面中出现的机器人操作部件，可能正在抓取物体。

                # ### 状态判定准则（包含中间状态）：
                # - **判定 A：桌面零食状态**
                # - 属于“桌面有零食”的情况：零食直接接触卡其色布面 **或者** 机械臂正抓着零食但尚未松开。

                # ### 逻辑规则：
                # - **规则 1**：若【桌面有零食】（含夹爪抓取中） -> "Take the item from the table and place it in the basket"
                # - **规则 2**：若【桌面无零食】（含夹爪抓取中） -> "Place the basket on the table onto the shelf at the corner of the table"

                # ### 输出要求：
                # 请直接以 JSON 格式回复，不包含任何解释：
                # {
                # "arm_status": "描述机械臂当前动作（空闲 / 抓取零食中）",
                # "items_on_table": "布尔值，指是否有零食散落在桌面或被抓在空中",
                # "rule_matched": 匹配到的规则编号,
                # "instruction": "最终指令"
                # }"""
                # }
                {
                "text": """你是一个高精度的机器人视觉分析系统。请根据【环境定义】和【状态判定准则】严谨客观地分析图像。强烈警告：请严格区分“实体物体”与“光线阴影”，绝对不能将桌面上的投影/阴影误判为零食或机械臂！

                ### 环境定义：
                1. 主桌面：白色/淡黄色布面区域。
                2. 机械臂/夹爪：画面中具有明确材质质感的实体机器人操作部件（注意：桌面上的灰黑色投影/阴影绝对不是机械臂实体）。
                3. 零食：具备具体形状、体积、色彩或包装纹理的实体物品（阴影不是零食）。

                ### 状态判定准则：
                - **【桌面有零食】（True）**：必须清晰看到**实体零食**直接接触桌面，**或者**清晰看到实体机械臂正抓着**实体零食**。
                - **【桌面无零食】（False）**：桌面上没有任何实体零食。如果桌面上**只有阴影、投影**而没有真实的实体物品，必须判定为无零食！

                ### 逻辑规则：
                - **规则 1**：若【桌面有零食】 -> "Take the item from the table and place it in the basket"
                - **规则 2**：若【桌面无零食】 -> "Place the basket on the table onto the shelf at the corner of the table"

                ### 输出要求：
                请直接以 JSON 格式回复，不包含任何解释：
                {
                "arm_status": "描述机械臂当前动作（例如：画面中无机械臂实体 / 仅有阴影 / 空闲 / 抓取零食中）",
                "items_on_table": 布尔值, // 必须是 true 或 false（指是否有实体零食散落在桌面或被抓在空中，阴影绝对不算）
                "rule_matched": 匹配到的规则编号, // 1 或 2
                "instruction": "最终指令"
                }"""
                }
            ]
        }
    ]

    # 3. 调用 qwen-vl-max 模型
    response = MultiModalConversation.call(
        model='qwen-vl-max',
        messages=messages
    )

    # 4. 处理返回结果
    if response.status_code == 200:
        print("生成的指令如下：")
        full_text = response.output.choices[0].message.content[0]['text']
        print(f"模型原始输出: {full_text}")
        try:
            clean_json = full_text.replace("```json", "").replace("```", "").strip()
            result = json.loads(clean_json)
            instruction = result.get("instruction")
            print(f"提取到的最终指令: {instruction}")
            return instruction
            
        except Exception as e:
            print(f"解析 JSON 出错: {e}。 原始文本内容为: {full_text}")
    else:
        print(f"调用失败，错误码：{response.code}，错误信息：{response.message}")
    return None

def show_camera_preview(pipeline, window_name="RealSense 实时画面"):
    """从 pipeline 取一帧并显示在窗口中，返回该帧的 BGR 图像"""
    frames = pipeline.wait_for_frames()
    color_frame = frames.get_color_frame()
    if not color_frame:
        return None

    color_image = np.asanyarray(color_frame.get_data())
    cv2.imshow(window_name, color_image)
    return color_image

def main():
    # 运行 rs-enumerate-devices 命令查看
    target_serial = "900000000006" 

    pipeline = rs.pipeline()
    config = rs.config()

    config.enable_device(target_serial)
    config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
    ctx = rs.context()
    devices = ctx.query_devices()
    found_device = False
    print("正在检查连接的设备...")
    for dev in devices:
        sn = dev.get_info(rs.camera_info.serial_number)
        print(f"检测到设备 SN: {sn}")
        if sn == target_serial:
            found_device = True
            break

    if not found_device:
        print(f"错误：未找到序列号为 {target_serial} 的设备，请检查连接或修改代码中的序列号。")
        return
    print(f"正在启动指定的 RealSense 相机 (SN: {target_serial})...")
    try:
        pipeline.start(config)
    except Exception as e:
        print(f"无法启动相机: {e}")
        return
    
    temp_img_path = os.path.abspath("rs_capture.jpg")

    current_instruction = STATE_ORDER[0]  # 每次运行都重置为初始指令
    write_instruction(current_instruction)
    print(f"当前生效指令: {current_instruction}")

    window_name = "RealSense 实时画面"
    try:
        print("\n=== 系统就绪 ===")
        print(f"当前在线设备: {target_serial}")
        print(f"操作说明：程序每 {CAPTURE_INTERVAL_SEC:.0f} 秒自动拍照分析一次，预览窗口中按 [q] 退出")

        cv2.namedWindow(window_name, cv2.WINDOW_AUTOSIZE)
        last_capture_time = time.time()
        while True:
            color_image = show_camera_preview(pipeline, window_name)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                current_instruction = STATE_ORDER[0] 
                write_instruction(current_instruction)
                break

            if color_image is None:
                continue

            now = time.time()
            if now - last_capture_time < CAPTURE_INTERVAL_SEC:
                continue
            last_capture_time = now

            cv2.imwrite(temp_img_path, color_image)

            print("正在分析图片...")
            instruction = generate_instruction_from_image(temp_img_path)

            if instruction:
                current_instruction = apply_state_transition(current_instruction, instruction)
                if current_instruction == STATE_ORDER[1]:
                    time.sleep(3)
                write_instruction(current_instruction)

            print("-" * 30)
            print(f"模型反馈结果: {instruction}")
            print(f"当前生效指令: {current_instruction}")
            print("-" * 30)

    finally:
        cv2.destroyAllWindows()
        pipeline.stop()
        print("程序已安全退出")

if __name__ == "__main__":
    main()
