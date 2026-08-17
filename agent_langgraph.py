import requests
import base64
import io
import re
import os
from datetime import datetime            # ← 改动① 新增：生成时间戳用
from dotenv import load_dotenv
load_dotenv()   # 读取同目录下的 .env 文件
from PIL import Image
from langgraph.graph import StateGraph, START, END
from typing import TypedDict

# ========== 配置 ==========
DEEPSEEK_API_KEY = os.environ.get("DEEPSEEK_API_KEY", "")
ZHIPU_API_KEY = os.environ.get("ZHIPU_API_KEY", "")
DEEPSEEK_URL = "https://api.deepseek.com/chat/completions"
ZHIPU_URL = "https://open.bigmodel.cn/api/paas/v4/chat/completions"
SD_URL = "http://127.0.0.1:7860/sdapi/v1/txt2img"
NEGATIVE_PROMPT = "low quality, blurry, ugly, deformed, bad hands, extra fingers, missing fingers, deformed fingers, mutated hands, poorly drawn hands, bad anatomy"
THRESHOLD = 8
MAX_ROUNDS = 5

# 输出根目录（每次运行会自动建带时间戳的子文件夹）  ← 改动② 新增
OUTPUT_ROOT = "outputs"
RUN_DIR = OUTPUT_ROOT


# ========== 状态 ==========
class State(TypedDict):
    requirement: str       # 用户需求
    prompt: str            # 当前提示词
    image_path: str        # 当前图片路径
    score: float           # 当前评分
    round: int             # 当前轮数
    last_evaluation: str   # 最近一次评价文本
    best_score: float      # 历史最高分
    best_prompt: str       # 历史最高分对应的提示词
    best_image_path: str   # 历史最高分对应的图片


# ========== 底层工具函数 ==========
def generate_prompt(requirement: str) -> str:
    headers = {"Authorization": f"Bearer {DEEPSEEK_API_KEY}", "Content-Type": "application/json"}
    payload = {
        "model": "deepseek-chat",
        "messages": [
            {"role": "system", "content": "你是一个专业AI绘画提示词工程师。把用户的中文描述扩展成适合Stable Diffusion的英文详细提示词，包含画风、主体、细节、光线、构图等。如果画面中出现人物，提示词中必须包含完美手部约束词（perfect hands, detailed fingers, correct anatomy）。只输出提示词本身，不要输出任何解释。"},
            {"role": "user", "content": requirement}
        ],
        "temperature": 0.7
    }
    resp = requests.post(DEEPSEEK_URL, json=payload, headers=headers, timeout=30)
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"].strip()


def generate_image(prompt: str, save_path: str) -> str:
    resp = requests.post(
        SD_URL,
        json={"prompt": prompt, "negative_prompt": NEGATIVE_PROMPT, "steps": 20, "width": 512, "height": 512},
        timeout=60
    )
    resp.raise_for_status()
    img_base64 = resp.json()["images"][0]
    img_data = base64.b64decode(img_base64)
    img = Image.open(io.BytesIO(img_data))
    img.save(save_path)
    print(f"图片已保存：{save_path}")
    return save_path


def evaluate_image(image_path: str, requirement: str):
    with open(image_path, "rb") as f:
        img_base64 = base64.b64encode(f.read()).decode("utf-8")

    headers = {"Authorization": f"Bearer {ZHIPU_API_KEY}", "Content-Type": "application/json"}
    eval_instruction = (
        "请以专业插画评审的身份评价这张图。\n"
        "1. 对照用户需求，找出画面与需求不符或质量不足的地方。\n"
        "2. 最多列出3条最关键、最明显的缺陷，宁缺毋滥；"
        "如果画面与需求基本符合、没有明显缺陷，就输出'无缺陷'。\n\n"
        f"用户需求：{requirement}\n\n"
        "输出格式：\n缺陷清单：\n1. ...\n2. ...\n3. ...\n或：无缺陷\n总分：X\n改进建议：...\n\n"
        "注意：总分必须在0-10之间，8分以上必须接近商业级插画质量，请严格评分。"
    )
    payload = {
        "model": "glm-4v-flash",
        "messages": [
            {"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{img_base64}"}},
                {"type": "text", "text": eval_instruction}
            ]}
        ]
    }
    resp = requests.post(ZHIPU_URL, json=payload, headers=headers, timeout=30)
    resp.raise_for_status()
    content = resp.json()["choices"][0]["message"]["content"]

    match = re.search(r"总分[：:]\s*(\d+(?:\.\d+)?)", content)
    if match:
        score = float(match.group(1))
        score = max(0, min(10, score))
    else:
        if "无缺陷" in content:
            score = 9.5
        else:
            items = re.findall(r"^\d+\.", content, re.M)
            n = min(len(items), 4)
            score = 10 - n
    return score, content


def refine_prompt(old_prompt: str, evaluation_text: str, requirement: str) -> str:
    headers = {"Authorization": f"Bearer {DEEPSEEK_API_KEY}", "Content-Type": "application/json"}
    payload = {
        "model": "deepseek-chat",
        "messages": [
            {"role": "system", "content": (
                "你是AI绘画提示词优化专家。你会在原提示词基础上做微调。\n"
                "铁律：\n1. 必须完整保留用户原始需求中的所有关键特征（如人物身份、发型、发色、服装、场景、画风），禁止改变或删除。\n"
                "2. 只针对评审指出的具体问题做小幅修改，不要重写整个提示词。\n"
                "3. 不要凭空添加与需求无关的新元素。\n"
                "4. 直接输出修改后的英文提示词，不要解释。"
                "5. 如果画面中有手部，必须保留手部约束词（perfect hands, detailed fingers）。\n"

            )},
            {"role": "user", "content": (
                f"用户原始需求（必须严格遵守，不得改变其特征）：{requirement}\n"
                f"当前提示词：{old_prompt}\n评审意见：{evaluation_text}\n请微调当前提示词。"
            )}
        ],
        "temperature": 0.3
    }
    resp = requests.post(DEEPSEEK_URL, json=payload, headers=headers, timeout=30)
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"].strip()


# ========== Agent 节点 ==========
def plan_node(state: State):
    """规划：需求 -> 初始提示词（只跑一次）"""
    print("\n[规划节点] 生成初始提示词...")
    prompt = generate_prompt(state["requirement"])
    print(f"提示词：{prompt}")
    return {"prompt": prompt}


def generate_node(state: State):
    """执行：提示词 -> 图片"""
    round_no = state["round"]
    print(f"\n[执行节点] 第{round_no}轮生图...")
    image_path = generate_image(
        state["prompt"],
        save_path=os.path.join(RUN_DIR, f"round{round_no}.png")   # ← 改动③ 存进本次运行文件夹
    )
    return {"image_path": image_path}


def evaluate_node(state: State):
    """评价：图片 -> 分数，更新历史最优，写日志"""
    print("[评价节点] 正在评价...")
    score, content = evaluate_image(state["image_path"], state["requirement"])
    print(content)
    print(f"得分：{score}")

    # 写日志（写进本次运行文件夹）  ← 改动④
    with open(os.path.join(RUN_DIR, "result_lg.txt"), "a", encoding="utf-8") as f:
        f.write(f"第{state['round']}轮 | 评分：{score} | 图片：{state['image_path']}\n提示词：{state['prompt']}\n\n")

    # 更新历史最优（同时记住最高分那张图）
    if score > state["best_score"]:
        return {
            "score": score,
            "last_evaluation": content,
            "best_score": score,
            "best_prompt": state["prompt"],
            "best_image_path": state["image_path"]
        }
    return {"score": score, "last_evaluation": content}


def refine_node(state: State):
    """反思：评分下降则回滚最优提示词，否则改进"""
    if state["score"] < state["best_score"]:
        print(f"评分下降（{state['score']} < {state['best_score']}），回滚到历史最优提示词")
        return {"prompt": state["best_prompt"], "round": state["round"] + 1}

    print("[反思节点] 正在改进提示词...")
    new_prompt = refine_prompt(state["prompt"], state["last_evaluation"], state["requirement"])
    return {"prompt": new_prompt, "round": state["round"] + 1}


# ========== 条件边 ==========
def decide(state: State):
    if state["score"] >= THRESHOLD:
        return "end"
    if state["round"] >= MAX_ROUNDS:
        return "end"
    return "refine"


# ========== 构建状态机 ==========
graph = StateGraph(State)
graph.add_node("plan", plan_node)
graph.add_node("generate", generate_node)
graph.add_node("evaluate", evaluate_node)
graph.add_node("refine", refine_node)

graph.add_edge(START, "plan")
graph.add_edge("plan", "generate")
graph.add_edge("generate", "evaluate")
graph.add_conditional_edges("evaluate", decide, {"refine": "refine", "end": END})
graph.add_edge("refine", "generate")

app = graph.compile()

# ========== 运行 ==========
if __name__ == "__main__":
    requirement = input("请描述你想画的画面：\n> ")

    # 本次运行建一个带时间戳的新文件夹，避免覆盖之前的图  ← 改动⑤
    RUN_DIR = os.path.join(OUTPUT_ROOT, datetime.now().strftime("run_%Y%m%d_%H%M%S"))
    os.makedirs(RUN_DIR, exist_ok=True)
    print(f"本次结果保存到：{RUN_DIR}")

    # 清空旧日志，写需求（写进本次运行文件夹）
    with open(os.path.join(RUN_DIR, "result_lg.txt"), "w", encoding="utf-8") as f:
        f.write(f"用户需求：{requirement}\n\n")

    result = app.invoke({
        "requirement": requirement,
        "prompt": "",
        "image_path": "",
        "score": 0.0,
        "round": 1,
        "last_evaluation": "",
        "best_score": -1.0,
        "best_prompt": "",
        "best_image_path": ""
    })

    # 如果历史最高分比最后一轮高，就报最优结果
    if result["best_score"] > result["score"]:
        print(f"\n完成！最优结果：{result['best_image_path']}，最优得分：{result['best_score']}")
    else:
        print(f"\n完成！最终图片：{result['image_path']}，最终得分：{result['score']}")

