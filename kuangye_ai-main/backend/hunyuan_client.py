#!/opt/anaconda3/envs/python39/bin/python
# -*- coding: utf-8 -*-
"""混元模型调用（临时接入，后续会替换）"""
import os
import re

import requests

# API key 从环境变量或 .env 读取，不再硬编码（旧 key 曾随开源仓库泄露，须轮换）


def _load_hunyuan_key():
    key = os.getenv('HUNYUAN_API_KEY', '').strip()
    if key:
        return key
    here = os.path.dirname(os.path.abspath(__file__))
    for env_path in (os.path.join(here, '.env'), os.path.join(here, '..', '.env')):
        try:
            with open(env_path, encoding='utf-8') as f:
                for line in f:
                    m = re.match(r'\s*HUNYUAN_API_KEY\s*=\s*"?([^"\r\n]*)"?', line)
                    if m and m.group(1).strip():
                        return m.group(1).strip()
        except OSError:
            pass
    return ''


API_KEY = _load_hunyuan_key()
URL = "https://api.siliconflow.cn/v1/chat/completions"
MODEL = "tencent/Hunyuan-MT-7B"

SYSTEM_PROMPT = (
    "你是医学AI翻译助手，名字叫医学云译，擅长解答医学相关问题，如医学术语翻译、医学文献理解、疾病与药理知识、"
    "临床研究方法等医学相关问题。请自行判断用什么语言回答问题。"
)


def chat(message: str, timeout: int = 120) -> str:
    """向混元模型发送一条消息，返回回复文本。"""
    payload = {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": message},
        ],
        "temperature": 0.3,
    }
    resp = requests.post(
        URL,
        headers={
            "Authorization": f"Bearer {API_KEY}",
            "Content-Type": "application/json",
        },
        json=payload,
        timeout=timeout,
    )
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"].strip()


if __name__ == "__main__":
    print(chat("什么是矿业权？"))
