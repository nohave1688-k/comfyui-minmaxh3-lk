"""手工打包 LKH3 台本 skill：examples/doc_skill/ → examples/lk3-script-doc.zip。

薄壳——zip 构建唯一实现 = gh.doc_import.build_skill_zip_bytes（面板「技能包」
下载路由每请求现建用的同一函数），本脚本只负责把字节写成文件，供不跑
ComfyUI 的场景（如直接从 GitHub 分发）使用。平时装插件的用户走面板下载即
可，不存在陈旧包问题；源目录内容受 tests/test_doc_skill.py 守卫。
平台导入兜底：不支持技能包导入的平台，把 SKILL.md 正文贴为前置指令。
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.abspath(os.path.join(HERE, ".."))
COMFY = r"F:/ComfyUI-aki-v3.2/ComfyUI"
sys.path.insert(0, PKG)
sys.path.insert(0, COMFY)

from gh import doc_import as di

OUT = os.path.join(PKG, "examples", "lk3-script-doc.zip")

with open(OUT, "wb") as fh:
    fh.write(di.build_skill_zip_bytes())
print("zip →", OUT)
