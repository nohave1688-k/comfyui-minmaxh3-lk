"""结构回归钉：conditioning 的 LK_DEBUG 哨兵必须被 try/except 包住。

历史事故：块 1 的闸门曾被提到 try 外——LK_DEBUG 未设（默认）时
`raise _StopDebugPNG()` 直接炸掉整个 build_conditioning，每个带参考图的
运行全崩。py_compile 只看语法看不出这种结构问题，故用 AST 钉死：

    gh/conditioning.py 中每一条 `raise _StopDebugPNG` 都必须位于一个
    带有 `except _StopDebugPNG` 处理器的 try 块体内。

运行：  <aki>/python/python.exe tests/test_conditioning_gates.py
"""
import ast
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(_HERE)
_COMFY = os.path.abspath(os.path.join(_REPO, "..", ".."))
for path in (_COMFY, _REPO):
    if path not in sys.path:
        sys.path.insert(0, path)

SOURCE = os.path.join(_REPO, "gh", "conditioning.py")


def _raises_sentinel(node):
    """Raise 节点抛的是否为 _StopDebugPNG（带括号或不带）。"""
    r = node.exc
    if isinstance(r, ast.Call):
        r = r.func
    return isinstance(r, ast.Name) and r.id == "_StopDebugPNG"


def _handled_by(node, handlers):
    """该 raise 是否处于某个 except _StopDebugPNG 的 try 体内。"""
    for h in handlers:
        if h[0] <= node.lineno < h[1] and node.col_offset >= h[2]:
            return True
    return False


def test_sentinel_raises_are_swallowed():
    tree = ast.parse(open(SOURCE, encoding="utf-8").read())
    # 收集所有 (try_start, try_end, col) 且带 except _StopDebugPNG 的 try 块
    protected = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Try):
            for handler in node.handlers:
                name = handler.type
                if isinstance(name, ast.Name) and name.id == "_StopDebugPNG":
                    protected.append((node.lineno, node.end_lineno, node.col_offset))
                    break
    assert protected, "找不到任何 except _StopDebugPNG 处理器——哨兵机制被整个移除了？"

    bad = []
    total = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.Raise) and _raises_sentinel(node):
            total += 1
            if not _handled_by(node, protected):
                bad.append(f"line {node.lineno}")

    assert total >= 2, f"哨兵 raise 数量异常减少（{total}）——存证闸门可能被删了"
    assert not bad, f"以下 _StopDebugPNG raise 不在任何捕获它的 try 体内（会直接炸节点）: {bad}"
    print(f"  ok  {total} 处 _StopDebugPNG raise 全部位于被 except 捕获的 try 体内")


def main():
    test_sentinel_raises_are_swallowed()
    print("ALL TESTS PASSED")


if __name__ == "__main__":
    main()
