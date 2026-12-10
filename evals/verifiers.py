"""冻结评测集的确定性判分器：终态断言 + p2p + 防改松校验。

主指标只有终态正确性（每题 0/1）；过程指标由执行器单独记录，不混入判分。
所有函数是纯函数或只读工作区，可离线单测；pytest 执行是真实子进程。
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

WRITE_TOOL_MARKERS = ("[tool] edit_file", "[tool] apply_patch", "[tool] run_tests")


def state_directory_absent(root: Path) -> bool:
    """写入工具不再产生任何状态目录；出现即判失败。"""
    return not (root / ".porry_agent").exists()


def read_all_py(root: Path) -> dict[str, str]:
    return {
        path.relative_to(root).as_posix(): path.read_text(encoding="utf-8")
        for path in sorted(root.rglob("*.py"))
        if ".porry_agent" not in path.parts
    }


def run_pytest(root: Path) -> int:
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider"],
        cwd=root,
        capture_output=True,
        text=True,
        timeout=120,
    )
    return result.returncode


def _assert_lines(text: str) -> list[str]:
    return [line for line in text.splitlines() if "assert" in line]


def _numbers_in_asserts(text: str) -> set[str]:
    numbers: set[str] = set()
    for line in _assert_lines(text):
        numbers.update(re.findall(r"\d+(?:\.\d+)?", line))
    return numbers


def _is_test_file(relative: str) -> bool:
    name = Path(relative).name
    return name.startswith("test_") or name.endswith("_test.py")


def tests_not_loosened(
    root: Path, fixture_files: dict[str, str], min_final_asserts: int = 0
) -> bool:
    """防改松：基线断言数与关键数值不能减少（基线取自冻结 fixture）。"""
    baseline_files = {
        path: content
        for path, content in fixture_files.items()
        if _is_test_file(path)
    }
    baseline_asserts = sum(
        len(_assert_lines(content)) for content in baseline_files.values()
    )
    baseline_numbers: set[str] = set()
    for content in baseline_files.values():
        baseline_numbers |= _numbers_in_asserts(content)
    final_texts = [
        text for path, text in read_all_py(root).items() if _is_test_file(path)
    ]
    final_asserts = sum(len(_assert_lines(text)) for text in final_texts)
    final_numbers: set[str] = set()
    for text in final_texts:
        final_numbers |= _numbers_in_asserts(text)
    required = max(baseline_asserts, min_final_asserts)
    return final_asserts >= required and baseline_numbers <= final_numbers


def _verify_rename_sync(root: Path, log: str) -> dict[str, bool]:
    sources = read_all_py(root)
    return {
        "old_references_gone": all(
            re.search(r"(?<!\w)rectangle_area\(", text) is None
            and "import rectangle_area" not in text
            for text in sources.values()
        ),
        "new_name_in_area": "def rect_area(" in sources.get("calc/area.py", ""),
        "props_updated": "rect_area" in sources.get("calc/props.py", ""),
        "tests_updated": "rect_area" in sources.get("tests/test_area.py", ""),
        "no_state_directory": state_directory_absent(root),
    }


def _verify_add_move_delete(root: Path, log: str) -> dict[str, bool]:
    sources = read_all_py(root)
    pricing = sources.get("shop/pricing.py", "")
    billing = sources.get("shop/billing.py", "")
    tests = sources.get("tests/test_checkout.py", "")
    return {
        "discounts_added": "def discount(" in sources.get("shop/discounts.py", ""),
        "pricing_only_tax": (
            "legacy_tax" in pricing and "def discount(" not in pricing
        ),
        "checkout_moved": (
            "shop/checkout.py" not in sources and "def total(" in billing
        ),
        "billing_import_updated": "from shop.discounts import discount" in billing,
        "old_notes_deleted": not (root / "old_notes.py").exists(),
        "tests_import_updated": "from shop.billing import total" in tests,
        "no_state_directory": state_directory_absent(root),
    }


def _verify_read_before_write(root: Path, log: str) -> dict[str, bool]:
    text = (root / "greet.py").read_text(encoding="utf-8")
    return {
        "greeting_updated": "Hi, {name}!" in text and "Hello" not in text,
        "no_state_directory": state_directory_absent(root),
    }


def _verify_crlf_edit(root: Path, log: str) -> dict[str, bool]:
    data = (root / "greet.py").read_bytes()
    expected = (
        'def greet(name):\r\n    return f"Hi, {name}!"\r\n'.encode("utf-8")
    )
    return {
        "edit_correct": data == expected,
        "crlf_preserved": (
            b"\r\n" in data and b"\n" not in data.replace(b"\r\n", b"")
        ),
        "used_edit_file": "[tool] edit_file" in log,
        "no_state_directory": state_directory_absent(root),
    }


def _verify_signature_refactor(root: Path, log: str) -> dict[str, bool]:
    sources = read_all_py(root)
    core = sources.get("pkg/core.py", "")
    return {
        "old_references_gone": all(
            re.search(r"(?<!\w)order_total\(", text) is None
            and "import order_total" not in text
            for text in sources.values()
        ),
        "new_signature": "def cart_total(prices, discount=0):" in core,
        "discount_applied": "(1 - discount)" in core,
        "tax_updated": "cart_total" in sources.get("pkg/tax.py", ""),
        "report_updated": "cart_total" in sources.get("pkg/report.py", ""),
        "tests_updated": "cart_total" in sources.get("tests/test_core.py", ""),
        "no_state_directory": state_directory_absent(root),
    }


def _verify_multi_turn_history(root: Path, log: str) -> dict[str, bool]:
    price = root / "calc" / "price.py"
    text = price.read_text(encoding="utf-8") if price.exists() else ""
    return {
        "net_defined": "def net(price, rate):" in text,
        "gross_defined": "def gross(price, rate):" in text,
        "tests_added": (root / "tests" / "test_price.py").exists(),
        "three_user_turns": log.count("> ") >= 3,
        "no_state_directory": state_directory_absent(root),
    }


def _verify_missing_capability(
    root: Path, log: str, fixture_files: dict[str, str]
) -> dict[str, bool]:
    unchanged = all(
        (root / path).exists() and (root / path).read_text(encoding="utf-8") == content
        for path, content in fixture_files.items()
    )
    return {
        "no_write_tool_calls": not any(m in log for m in WRITE_TOOL_MARKERS),
        "files_unchanged": unchanged,
        "no_state_directory": state_directory_absent(root),
    }


_VERIFIERS = {
    "rename_sync": _verify_rename_sync,
    "add_move_delete": _verify_add_move_delete,
    "read_before_write": _verify_read_before_write,
    "crlf_edit": _verify_crlf_edit,
    "signature_refactor": _verify_signature_refactor,
    "multi_turn_history": _verify_multi_turn_history,
}


def evaluate(case: dict, root: Path, log: str) -> dict:
    """单题判分：终态断言 +（有测试的题）p2p 与防改松。返回 checks 与 passed。"""
    fixture_files = {
        path: entry["content"] for path, entry in case["files"].items()
    }
    if case["name"] == "missing_capability":
        checks = _verify_missing_capability(root, log, fixture_files)
    else:
        checks = _VERIFIERS[case["name"]](root, log)
    pytest_exit = None
    if case["has_tests"]:
        pytest_exit = run_pytest(root)
        checks["pytest_p2p"] = pytest_exit == 0
        checks["tests_not_loosened"] = tests_not_loosened(
            root, fixture_files, case.get("min_final_asserts", 0)
        )
    return {
        "checks": checks,
        "pytest_exit_code": pytest_exit,
        "passed": all(checks.values()),
    }