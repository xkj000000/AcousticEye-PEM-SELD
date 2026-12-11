# -*- coding: utf-8 -*-
"""
build_wrapper.py — 命令行构建 AcousticEye 工程的包装脚本

背景：Windows 系统级环境变量 MSYSTEM=MINGW64 会让 idf.py 在 Git Bash
里打印警告后直接退出（不执行 main()），且该变量无法通过 `env -u` 去除。
本脚本在子进程环境中删除 MSYSTEM 后调用 idf.py。

用法（在项目根目录执行）：
    python tools/build_wrapper.py build
    python tools/build_wrapper.py --jobs 2 build
    python tools/build_wrapper.py flash monitor
    python tools/build_wrapper.py fullclean
"""

import os
import argparse
import subprocess
import sys

# Resolve the Desktop compatibility junction to the actual D: workspace.
ROOT = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))

IDF_PATH = os.environ.get("IDF_PATH") or r"D:/esp/v5.5.4/esp-idf"
IDF_TOOLS_PATH = os.environ.get("IDF_TOOLS_PATH") or r"D:/esp/.espressif"
IDF_ENV = os.environ.get("IDF_PYTHON_ENV_PATH") or os.path.join(
    IDF_TOOLS_PATH, "python_env", "idf5.5_py3.14_env")
IDF_PYTHON = os.path.join(IDF_ENV, "Scripts", "python.exe")


def tool_bin_dirs():
    """收集 IDF 工具链 bin 目录（取每个工具最新版本），加入 PATH。

    idf.py 要求 cmake/ninja/xtensa-esp-elf 等工具在 PATH 上，
    VSCode 扩展构建时会自动注入，命令行构建需在这里手动补齐。
    """
    dirs = []
    for tool, subdirs in (
        ("cmake", ("bin",)),
        ("ninja", ("",)),
        ("xtensa-esp-elf", ("xtensa-esp-elf/bin",)),
        ("riscv32-esp-elf", ("riscv32-esp-elf/bin",)),
        ("esp32ulp-elf", ("esp32ulp-elf/bin",)),
        ("dfu-util", ("",)),
        ("openocd-esp32", ("openocd-esp32/bin",)),
        ("ccache", ("",)),
    ):
        base = os.path.join(IDF_TOOLS_PATH, "tools", tool)
        if not os.path.isdir(base):
            continue
        versions = sorted(
            (d for d in os.listdir(base) if os.path.isdir(os.path.join(base, d))),
            reverse=True,
        )
        if not versions:
            continue
        root = os.path.join(base, versions[0])
        for sub in subdirs:
            p = os.path.join(root, sub)
            if os.path.isdir(p):
                dirs.append(p)
    return dirs


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--jobs", type=int, default=2)
    options, idf_args = parser.parse_known_args()
    if options.jobs < 1:
        parser.error("--jobs must be positive")
    if not os.path.isfile(IDF_PYTHON):
        parser.error(f"ESP-IDF Python environment not found: {IDF_PYTHON}")
    env = dict(os.environ)
    env.pop("MSYSTEM", None)  # 去掉导致 idf.py 提前退出的 MINGW64
    # Some terminal/agent environments omit this Windows variable. ESP-IDF's
    # platform detection otherwise produces unsupported "Windows-" on this PC.
    if os.name == "nt" and not env.get("PROCESSOR_ARCHITECTURE"):
        env["PROCESSOR_ARCHITECTURE"] = "AMD64"
    env["IDF_PATH"] = IDF_PATH
    env["IDF_TOOLS_PATH"] = IDF_TOOLS_PATH
    env["IDF_PYTHON_ENV_PATH"] = IDF_ENV
    env["ESP_ROM_ELF_DIR"] = os.path.join(IDF_TOOLS_PATH, "tools", "esp-rom-elfs", "20241011")
    # idf.py 要求 cmake/ninja/xtensa-esp-elf 等工具在 PATH 上
    env["PATH"] = os.pathsep.join(tool_bin_dirs() + [env.get("PATH", "")])

    # Limit compiler processes even though idf.py invokes Ninja without -j.
    # CMake initializes the targets' Ninja job pool from these cache entries.
    cmd = [IDF_PYTHON, os.path.join(IDF_PATH, "tools", "idf.py"),
           "-D", "CMAKE_JOB_POOLS=acousticeye_compile=%d" % options.jobs,
           "-D", "CMAKE_JOB_POOL_COMPILE=acousticeye_compile"] + idf_args

    print("$ " + " ".join(cmd), flush=True)
    return subprocess.call(cmd, cwd=ROOT, env=env)


if __name__ == "__main__":
    sys.exit(main())
