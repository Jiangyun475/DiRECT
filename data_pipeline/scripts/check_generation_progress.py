#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
监控数据生成进度
"""

import json
import time
from pathlib import Path
from collections import defaultdict

def check_progress(config_name):
    """检查单个配置的进度"""
    output_dir = Path(f"outputs/datasets_classification_test_{config_name}")
    summary_file = output_dir / "summary.json"

    if not summary_file.exists():
        return {"total": 46, "completed": 0, "cells": {}}

    with open(summary_file, 'r') as f:
        data = json.load(f)

    completed = len(data.get('results', {}))
    cells = data.get('results', {})

    return {"total": 46, "completed": completed, "cells": cells}

def main():
    print("="*80)
    print("数据生成进度监控")
    print("="*80)

    configs = ['recommended', 'aggressive']

    while True:
        print("\n" + "="*80)
        print(f"当前时间: {time.strftime('%H:%M:%S')}")
        print("="*80)

        all_done = True

        for config in configs:
            progress = check_progress(config)

            print(f"\n{config.upper()} 配置:")
            print(f"  进度: {progress['completed']}/46 ({progress['completed']/46*100:.1f}%)")

            if progress['completed'] > 0:
                cells_data = list(progress['cells'].items())
                cells_data.sort(key=lambda x: x[1].get('final_samples', 0), reverse=True)

                total_samples = sum(c.get('final_samples', 0) for _, c in cells_data)

                print(f"  总样本数: {total_samples:,}")
                print(f"  平均样本: {total_samples // progress['completed']:,}")

                if progress['completed'] < 5:
                    print(f"  已完成: {', '.join([c for c, _ in cells_data])}")
                else:
                    print(f"  最新完成: {cells_data[-1][0]}")

            if progress['completed'] < 46:
                all_done = False

        if all_done:
            print("\n" + "="*80)
            print("✅ 所有配置生成完成！")
            print("="*80)
            break

        print("\n等待30秒...")
        time.sleep(30)

if __name__ == "__main__":
    main()
