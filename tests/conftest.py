"""
pytest配置文件
设置模块导入路径
"""

import os
import sys

# 将src目录添加到Python路径
src_path = os.path.join(os.path.dirname(__file__), '..', 'src')
if src_path not in sys.path:
    sys.path.insert(0, src_path)