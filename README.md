# 3D 教学楼火灾疏散算法测试台（Fire Evacuation 3D Testbed）

基于真实 4 层教学楼 + 庭院 3D 地图（`assets/a1/`）构建的**纯净多智能体火灾疏散算法测试台**。仓库仅内置一个**奖励函数驱动寻路示例算法（`reward_driven`）**，提供统一的环境观测接口、并发冲突物理引擎、生理伤亡（FED）与分解奖励评测，以及支持参数实时编辑与 3D 观测视频导出的网页控制台。

> **🔌 接入其他算法请直接阅读：[`ALGORITHM_GUIDE.md`](ALGORITHM_GUIDE.md)**

---

## 一、仓库结构

```text
├── ALGORITHM_GUIDE.md             # 外部算法接入指南（接口定义、环境数据、3 套代码示例）
├── run_viewer.py                  # 一键启动交互式 3D 测试台网页与后端服务
├── run_simulation.py              # 命令行批量评测脚本（支持 --algo / --agents）
├── scenario.json                  # 默认出口、室外集合点、着火点与火烟参数
├── requirements.txt               # 极简依赖（仅 anvil-parser）
├── assets/a1/                     # 原始 4 层教学楼 3D 建筑地图数据
├── evacuation/
│   ├── world.py                   # 3D 可通行导航图与建筑语义解析（楼梯/门/净宽/燃料负载）
│   ├── hazard.py                  # 燃料相关 + 浮力驱动的 3D 火焰、热辐射与烟雾扩散模型
│   ├── sensors.py                 # 18 点位楼内温度传感器网络与 LLM 对齐温度特征向量输出
│   ├── closures.py                # 封路管理器（6 大楼梯间预设封锁 + 自定义封路 + 全员广播总线）
│   ├── commander.py               # LLM 引导员接口（OpenAI 兼容真实大模型 + 离线温度推理引导员）
│   ├── reward.py                  # AgentObservation 观测结构、FED 伤亡模型与分解奖励函数
│   ├── planner.py                 # 参考示例：奖励函数驱动前瞻时空 A* 寻路器（支持封路与局部视野）
│   ├── algorithms.py              # 可插拔算法注册表（默认仅注册 reward_driven 示例）
│   ├── custom_algorithms.py       # ★ 自定义算法接入文件（在此注册后前后端自动发现）
│   ├── crowd.py                   # 多线程并发群体疏散引擎（集成传感器、封路重规划与引导员广播）
│   └── server.py                  # 本地交互式 HTTP API 服务
└── visualizer/
    └── index.html                 # 交互式 3D 仿真控制台（调参、封路、LLM 引导员、3D 回放与录屏）
```

---

## 二、快速启动

```bash
pip install -r requirements.txt
python run_viewer.py
```

浏览器自动打开 `http://127.0.0.1:8765/visualizer/index.html`：
- **实时修改测试参数**：个体数量（1–60）、个体起点位置（支持坐标输入或地图点击吸附）、每个个体接入的算法、着火点位置/起火时刻、火源传播速度与烟雾强度。
- **3D 视图回放与视频导出**：支持方块 3D 观测视角、工程透视 3D、1F–4F 分层平面图切换，点击 **🎬 导出 3D 观测视频** 可直接录制并下载 720p/1080p `.webm` 视频。
- **命令行评测**：
  ```bash
  python run_simulation.py --algo reward_driven --agents 30
  ```

---

## 三、接入其他算法

打开 [`evacuation/custom_algorithms.py`](evacuation/custom_algorithms.py)，继承 `EvacuationAlgorithm` 并用 `@register_algorithm` 注册即可（详细字段、评测标准与启发式/反应式/RL 接入模板见 [`ALGORITHM_GUIDE.md`](ALGORITHM_GUIDE.md)）。
