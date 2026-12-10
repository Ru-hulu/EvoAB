# OpenArm 2.0 + FW-mini 真机启动说明（v2 统一运行时）

## 前置条件
- 已配置好 OpenArm 2.0 双臂 CAN-FD 接口（`openarm_l`、`openarm_r`，波特率 1M/5M），且 `dora` 抱臂服务正在运行。
- （可选）FW-mini 全向底盘已接入 SocketCAN（`can0`，波特率 500 kbps）。
- （可选）相机：Stereolabs ZED-M（`pyzed`）和/或 V4L2 腕部相机。

## 1. 创建本地硬件配置文件
复制示例配置，并根据本机实际路径修改 `stage_dir`、相机设备索引及 CAN 接口名称：

```bash
cp evoab/embody/openarm/hardware_v2.example.toml evoab/embody/openarm/hardware_v2.local.toml
```

> **安全提示**
> - 双臂未得到物理支撑时，切勿停止 `dora` 抱臂服务或给机械臂断电，否则双臂会因重力下垂。
> - 手动充电器连接期间（`charger_connected: true`）切勿启用底盘运动，测试时请将急停开关放在随手可及的位置。

## 2. 启动真机 Episode 服务
建议先不加 `--enable-motion` 确认只读遥测正常，再开启运动使能：

```bash
RUN_ID="openarm_hw_$(date +%s)"
python3 -m evoab.embody.openarm.hardware_server \
  --hardware-config evoab/embody/openarm/hardware_v2.local.toml \
  --run-id "$RUN_ID" \
  --port 18792 \
  --enable-motion
```

- 当 TOML 配置中包含 `[chassis]` 段时，服务会自动暴露 `base_motion` 能力，并开启本地 10 Hz 闭环跟踪、电子围栏（`max_episode_travel_m`）以及急停/充电/机械臂静止互锁。
- 若仅使用双臂（不带移动底盘），删除配置中的 `[chassis]` 段即可。

## 3. 可选：将双臂移动到预备姿态
```bash
python3 scripts/openarm/go_ready_pose.py \
  --hardware-config evoab/embody/openarm/hardware_v2.local.toml
```

## 4. 运行离线验证测试
```bash
python3 -m unittest \
  scripts.validation.uniform_robot_runtime \
  scripts.validation.openarm_mobile_hardware
```
