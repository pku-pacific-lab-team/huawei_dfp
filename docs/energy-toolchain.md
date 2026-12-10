# 动态能耗系数与工具链

片内动态能量为每项动作计数乘对应的单位能量，再对执行实例求和。INT8 数字 PE 的计费包含乘法、INT32 累加与内部寄存器访问。CIM 阵列 MAC 使用独立来源，按 SRAM 工艺缩放。HBM 读写沿用来源工况。TSP 系列链路按帧字节跳数计费，Ascend 和 TPU 按有效负载字节跳数计费。不同组件的计费边界、动作与出处见[系数来源](energy-sources.md)。

## 复核发布系数

在工程根目录运行以下命令。工具读取冻结的估算器导出和逐项换算记录，逐项验证来源引用、缩放倍率和目标值，再按动作、属性、单位和架构写出四份运行时系数。注册表中仅使用动作定义，系数值从离线数据重算。常规报告复现直接使用 configs/energy/profiles。

```powershell
python tools/energy/generate_profiles.py --output-dir results/energy/profiles
```

## 验证外部估算器

下列命令适用于安装了 Python 3.12、Git、GNU Make、tar 和 g++ 的 Linux 开发环境。冒烟工具从本地源码库中导出 source-estimates.json 指定的四个 Git 修订，在临时目录编译 CACTI，用 Accelergy、Aladdin 与 CACTI 插件计算小型能量参考表，并核对插件输出。传给 --sources 的目录应包含以下四个仓库。估算日志和 ERT 写入 --output。

```sh
python -m pip install -r tools/energy/toolchain-requirements.txt
mkdir -p estimator-src
for tool in accelergy accelergy-aladdin-plug-in accelergy-cacti-plug-in cacti; do
    git clone "https://github.com/Accelergy-Project/$tool.git" "estimator-src/$tool"
done
python tools/energy/smoke.py --sources estimator-src --output results/energy/toolchain
```
