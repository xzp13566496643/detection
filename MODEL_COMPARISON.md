# 模型与量化精度对比

这个并行项目包含两种不同的任务。YOLO11n 输出检测框，用 COCO bbox AP 评估。PP-LiteSeg 输出逐像素类别图，用 mIoU 评估。两者的分数不能直接比较。

## YOLO11n 目标检测

项目使用 `models/yolo11n_640_rkopt_int8.rknn`，输入 640×640，输出 COCO 80 类检测结果。仓库模型的 SHA-256 已核对，与 ROCK 5T 上用于部署的模型一致。

此前在 COCO val2017 全部 5000 张上评过原始 ONNX、Rockchip 优化 ONNX 和板端 RKNN。以下均为 bbox 指标。

| 版本 | AP50–95 | AP50 | AP75 | 数据来源 |
| --- | ---: | ---: | ---: | --- |
| YOLO11n 官方预训练模型，640 | 39.50% | — | — | Ultralytics 公布值 |
| 本项目原始 ONNX FP32 | 38.718% | 54.226% | — | 本机实测 |
| Rockchip 九输出 ONNX FP32 | 38.718% | 54.226% | — | 本机实测 |
| Rockchip 九输出 RKNN FP16 | 38.698% | 54.186% | 42.130% | ROCK 5T 实测 |
| **Rockchip 九输出 RKNN INT8（当前部署）** | **38.114%** | **53.491%** | **41.434%** | ROCK 5T 实测 |

两版 ONNX 用相同预处理和后处理评测。项目评测置信度为 `0.001`、NMS IoU 为 `0.7`，板端评测每图最多保留 `300` 个检测框。实时入口默认置信度为 `0.25`、NMS IoU 为 `0.6`，这张表不是用实时画面或实时阈值得到的。

- **INT8 对比同部署方案的 RKNN FP16**，AP50–95 下降 **0.584 个百分点**，AP50 下降 **0.695 个百分点**。这是更适合衡量量化前后差异的对照。
- **INT8 对比本项目原始 ONNX FP32**，AP50–95 下降 **0.604 个百分点**，AP50 下降 **0.735 个百分点**。这个差值涵盖从 ONNX 到板端 RKNN 的部署变化。
- **INT8 对比官方公布的 39.50%**，低约 **1.39 个百分点**。官方值与项目实测的评测实现不保证完全一致，不能把差值全部归因于量化。

项目数据来自此前的 `onnx_coco_val2017/report.json` 和 `board_coco/` 下的 FP16、INT8 评测报告。官方参考见 [Ultralytics YOLO11 检测模型表](https://docs.ultralytics.com/models/yolo11/#performance-metrics)。

## PP-LiteSeg 语义分割

### 512×512 实测

FP32 ONNX 与官方 PP-LiteSeg-T（STDC1）权重同源。FP16 和 INT8 均由该 ONNX 使用 RKNN Toolkit2 2.3.0 转换，其中 INT8 使用 64 张 Cityscapes **训练集**图像校准。项目默认部署 `models/pp_liteseg_cityscapes_rk3588_tk230_int8.rknn`。

三组都在 **Cityscapes val 全部 500 张**上评测。原图直接缩放到 `512×512`，采用相同的 Rockchip 归一化参数，先对 19 类得分做 ArgMax，再用最近邻把类别图恢复到 `2048×1024`，忽略标签 `255`。

| 模型 | 运行环境 | 19 类 mIoU | 像素准确率 |
| --- | --- | ---: | ---: |
| FP32 ONNX | 本机 ONNX Runtime CPU | 52.161% | 90.674% |
| FP16 RKNN（Toolkit2 2.3.0） | ROCK 5T，C++，NPU Core 1 | 52.206% | 90.660% |
| **INT8 RKNN（Toolkit2 2.3.0，当前部署）** | ROCK 5T，C++，NPU Core 1 | **48.854%** | **89.608%** |

FP16 比 FP32 高 **0.045 个百分点**，结果基本一致。INT8 比 FP32 低 **3.307 个百分点**，比 FP16 低 **3.352 个百分点**。
