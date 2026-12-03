# RK3588 目标检测 + 语义分割并行

在 ROCK 5T 上用同一帧相机画面并行运行 YOLO11n 目标检测和 PP-LiteSeg 语义分割。程序用 C++17 编写，板端运行不需要 Python。

## 项目结构

```text
rknn_parallel/
├── C/
│   ├── CMakeLists.txt
│   └── main.cpp
├── models/
│   ├── yolo11n_640_rkopt_int8.rknn
│   └── pp_liteseg_cityscapes_rk3588_tk230_int8.rknn
├── DEPENDENCIES.md
├── MODEL_COMPARISON.md
└── README.md
```

## 运行流程

| 支路 | CPU 预处理 | NPU 推理 | CPU 后处理 |
| --- | --- | --- | --- |
| YOLO11n 检测 | 640×640 Letterbox，RGB uint8 | Core 0，INT8，9 个输出 | DFL、坐标还原、按类别 NMS |
| PP-LiteSeg 语义分割 | 直接缩放到 512×512，RGB uint8 | Core 1，INT8，19 类语义得分 | ArgMax 得到逐像素类别 ID |

摄像头线程只保留最新帧。主线程每轮只取一次原图，把相同的帧和帧号交给两个推理线程。两路独立完成预处理、推理和后处理。汇合时确认帧号一致，再把着色后的语义图用最近邻放大到原图尺寸，先叠语义颜色，后画检测框，最后显示一次。处理期间采集线程继续更新，来不及处理的旧帧不排队。

默认语义支路直接用 RKNN 返回的 INT8 张量做 ArgMax。使用 `--float-seg` 会改为取回反量化后的浮点张量，模型仍以 INT8 在 NPU 上执行。

## 编译和运行

实测环境为 ROCK 5T（RK3588 / ARM64）、Debian 12、OpenCV 4.6 和 RKNN Runtime 2.3.0。安装与检查方法见 [DEPENDENCIES.md](DEPENDENCIES.md)。

在板端进入仓库根目录，执行：

```bash
cmake -S C -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j4
cp build/parallel_vision C/
```

把可执行文件放到 `C/` 后，程序会从可执行文件所在目录的上一级查找 `models/`。也可以用 `--det-model` 和 `--seg-model` 显式指定路径。

在板子的桌面终端运行，默认摄像头为 `/dev/video22`，采集分辨率为 1920×1080：

```bash
./C/parallel_vision
```

按 `q`、`Esc` 或 Ctrl+C 退出。通过 SSH 无窗口跑 300 帧：

```bash
./C/parallel_vision --headless --frames 300 --device /dev/video22
```

不接摄像头时，可以用静态图片验证模型，并保存最后一张融合图：

```bash
./C/parallel_vision --headless --image /path/to/test.jpg --frames 1 --output overlay.png
```

## 性能参考

检测量化前后的 COCO AP，以及语义分割精度的验证范围，见 [模型与量化精度对比](MODEL_COMPARISON.md)。

ROCK 5T 上用当前模型做了 300 帧 1080p 摄像头无窗口测试。两路处理完成平均 49.04 ms，融合绘图平均 12.09 ms，完整计算平均 61.12 ms、P95 为 61.28 ms，约 16.36 FPS。该测试包含绘图，不包含窗口刷新、视频编码或写盘。实际耗时会随画面和板端负载变化。

`det_rknn` 和 `seg_rknn` 包含设置输入、执行和取回输出，不应当作纯 NPU 算子耗时。`dropped` 是最新帧槽位覆盖的旧帧数，不是模型推理失败数。
