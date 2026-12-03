# 板端依赖

实测环境为 ROCK 5T（Rockchip RK3588、ARM64），Debian 12，GCC 12、CMake 3.25、OpenCV 4.6、GStreamer 1.22、RKNN Runtime 2.3.0。

## 系统软件包

在 Debian 系统板端安装编译工具、OpenCV 开发库及相机管线插件：

```bash
sudo apt update
sudo apt install build-essential cmake libopencv-dev pkg-config \
  gstreamer1.0-tools gstreamer1.0-plugins-base gstreamer1.0-plugins-good
```

编译器需要支持 C++17，CMake 最低要求 3.16。OpenCV 需要 `core`、`imgproc`、`imgcodecs`、`videoio` 和 `highgui`，相机模式还需要 OpenCV 本身是带 GStreamer 后端的构建。只安装 GStreamer 插件不会给已经编译好的 OpenCV 增加后端。

## Rockchip RKNN

还需要与板端 NPU 驱动兼容的 ARM64 RKNN Runtime，以及编译用的头文件。实测板子的镜像通过 `rknpu2-rk3588` 提供以下文件，这个包并非通用 Debian 软件包。

| 依赖 | 实测板端位置 |
| --- | --- |
| RKNN C API 头文件 | `/usr/include/rknn_api.h` |
| ARM64 Runtime 链接库 | `/usr/lib/aarch64-linux-gnu/librknnrt.so` |

如果镜像没预装，使用板卡镜像或配套 SDK 提供的头文件和 Runtime，不要用 x86 版本。若头文件和库不在默认目录，配置 CMake 时显式指定：

```bash
cmake -S C -B build -DCMAKE_BUILD_TYPE=Release \
  -DRKNN_INCLUDE=/path/to/include \
  -DRKNN_RUNTIME=/path/to/librknnrt.so
```

运行时动态加载器也需要能找到 `librknnrt.so`。板端已有兼容 Runtime 时，不需要安装 RKNN Toolkit2、RKNNLite 或 Python。Toolkit2 用于制作模型，不是本项目的运行依赖。

## 摄像头与检查命令

相机模式使用可访问的 V4L2 设备，要求设备支持请求的 NV12 分辨率。默认 `/dev/video22` 是实测板子的设备编号，其他板子请按实际情况修改。静态图片模式不依赖摄像头。

```bash
pkg-config --modversion opencv4
opencv_version --verbose | grep -i GStreamer
gst-inspect-1.0 v4l2src
ls -l /dev/video*
ldconfig -p | grep librknnrt
```

SSH 没有图形会话时使用 `--headless`。如果提示摄像头打不开，先检查设备编号、设备权限、请求的 NV12 尺寸以及是否已有程序占用该设备。
