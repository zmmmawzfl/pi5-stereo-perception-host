PY ?= python3
CALIB ?= runs/demo/calib/stereo_calib.npz
CALIB_ROOT ?= data/recordings/calib_board
BASE_IMAGE ?= python:3.12-slim
PIP_INDEX_URL ?=

.PHONY: help test deps demo calib check-calib synth-calib check-docs budget checker clean docker-cpu docker-ros2 nav2-start nav2-stop

help:
	@echo "make deps   按平台选 requirements 并安装（Linux CPU / NVIDIA / macOS）"
	@echo "make test   运行全部 PC 测试（tests/ 下所有用例；少量按环境/依赖跳过）"
	@echo "make demo   合成场景端到端 demo + 压缩量化"
	@echo "make calib  生成合成标定文件"
	@echo "make synth-calib 生成合成标定板图（带真值）再标定回去，验证标定链路（x86 上跑；Pi 的 SB 检测器会卡住）"
	@echo "make check-calib 体检标定采集（CALIB_ROOT=... 指已录制目录；默认 data/recordings/calib_board 需先 capture_calib）"
	@echo "make check-docs 体检文档：md 里引用的文件/python -m 模块/make 目标是否存在"
	@echo "make budget 640x480@30fps 链路预算"
	@echo "make checker 生成 A3 棋盘格 PDF 到 artifacts/calibration"
	@echo "make docker-cpu  构建纯 CPU 容器（任意 Docker 主机，跨架构一次构建）"
	@echo "make docker-ros2 构建 ROS 2 Humble 容器（x86 上已验证）"
	@echo "make nav2-start  一键启动 Mac 侧 Nav2 浏览器演示（tools/start_nav2_demo.sh）"
	@echo "make nav2-stop   停止 Mac 侧 Nav2 演示进程（tools/stop_nav2_demo.sh）"

deps:
	@case "$$(uname -s)" in \
	  Darwin) req=requirements-macos.txt ;; \
	  Linux)  if command -v nvidia-smi >/dev/null 2>&1; then req=requirements-pc.txt; else req=requirements-linux-cpu.txt; fi ;; \
	  *)      echo "unsupported platform"; exit 1 ;; \
	esac; \
	echo "[deps] pip install -r $$req"; \
	$(PY) -m pip install -r $$req; \
	$(PY) -c "import cv2; assert hasattr(cv2,'ximgproc'), 'need opencv-contrib'; print('[deps] cv2', cv2.__version__)" || \
	  echo "[deps] 警告: OpenCV 缺 ximgproc，请覆盖安装 opencv-contrib-python（见 docs/SETUP.md）"

test:
	$(PY) -m unittest discover -s tests -t . -v

demo:
	$(PY) -m tools.run_demo --out runs/demo --frames 8 --compression

calib:
	$(PY) -m pc.calib.cli synthetic --out $(CALIB) --views 15

check-calib:
	@test -f "$(CALIB_ROOT)/pairs.jsonl" || { \
	  echo "缺少录制索引 $(CALIB_ROOT)/pairs.jsonl：先用 pi.tools.capture_calib 录制（见 docs/runbook.md），或指定 CALIB_ROOT=<已有录制目录>" >&2; \
	  exit 2; \
	}
	$(PY) -m tools.check_calib --root $(CALIB_ROOT) \
	  --out runs/calib_check.json --montage runs/calib_coverage.png

synth-calib:
	$(PY) -m tools.synth_calib_views --out runs/synth_calib/views --views 20
	$(PY) -m pc.calib.cli calibrate --left runs/synth_calib/views/left \
	  --right runs/synth_calib/views/right --pattern 9x6 --square-mm 30 \
	  --min-views 15 --out runs/synth_calib/calib.npz

budget:
	$(PY) -m tools.transport_budget --width 640 --height 480 --fps 30

check-docs:
	$(PY) -m tools.check_docs

nav2-start:
	bash tools/start_nav2_demo.sh

nav2-stop:
	bash tools/stop_nav2_demo.sh

checker:
	$(PY) -m tools.make_checkerboard --pattern 9x6 --square-mm 30 --page a3 --out artifacts/calibration/board_9x6_30mm_a3

docker-cpu:
	docker build -f docker/Dockerfile.cpu -t stereo-depth-cpu:latest \
	  --build-arg BASE_IMAGE=$(BASE_IMAGE) --build-arg PIP_INDEX_URL=$(PIP_INDEX_URL) .
	@echo "运行示例：docker run --rm --network host -v \"\$$PWD/data:/data:ro\" -v \"\$$PWD/runs:/out\" stereo-depth-cpu:latest"

docker-ros2:
	DOCKER_BUILDKIT=0 docker build --network=host -f docker/Dockerfile.ros2 -t stereo-depth-ros2:humble .

clean:
	rm -rf runs/replay runs/live runs/compression runs/demo runs/synth_calib \
	  runs/calib_check.json runs/calib_coverage.png runs/day1_raw.json
