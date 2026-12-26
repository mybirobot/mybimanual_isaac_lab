# mybimanual_isaac_lab

[![Isaac Sim](https://img.shields.io/badge/IsaacSim-6.2.0-silver.svg)](https://docs.isaacsim.omniverse.nvidia.com/6.2.0/index.html)
[![Isaac Lab](https://img.shields.io/badge/IsaacLab-3.0.0-silver)](https://isaac-sim.github.io/IsaacLab/v3.0.0/)
[![Python](https://img.shields.io/badge/python-3.12-blue.svg)](https://docs.python.org/3.12/)
[![License](https://img.shields.io/badge/license-Apache2.0-yellow.svg)](LICENSE.txt)

Bộ task học tăng cường cho robot hai tay **MYBIMANUAL**, xây dựng trên
[Isaac Lab](https://isaac-sim.github.io/IsaacLab/) và dùng PPO (RSL-RL) để
train các policy thao tác. Mỗi tay của robot có 7 khớp và một gripper kẹp
song song.

> **Phạm vi:** thao tác trên bàn và mở ngăn kéo trong mô phỏng. Policy đọc
> trạng thái khớp và vị trí vật thể từ mô phỏng, không dùng camera.
> Repo không kèm policy đã train; bạn tự train rồi xuất ra
> TorchScript / ONNX.

## Highlights

- **Sáu task thao tác.** Reach hai tay, mở ngăn kéo, gắp cube, nâng khay
  bằng hai tay, chuyền bóng giữa hai tay và nhặt cube đặt vào hộp.
- **Xuất policy tự động.** Mỗi lần `play` ghi TorchScript (`policy.pt`) và
  ONNX (`policy.onnx`) vào thư mục `exported/` cạnh checkpoint.
- **Dựng USD từ URDF bằng một lệnh.** [scripts/build_usd.py](scripts/build_usd.py)
  không cần Isaac Sim hay GPU.

Phát triển từ [OpenArm Isaac Lab](https://github.com/enactic/openarm_isaac_lab)
0.2.0 của Enactic, Inc. (Apache-2.0). Robot, cấu hình và task của OpenArm
đã được thay bằng của MYBIMANUAL; các thay đổi ghi trong [NOTICE](NOTICE).

## Model lineup

| | Model | Mô tả | DoF | Định dạng |
|:---:|---|---|:---:|---|
| <img src="doc/mybimanual.png" alt="MYBIMANUAL" width="320" /> | **MYBIMANUAL** | Robot hai tay, động cơ RobStride RS00 / RS02 / RS05, mỗi tay một gripper kẹp song song. | 14 khớp tay + 2 gripper | USD · URDF |

## Results in simulation

**Isaac Sim** (policy đã train, vật lý Newton, render RTX):

<p align="center">
  <img src="doc/gifs/sim_reach.gif" alt="Isaac Sim: reach hai tay" width="49%" />
  <img src="doc/gifs/sim_open_drawer.gif" alt="Isaac Sim: mở ngăn kéo" width="49%" />
  <img src="doc/gifs/sim_lift_cube.gif" alt="Isaac Sim: gắp cube" width="49%" />
  <img src="doc/gifs/sim_place_box.gif" alt="Isaac Sim: nhặt cube đặt vào hộp" width="49%" />
</p>

Hàng trên: reach hai tay, mở ngăn kéo. Hàng dưới: gắp cube, nhặt cube đặt
vào hộp. Trục màu là vị trí đích. Episode và chu kỳ đổi đích được rút ngắn
khi quay, tốc độ phát là tốc độ thật. Task nâng khay và chuyền bóng chưa có
policy đã train nên chưa có demo.

## Layout

```
src/mybimanual_isaac_lab/tasks/manager_based/manipulation/
├── assets/
│   ├── mybimanual.py               # gain, giới hạn lực, tư thế đầu
│   └── Mybimanual/                 # URDF, mesh, USD
├── reach/                          # reach hai tay
├── cabinet/                        # mở ngăn kéo
├── lift/                           # gắp cube
├── lift_tray/                      # nâng khay bằng hai tay
├── handover/                       # chuyền bóng
├── place/                          # nhặt cube đặt vào hộp
│   ├── config/mybimanual/          # cấu hình môi trường, PPO, đăng ký gym
│   └── mdp/                        # reward, observation, event
├── mybimanual_common.py            # bàn, gripper, cảm biến va chạm dùng chung
└── physics.py                      # cấu hình Newton và PhysX
scripts/build_usd.py                # dựng lại USD sau khi sửa URDF hoặc mesh
```

Các task khác có cấu trúc `config/` và `mdp/` như `place/`.

## Install

Yêu cầu:

- Linux, GPU NVIDIA
- **Isaac Sim 6.2** + **Isaac Lab 3.0.0**
- Python 3.12 và [uv](https://docs.astral.sh/uv/)

```bash
# 1. Clone repo
git clone https://github.com/long-vuhoang/mybimanual_isaac_lab.git
cd mybimanual_isaac_lab
# 2. Cài Isaac Lab và Isaac Sim (bỏ qua nếu đã có)
git clone --depth 1 --branch v3.0.0 https://github.com/isaac-sim/IsaacLab.git ../IsaacLab
(cd ../IsaacLab && uv sync --frozen --python 3.12 --extra isaacsim)
# 3. Cài repo này vào môi trường của Isaac Lab
source ../IsaacLab/.venv/bin/activate
uv pip install -e .
# 4. Kiểm tra các task đã đăng ký
isaaclab list_envs --keyword Mybimanual
```

## Tasks

| Task ID | Nội dung | Thư mục log | Số vòng train mặc định |
|---|---|---|:---:|
| `Isaac-Reach-Mybimanual-v0` | Reach hai tay | `mybimanual_reach` | 1500 |
| `Isaac-Open-Drawer-Mybimanual-v0` | Mở ngăn kéo | `mybimanual_open_drawer` | 400 |
| `Isaac-Lift-Cube-Mybimanual-v0` | Gắp cube | `mybimanual_lift` | 2000 |
| `Isaac-Lift-Tray-Mybimanual-v0` | Nâng khay bằng hai tay | `mybimanual_tray_lift` | 2200 |
| `Isaac-Handover-Ball-Mybimanual-v0` | Chuyền bóng từ tay trái sang tay phải | `mybimanual_handover` | 2500 |
| `Isaac-Place-Cube-Box-Mybimanual-v0` | Nhặt cube đặt vào hộp | `mybimanual_place_box` | 3000 |

## Train

Thay `--task` bằng một ID trong bảng [Tasks](#tasks).

```bash
isaaclab train --rl_library rsl_rl --task Isaac-Lift-Cube-Mybimanual-v0 --num_envs 4096 physics=newton_mjwarp
```

Để train tiếp, thêm `--checkpoint <đường dẫn tuyệt đối tới model_*.pt>`.

## Play

```bash
isaaclab play --rl_library rsl_rl --task Isaac-Lift-Cube-Mybimanual-v0 --num_envs 1 \
  --viz newton physics=newton_mjwarp \
  --checkpoint $PWD/logs/rsl_rl/mybimanual_lift/<ngày_giờ>/model_<vòng>.pt
```

Quay video bằng renderer của Isaac Sim như các demo ở trên:

```bash
uv pip install "moviepy>=1.0.3,<2"
isaaclab play --rl_library rsl_rl --task Isaac-Lift-Cube-Mybimanual-v0 --num_envs 1 \
  physics=newton_mjwarp --video --video_length 300 \
  --checkpoint $PWD/logs/rsl_rl/mybimanual_lift/<ngày_giờ>/model_<vòng>.pt
```

Kết quả train nằm trong `logs/rsl_rl/<thư mục log>/<ngày_giờ>/`, checkpoint
lưu mỗi 50 vòng. Video nằm trong `videos/play/` cạnh checkpoint. Thư mục
`logs/` không được đưa lên git.

## Scope

**Không kèm theo repo:**

- **Policy đã train** (`*.pt`, `*.onnx`). Bạn tự train.
- **Log train và TensorBoard.** `logs/` và `outputs/` nằm trong `.gitignore`.
- **Isaac Sim.** Bạn tự tải từ NVIDIA và chấp nhận EULA của NVIDIA trước
  khi dùng.
- **Driver GPU, CUDA và PyTorch.**

## Reference

- [Isaac Lab](https://github.com/isaac-sim/IsaacLab) (BSD-3-Clause):
  framework mô phỏng và train.
- [OpenArm Isaac Lab](https://github.com/enactic/openarm_isaac_lab)
  (Apache-2.0): bản gốc của repo này.
- [ur7e-pick-place](https://github.com/mgvillafane/ur7e-pick-place)
  (BSD-3-Clause): reward của task nhặt cube đặt vào hộp.
- [RSL-RL](https://github.com/leggedrobotics/rsl_rl): thuật toán PPO.

## License & attribution

Dự án dùng giấy phép **Apache License 2.0**, toàn văn trong
[LICENSE.txt](LICENSE.txt). Nguồn gốc và các thay đổi so với bản gốc ghi
trong [NOTICE](NOTICE). Repo này không phải sản phẩm chính thức của
Enactic, Inc.

## Cite & support

Nếu dùng repo này trong nghiên cứu hoặc sản phẩm, hãy trích dẫn OpenArm
Isaac Lab, dự án gốc của repo (xem thêm [CITATION.cff](CITATION.cff)):

```
@misc{openarm_isaac_lab,
  title  = {OpenArm Isaac Lab},
  author = {{Enactic, Inc.}},
  note   = {Version 0.2.0},
  howpublished = {\url{https://github.com/enactic/openarm_isaac_lab}}
}
```
