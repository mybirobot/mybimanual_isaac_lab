# Mybimanual Isaac Lab

[![Isaac Sim](https://img.shields.io/badge/IsaacSim-6.2.0-silver.svg)](https://docs.isaacsim.omniverse.nvidia.com/6.2.0/index.html)
[![Isaac Lab](https://img.shields.io/badge/IsaacLab-3.0.0-silver)](https://isaac-sim.github.io/IsaacLab/v3.0.0/)
[![Python](https://img.shields.io/badge/python-3.12-blue.svg)](https://docs.python.org/3.12/)
[![License](https://img.shields.io/badge/license-Apache2.0-yellow.svg)](LICENSE.txt)

Các task thao tác trên Isaac Lab cho robot hai tay `mybimanual`: mỗi tay 7 khớp và một gripper kẹp song song. Train bằng RSL-RL (PPO).

## Nội dung

| Task | ID | Thư mục log | Số vòng train mặc định |
| --- | --- | --- | --- |
| Reach hai tay | `Isaac-Reach-Mybimanual-v0` | `mybimanual_reach` | 1500 |
| Mở ngăn kéo | `Isaac-Open-Drawer-Mybimanual-v0` | `mybimanual_open_drawer` | 400 |
| Gắp cube | `Isaac-Lift-Cube-Mybimanual-v0` | `mybimanual_lift` | 2000 |
| Nâng khay bằng hai tay | `Isaac-Lift-Tray-Mybimanual-v0` | `mybimanual_tray_lift` | 2200 |
| Chuyền bóng từ tay trái sang tay phải | `Isaac-Handover-Ball-Mybimanual-v0` | `mybimanual_handover` | 2500 |
| Nhặt cube đặt vào hộp | `Isaac-Place-Cube-Box-Mybimanual-v0` | `mybimanual_place_box` | 3000 |

| Đường dẫn | Nội dung |
| --- | --- |
| [manipulation/](src/mybimanual_isaac_lab/tasks/manager_based/manipulation/) | Mã nguồn các task: `reach`, `cabinet`, `lift`, `lift_tray`, `handover`, `place` |
| `manipulation/<task>/config/mybimanual/` | Cấu hình môi trường và PPO của từng task |
| [assets/mybimanual.py](src/mybimanual_isaac_lab/tasks/manager_based/manipulation/assets/mybimanual.py) | Thông số robot: gain, giới hạn lực, tư thế đầu |
| [assets/Mybimanual/](src/mybimanual_isaac_lab/tasks/manager_based/manipulation/assets/Mybimanual/) | URDF, mesh và USD của robot |
| [scripts/build_usd.py](scripts/build_usd.py) | Dựng lại USD sau khi sửa URDF hoặc mesh: `python scripts/build_usd.py` |

## Cài đặt

Yêu cầu: Linux, GPU NVIDIA, Python 3.12, [uv](https://docs.astral.sh/uv/).

Cài Isaac Lab 3.0.0 và Isaac Sim 6.2 (bỏ qua nếu đã có):

```bash
git clone --depth 1 --branch v3.0.0 https://github.com/isaac-sim/IsaacLab.git ../IsaacLab
(cd ../IsaacLab && uv sync --frozen --python 3.12 --extra isaacsim)
source ../IsaacLab/.venv/bin/activate
```

Cài repo này:

```bash
uv pip install -e .
isaaclab list_envs --keyword Mybimanual
```

## Train

```bash
isaaclab train --rl_library rsl_rl --task Isaac-Lift-Cube-Mybimanual-v0 --num_envs 4096 physics=newton_mjwarp
```

- Đổi task: thay `--task` bằng ID trong bảng trên.
- Train tiếp: thêm `--checkpoint <đường dẫn tuyệt đối tới model_*.pt>`.
- Kết quả: `logs/rsl_rl/<thư mục log>/<ngày_giờ>/`, checkpoint lưu mỗi 50 vòng.

## Play

```bash
isaaclab play --rl_library rsl_rl --task Isaac-Lift-Cube-Mybimanual-v0 --num_envs 1 \
  --viz newton physics=newton_mjwarp \
  --checkpoint $PWD/logs/rsl_rl/mybimanual_lift/<ngày_giờ>/model_<vòng>.pt
```

- Checkpoint không kèm theo repo.
- Quay video: cài `uv pip install "moviepy>=1.0.3,<2"`, thêm `--video --video_length 300`. Video nằm trong `videos/play/` cạnh checkpoint.
- Policy được xuất ra `exported/policy.onnx` và `exported/policy.pt` cạnh checkpoint.

## Nguồn gốc

- [OpenArm Isaac Lab](https://github.com/enactic/openarm_isaac_lab) 0.2.0 của Enactic, Inc. (Apache-2.0): bản gốc của repo này.
- [ur7e-pick-place](https://github.com/mgvillafane/ur7e-pick-place) (BSD-3-Clause): reward của task nhặt cube đặt vào hộp.
- [Isaac Lab](https://github.com/isaac-sim/IsaacLab) (BSD-3-Clause): framework mô phỏng và train.

Repo này không phải sản phẩm chính thức của Enactic. Các thay đổi so với bản gốc ghi trong [NOTICE](NOTICE), thông tin trích dẫn trong [CITATION.cff](CITATION.cff).

Giấy phép: [Apache License 2.0](LICENSE.txt).
