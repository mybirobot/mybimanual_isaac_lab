# Mybimanual Isaac Lab

[![Isaac Sim](https://img.shields.io/badge/IsaacSim-6.2.0-silver.svg)](https://docs.isaacsim.omniverse.nvidia.com/6.2.0/index.html)
[![Isaac Lab](https://img.shields.io/badge/IsaacLab-3.0.0-silver)](https://isaac-sim.github.io/IsaacLab/v3.0.0/)
[![Python](https://img.shields.io/badge/python-3.12-blue.svg)](https://docs.python.org/3.12/)
[![License](https://img.shields.io/badge/license-Apache2.0-yellow.svg)](LICENSE.txt)

Bảy task thao tác trên Isaac Lab cho robot `mybimanual`: hai tay 7 khớp dùng động cơ RobStride, mỗi tay một gripper kẹp song song.

> **Nguồn gốc.** Repo này phát triển từ [OpenArm Isaac Lab](https://github.com/enactic/openarm_isaac_lab) 0.2.0 của **Enactic, Inc.** (Apache-2.0). Nếu dùng repo này, hãy [trích dẫn Enactic](#trích-dẫn). Đây không phải sản phẩm chính thức của Enactic.

[Trạng thái](#các-task-và-trạng-thái) · [Cài đặt](#cài-đặt) · [Train](#train) · [Xem policy](#xem-policy) · [Sửa robot](#sửa-robot) · [Quy ước](#quy-ước-của-robot) · [Giới hạn](#giới-hạn-đã-biết) · [Trích dẫn](#trích-dẫn)

## Các task và trạng thái

| Task | ID | Trạng thái |
| --- | --- | --- |
| Reach hai tay | `Isaac-Reach-Mybimanual-v0` | Đã train, đúng đích 99.9% |
| Mở ngăn kéo | `Isaac-Open-Drawer-Mybimanual-v0` | Đã train, thành công 128/128 |
| Gắp cube | `Isaac-Lift-Cube-Mybimanual-v0` | Đã train đủ 2000 vòng, 100% theo log train |
| Nâng khay bằng hai tay | `Isaac-Lift-Tray-Mybimanual-v0` | Chạy được, chưa train |
| Chuyền bóng từ tay trái sang tay phải | `Isaac-Handover-Ball-Mybimanual-v0` | Chạy được, chưa train |
| Nhặt cube đặt vào hộp | `Isaac-Place-Cube-Box-Mybimanual-v0` | Đã train, thành công 93% |
| Gấp đôi khăn bằng hai tay | `Isaac-Fold-Towel-Mybimanual-v0` | Chạy được, chưa train |

Kết quả đo trên Newton với policy không nhiễu, 128 episode nếu không ghi khác:

| Task | Số vòng đã train | Kết quả |
| --- | --- | --- |
| Reach | 700 / 1500 | Sai số trung bình 20 mm và 0.08 rad, không va chạm |
| Mở ngăn kéo | 150 / 400 | Ngăn kéo mở hết 40 cm trong mọi episode |
| Cube vào hộp | 700 / 3000 | 956/1024 cube nằm trong hộp và đã thả, đo trên 1024 episode |

- **Reach** tính là đúng khi cả hai TCP cùng lúc cách đích dưới 5 cm và 0.2 rad, đo ngay trước khi mục tiêu đổi (4 giây một lần).
- **Mở ngăn kéo** tính là thành công khi mở quá 30 cm.
- **Cube vào hộp** hỏng 68 lần, trong đó 50 lần vì tay chạm thân robot hoặc tay kia, thường là khâu `hip_yaw` chạm thân. Đặt xong mất khoảng 0.9 giây. Train đến vòng 999 lại kém hơn (87%), nên hãy so vài checkpoint thay vì lấy cái cuối.

Chỉ số `Metrics/success_rate` in ra khi train reach dễ hơn: nó tính cả episode chỉ chạm đích một lần, nên đạt 100% từ rất sớm. Hãy nhìn thêm `Metrics/left_ee_pose/position_error` và `Episode_Reward/success`.

## Cube vào hộp và gấp khăn

Reward của hai task này lấy từ các dự án đã train được trên Isaac Sim, không tự thiết kế:

| Phần | Nguồn | Kết quả của nguồn |
| --- | --- | --- |
| Cube: các bước tiếp cận, nhấc, mang, đặt, thả, lùi và trọng số | [ur7e-pick-place](https://github.com/mgvillafane/ur7e-pick-place), Isaac Lab 3.0, PPO | 320/320 chu kỳ |
| Cube: ngưỡng nhấc 1.6 cm, điều kiện "đang cầm", độ mượt, PPO | Task gắp cube của repo này, theo Isaac Lab | 100% trên chính robot này |
| Khăn: tiếp cận, nâng, PPO, vật liệu, solver | `Isaac-Lift-Cloth-Franka` của [Isaac Lab](https://github.com/isaac-sim/IsaacLab) | Task mẫu của NVIDIA, không kèm tỉ lệ thành công |
| Khăn: độ khớp khi gấp và tiêu chí thành công | [LeHome Challenge 2026](https://github.com/lehome-official/lehome-challenge), hàm reward và bộ chấm quần dài | Môi trường chính thức của cuộc thi |
| Khăn: thưởng theo tiến độ gấp | [lehome_solution](https://github.com/IliaLarchenko/lehome_solution) | Hạng 1/62 ở vòng mô phỏng |

**Chưa tìm thấy repo nào train gấp khăn bằng PPO từ đầu trên Isaac Lab.** Lời giải LeHome dùng mô hình thị giác-ngôn ngữ-hành động học từ thao tác mẫu rồi mới RL. Vì vậy reward khăn có nguồn, nhưng việc PPO học được từ đầu là điều phải tự kiểm chứng.

**Những chỗ khác bản gốc:**

- **Cube.** Đích là giữa hộp 20 × 20 cm, thành cao 4.5 cm, thay cho một điểm trên bàn. Tay gần cube hơn sẽ gắp.
- **Hai chỗ của ur7e-pick-place không dùng được cho robot này.** Với ngưỡng nhấc 4 cm, policy không bao giờ học khép gripper. Không có điều kiện "đang cầm", nó học cách ném cube về phía hộp, vì tay này nhanh hơn UR7e nhiều.
- **Công thức của LeHome có một lỗi.** Với hai cặp góc phải giữ căng, bản gốc thưởng nhiều hơn khi chúng *chụm lại*. Ở đây đã đảo lại cho đúng.
- **Phải mở cả hai gripper mới tính là gấp xong**, như điều kiện thả cube của ur7e-pick-place, vì bộ chấm của LeHome vẫn cho đạt khi tay còn đang giữ khăn trên không.
- **Bỏ phần thu hồi thưởng khi thất bại** của lehome_solution, vì nó cần cả episode mới tính được.

**Cảnh gấp khăn.** Khăn 20 × 28 cm nằm trên bệ cao 13 cm, mép gần nhô ra 3.5 cm, mỗi tay bắt đầu trước một góc với một ngón ở trên và một ngón ở dưới. Khăn trải phẳng trên bàn thì gripper này kẹp không chắc: thử 27 kiểu chỉ được 3, còn trên bệ được 16/16.

- Chỉ chạy trên Newton; bỏ tham số `physics=...` khi train và play.
- Khăn cảm nhận được tay nhưng không đẩy ngược lại tay. Khi bật chiều ngược lại, cánh tay nhẹ này bị văng hoặc mô phỏng hỏng.
- Tay được bù trọng lực, khác với các task còn lại.
- Bộ ghép solver không có cảm biến va chạm, nên hai tay chạm nhau không kết thúc episode.

## Cài đặt

Cần Linux, Python 3.12, [uv](https://docs.astral.sh/uv/) và GPU NVIDIA. Nếu đã có môi trường Isaac Lab 3.0.0 với Isaac Sim 6.2, kích hoạt nó rồi bỏ qua khối lệnh đầu.

```bash
git clone --depth 1 --branch v3.0.0 https://github.com/isaac-sim/IsaacLab.git ../IsaacLab
(cd ../IsaacLab && uv sync --frozen --python 3.12 --extra isaacsim)
source ../IsaacLab/.venv/bin/activate
```

Chạy ở thư mục gốc của repo này:

```bash
uv pip install -e .
isaaclab list_envs --keyword Mybimanual
```

Lệnh thứ hai phải liệt kê đủ bảy task.

- **Từng cài bản `openarm_isaac_lab` có sẵn các task Mybimanual?** Hai gói đăng ký trùng ID task, nên hãy gỡ bản cũ trước: `uv pip uninstall openarm_isaac_lab`. Bản gốc của Enactic không trùng ID và cài song song được.
- **Lần đầu chạy** `isaaclab train` hoặc `isaaclab play`, terminal hỏi chấp nhận EULA của NVIDIA Omniverse. Hãy trả lời trước khi chạy lệnh ở nền, nếu không lệnh sẽ dừng.

## Train

```bash
isaaclab train --rl_library rsl_rl --task Isaac-Lift-Cube-Mybimanual-v0 --num_envs 4096 physics=newton_mjwarp
```

Đổi `--task` để train task khác. Kết quả ghi vào `logs/rsl_rl/mybimanual_<task>/<ngày_giờ>/`, checkpoint lưu mỗi 50 vòng. Để train tiếp, thêm `--checkpoint <đường dẫn tuyệt đối tới model_*.pt>`; kết quả mới ghi vào một thư mục riêng.

| Task | Số vòng mặc định | VRAM với 4096 môi trường |
| --- | --- | --- |
| Reach | 1500 | khoảng 4 GB |
| Mở ngăn kéo | 400 | khoảng 4 GB |
| Gắp cube | 2000 | khoảng 8 GB |
| Nâng khay | 2200 | khoảng 8 GB |
| Chuyền bóng | 2500 | chưa đo |
| Cube vào hộp | 3000 | khoảng 8 GB |
| Gấp khăn | 3000 | chưa đo |

Trên RTX 3090, reach chạy một mình cần khoảng 35 phút cho đủ 1500 vòng. Các task có vật thể lâu hơn nhiều, tính bằng giờ. Đừng chạy cả bốn task đầu cùng lúc trên card 24 GB: VRAM gần đầy và tổng tốc độ còn giảm.

**Backend vật lý.** `physics=newton_mjwarp` là backend đã dùng để train. `physics=isaacsim_physx` cũng nạp và chạy được năm task đầu, nhưng chưa có policy nào được train hay đánh giá trên đó. Hãy play checkpoint trên đúng backend đã train.

## Xem policy

Repo không kèm checkpoint: hãy train trước, hoặc chép checkpoint có sẵn vào `logs/` (thư mục này không được đưa lên git).

```bash
isaaclab play --rl_library rsl_rl --task Isaac-Open-Drawer-Mybimanual-v0 --num_envs 1 \
  --viz newton physics=newton_mjwarp \
  --checkpoint $PWD/logs/rsl_rl/mybimanual_open_drawer/<ngày_giờ>/model_150.pt
```

- Dùng `--viz newton` để mở nhanh. Với `--viz kit`, lần đầu Isaac Sim phải biên dịch shader, mất vài phút và tốn nhiều RAM.
- Để quay video, cài `uv pip install "moviepy>=1.0.3,<2"` rồi thêm `--video --video_length 300`. Video nằm trong `videos/play/` cạnh checkpoint; quay lại cùng checkpoint sẽ ghi đè.
- Mỗi lần play cũng xuất policy ra `exported/policy.onnx` và `exported/policy.pt` cạnh checkpoint.
- Đừng play trong lúc đang train: hai việc tranh GPU và RAM của nhau.

## Sửa robot

Mô phỏng dùng file USD dựng từ URDF. Sửa URDF hoặc mesh trong [assets/Mybimanual/](src/mybimanual_isaac_lab/tasks/manager_based/manipulation/assets/Mybimanual/) thì dựng lại:

```bash
python scripts/build_usd.py
```

Script không cần Isaac Sim hay GPU, chạy trong vài giây. Nó làm những việc mà bước nhập URDF thông thường không làm:

- gộp các link gắn cứng (động cơ, pin), từ 38 link còn 21 body;
- thay mesh va chạm bằng hull lồi tối đa 64 đỉnh, và thêm miếng đệm phẳng ở ngón vì ngón vát sẽ chỉ chạm vật theo một đường;
- ghép hai ngón trượt với crank theo khớp mimic trong URDF;
- bỏ va chạm giữa các cặp link chồng nhau do thiết kế, ví dụ `wrist_pitch` và bàn tay;
- đặt frame TCP theo quy ước của OpenArm V2.

Gain, giới hạn lực, tư thế đầu và chiều cao bàn nằm trong [assets/mybimanual.py](src/mybimanual_isaac_lab/tasks/manager_based/manipulation/assets/mybimanual.py):

| Khớp | Động cơ | Kp | Kd | Giới hạn lực (Nm) |
| --- | --- | --- | --- | --- |
| `hip_pitch_joint`, `hip_roll_joint` | RS02 | 80 | 5.0 | 17 |
| `knee_joint` | RS00 | 60 | 5.0 | 14 |
| `wrist_pitch_joint` | RS00 | 40 | 2.1 | 14 |
| `hip_yaw_joint` | RS05 | 40 | 1.5 | 5.5 |
| `wrist_roll` | RS05 | 20 | 1.1 | 5.5 |
| `wrist_yaw` | RS05 | 20 | 0.95 | 5.5 |
| `gripper` | – | 5 | 0.45 | 1.0 (hai ngón kẹp khoảng 36 N) |

Kp, armature (0.01) và chiều cao lắp lấy từ mô hình MuJoCo của robot. Kd được giới hạn ở mức 5. Đổi các giá trị này thì phải train lại.

## Quy ước của robot

Tên khớp giữ nguyên như URDF, có dạng `left_...` và `right_...`. Tên theo kiểu chân nhưng là khớp tay: `hip` là vai, `knee` là khuỷu.

| | Mybimanual | OpenArm V2 |
| --- | --- | --- |
| Khuỷu gập | chiều âm (tới −2.3 rad) | chiều dương |
| Gripper | 0 là mở, 1.82 rad là đóng | 0 là đóng |
| Gốc robot | `base_link`, giữa hai vai | chân đế trên sàn |

- **Chiều cao:** mặt bàn 0.75 m, `base_link` 1.10 m. Task ngăn kéo hạ `base_link` xuống 0.626 m để vừa tầm tay nắm.
- **Frame TCP** (`left_tcp`, `right_tcp`): x hướng ra khỏi gripper, y từ ngón phải sang ngón trái, z vuông góc với mặt phẳng ngón.
- **Đối xứng:** tay phải là ảnh gương của tay trái, khớp roll và yaw đổi dấu. Reach, gắp cube, nâng khay, cube vào hộp và gấp khăn dùng tính chất này để nhân đôi dữ liệu train.
- **Vùng mục tiêu** đã tính lại theo tầm với của robot. Mục tiêu reach cách mặt giữa ít nhất 12 cm vì bàn tay rộng 19 cm, hai tay gần hơn sẽ chạm nhau.

## Giới hạn đã biết

- **Chưa thử trên robot thật.** Policy mở ngăn kéo giật mở trong khoảng nửa giây, khớp nhanh nhất tới 14 rad/s; reach tới 12 rad/s khi đổi mục tiêu, cube vào hộp tới 17 rad/s. Cần giới hạn tốc độ, phạt chuyển động giật và train lại trước khi chạy thật.
- **Policy ngăn kéo có thể chỉ móc tay nắm**, không kẹp chặt, vì phần thưởng mở ngăn kéo không bắt buộc phải kẹp. Bản OpenArm gốc cũng vậy.
- **Không bù trọng lực.** Trừ khi bật `gravity_compensation` trong action, policy phải tự giữ tay chống trọng lực. Trên robot thật có bù trọng lực, hành vi sẽ khác.
- **Chuyền bóng khác bản gốc.** OpenArm làm task này trong khung Cell có tường. Ở đây chỉ có bàn, nên luật "bóng không chạm tường" đổi thành "bóng không chạm thân robot".
- **Chỉ hỗ trợ RSL-RL**, chưa có cấu hình cho RL-Games và skrl.

## Cấu trúc repo

| Đường dẫn | Nội dung |
| --- | --- |
| [scripts/build_usd.py](scripts/build_usd.py) | Dựng USD từ URDF |
| [manipulation/](src/mybimanual_isaac_lab/tasks/manager_based/manipulation/) | Mã nguồn các task; các dòng dưới nằm trong thư mục này |
| [assets/mybimanual.py](src/mybimanual_isaac_lab/tasks/manager_based/manipulation/assets/mybimanual.py) | Thông số robot |
| [mybimanual_common.py](src/mybimanual_isaac_lab/tasks/manager_based/manipulation/mybimanual_common.py) | Bàn, gripper, cảm biến va chạm dùng chung |
| [tabletop.py](src/mybimanual_isaac_lab/tasks/manager_based/manipulation/tabletop.py) | Cảnh dùng chung của nâng khay và chuyền bóng |
| [symmetry.py](src/mybimanual_isaac_lab/tasks/manager_based/manipulation/symmetry.py) | Phép đối xứng trái-phải để nhân đôi dữ liệu train |
| `<task>/` | Cảnh, reward và observation; `<task>` là `reach`, `cabinet`, `lift`, `lift_tray`, `handover`, `place`, `fold` |
| `<task>/config/mybimanual/` | Cấu hình robot và PPO của từng task |

## Trích dẫn

Nếu dùng repo này, hãy trích dẫn OpenArm Isaac Lab của Enactic:

```bibtex
@software{enactic_openarm_isaac_lab,
  author  = {{Enactic, Inc.}},
  title   = {{OpenArm Isaac Lab}},
  version = {0.2.0},
  year    = {2026},
  url     = {https://github.com/enactic/openarm_isaac_lab},
  license = {Apache-2.0}
}
```

Các task chạy trên Isaac Lab:

```bibtex
@article{mittal2025isaaclab,
  title   = {Isaac Lab: A GPU-Accelerated Simulation Framework for Multi-Modal Robot Learning},
  author  = {Mittal, Mayank and Roth, Pascal and Tigue, James and Richard, Antoine and others},
  journal = {arXiv preprint arXiv:2511.04831},
  year    = {2025},
  doi     = {10.48550/arXiv.2511.04831}
}
```

## Ghi công

- **[Enactic, Inc.](https://github.com/enactic)**: năm task đầu, phần reward, cấu hình vật lý, đối xứng trái-phải và cấu hình PPO đều dựa trên [OpenArm Isaac Lab](https://github.com/enactic/openarm_isaac_lab). Xem thêm [tài liệu OpenArm](https://docs.openarm.dev/).
- **Cube vào hộp**: [ur7e-pick-place](https://github.com/mgvillafane/ur7e-pick-place) (BSD-3-Clause).
- **Gấp khăn**: [Isaac Lab](https://github.com/isaac-sim/IsaacLab) (BSD-3-Clause), [LeHome Challenge 2026](https://github.com/lehome-official/lehome-challenge) và [lehome_solution](https://github.com/IliaLarchenko/lehome_solution) (Apache-2.0).

[NOTICE](NOTICE) ghi đầy đủ nguồn và những gì đã thay đổi so với bản gốc.

## Giấy phép

[Apache License 2.0](LICENSE.txt). Phần mã từ OpenArm Isaac Lab: Copyright 2025 Enactic, Inc.
