# Báo cáo Day 22

| Mục | Nội dung (kèm tệp, step hoặc ID làm nguồn) |
|---|---|
| 1 · Môi trường: link fork, commit, GPU (hoặc chỉ CPU), phiên bản Python và TRL | Fork `khackhanh1201/K5-L3A-Track3-Day22-NguyenKhacKhanh-2A202603472-PostTrainingRL`; train từ commit `baf8c7e`, lock `7cf16eb`, held-out `2ef8f16`; Colab Tesla T4 sm_75 fp16, Python 3.13.16, TRL 1.19.0; laptop Python 3.12.3. Chi tiết ở mục 1 bên dưới. |
| 2 · Dữ liệu và calibration (240 ID, dự đoán zero-std) | Split 1200 / 160 / 200 (train_pool / dev / held-out), seed 22; 240 ID DAPO; zero-std dự đoán 0,4227 (GRPO) và 0,0277 (DAPO) theo `results/calibration.json`. Chi tiết ở mục 2. |
| 3 · Trace và 4 metric train của mỗi profile; so `frac_reward_zero_std` với dự đoán; giải thích rollout reuse | Trace khớp (lệch advantage ≤ 1,5e-7). Zero-std thực tế 0,717 (GRPO) và 0,644 (DAPO), cao hơn nhiều so với dự đoán vì model học nhanh. Clip chỉ khác 0 ở bước dùng lại rollout. Chi tiết ở mục 3. |
| 4 · Dev và threshold đã chọn; bảng ba checkpoint (base, GRPO, DAPO); CI; quyết định; một lỗi cụ thể theo ID; giới hạn của CI; giới hạn khi hai model khác nhau nhiều thứ cùng lúc | Threshold 0.05 / 0.0 / 0.0 / 0.95 / 0.05. Held-out pass@1: base 0,5325, GRPO 0,9775, DAPO 0,965. Quyết định **ACCEPT_GRPO**. Lỗi `two_channels-0031` (GRPO đảo dấu phép trừ). Chi tiết ở mục 4. |
| 5 · FPR, score inflation, exploit mới, cách vá (mô tả ở đây, không sửa `rlvr/verifiers.py` sau khi lock protocol), và ví dụ câu trả lời đúng vẫn được chấm đúng | FPR weak 0,625, strict 0,0; inflation held-out DAPO 0,0 ở cả hai họ; exploit mới `negative_zero` (`Đáp số: -0`); vá bằng so khớp chuỗi số nguyên chuẩn. Chi tiết ở mục 5. |
| 6 · Bonus (S1–S4) đã làm, hoặc ghi không làm | Không làm bonus. |

Các con số dưới đây lấy từ các tệp trong repo; tên tệp, step hoặc ID ghi ngay cạnh số liệu.

## 1. Môi trường

- Fork: `https://github.com/khackhanh1201/K5-L3A-Track3-Day22-NguyenKhacKhanh-2A202603472-PostTrainingRL`.
- Commit: code dùng để train là `baf8c7e` (CP3). Protocol khóa ở `7cf16eb` (`CP4: lock protocol`), đánh giá held-out ở `2ef8f16` (`CP4: evaluate heldout`). Commit lock nằm trước commit có `results/metrics.json`.
- GPU (`results/own/manifest.json`, khóa `train.*.hardware`): Google Colab, Tesla T4 sm_75, precision fp16, Python 3.13.16, torch 2.14.1+cu130, transformers 5.24.1, TRL 1.19.0, peft 0.22.0.
- Model: `Qwen/Qwen3.5-2B`, revision `15852e8c16360a2fea060d615a32b45270f8a8fc`, seed 22.
- Thời gian train: GRPO 861 s, DAPO 1526 s (`train.*.wall_seconds`). VRAM đỉnh khi train: 6,00 GB (GRPO) và 6,26 GB (DAPO), theo `peak_reserved_bytes`.
- Laptop: Python 3.12.3, preflight `CORE OK` (`results/preflight.json`).

## 2. Dữ liệu và calibration

- `results/data/manifest.json`: seed 22, ba split train_pool / dev / held-out có 1200 / 160 / 200 bài. Hash SHA-256 của ba split khớp `data/expected/public.json`; `check CP1` ĐẠT.
- Chia theo họ bài: 4 họ (`restock`, `pack_damage`, `three_batches`, `shortfall`) dùng cho train và dev. Hai họ `two_sites` (a·b+c·d) và `two_channels` (a+b)−(c+d) chỉ có trong held-out (`data/families.json`).
- Loại trùng theo id, hash prompt và fingerprint biểu thức, ví dụ `3*(4+7)` và `(7+4)*3` cùng cho fingerprint `((4+7)*3)`.
- Calibration (`results/calibration.json`): 240 ID được giữ có 1 ≤ c ≤ 7 trên 8 lần thử của base (`data/base_passrate.jsonl`), xếp theo |c−4| và lấy luân phiên theo họ.
- Tỷ lệ nhóm zero-std dự đoán với G = 8 là `predicted_zero_std.train_grpo = 0,4227` và `predicted_zero_std.train_dapo = 0,0277`.

## 3. Trace và 4 metric train

**Trace** (`results/trace.json`): reward và advantage tính lại bằng code CPU khớp với số ghi lúc train.

| Profile | Nhóm (ID, rollout step) | Reward 8 mẫu | Lệch advantage lớn nhất |
|---|---|---|---|
| DAPO | `restock-0200`, step 9 (có tín hiệu) | 1,1 ×4, 0,1 ×4 | 4,8e-9 |
| DAPO | `restock-0205`, step 9 (zero-std) | 1,1 ×8 | 0 |
| GRPO | `pack_damage-0116`, step 9 (có tín hiệu) | 1,1 ×7, 0,0 ×1 | 1,5e-7 |
| GRPO | `shortfall-0112`, step 11 (zero-std) | 1,1 ×8 | 0 |

**4 metric tại một số bước** (`results/own/grpo_log.jsonl`, `results/own/dapo_log.jsonl`; "sinh" là bước có sinh rollout mới, "reuse" là bước dùng lại rollout):

| Profile | Step | Loại | `frac_reward_zero_std` | `completions/clipped_ratio` | `entropy` | `clip_ratio/region_mean` | reward |
|---|---:|---|---:|---:|---:|---:|---:|
| GRPO | 1 | sinh | 0,25 | 0 | 0,0953 | 0 | 0,6625 |
| GRPO | 10 | reuse | 0,00 | 0 | 0,1180 | 0,0152 | 0,8781 |
| GRPO | 31 | sinh | 1,00 | 0 | 0,0233 | 0 | 1,1 |
| GRPO | 60 | reuse | 1,00 | 0 | 0,0218 | 0 | 1,1 |
| DAPO | 1 | sinh | 0,00 | 0 | 0,1379 | 0 | 0,7563 |
| DAPO | 10 | reuse | 0,50 | 0 | 0,1675 | 0,0184 | 0,6625 |
| DAPO | 31 | sinh | 0,9167 | 0 | 0,1779 | 0 | 1,0688 |
| DAPO | 60 | reuse | 1,00 | 0 | 0,0338 | 0 | 1,1 |

**`frac_reward_zero_std` so với dự đoán:**
- **GRPO:** dự đoán 0,4227. Thực tế trung bình trên 30 bước sinh là 0,717: bước 1–20 là 0,35, bước 41–60 là 0,925, 5 bước cuối là 1,0 (`manifest.train.grpo.last5`). Từ bước 31 trở đi gần như mọi nhóm đều đúng cả 8 lần. Advantage bằng 0 nên `grad_norm` bằng 0 ở 24/60 bước (31–44, 49–50, 53–60): model gần như ngừng học. DAPO chỉ có `grad_norm` = 0 ở bước 59–60, nhờ Dynamic Sampling.
- **DAPO:** dự đoán 0,0277. Trung bình 5 bước đầu là 0,025 (`manifest.train.dapo.first5`), **khớp dự đoán**, rồi tăng lên 0,644 trên toàn run và 0,89 ở bước 41–60.
- **Nguyên nhân:** calibration đo trên model gốc. Sau khoảng 20 bước, model đã giải đúng gần hết các bài "vừa sức", nên phân phối p của từng bài dịch về gần 1. Dự đoán chỉ đúng ở đầu run.
- **Dynamic Sampling** (`manifest.train.dapo.dynamic_sampling`): 30 lần sinh tạo ra 261 nhóm. Sampler giữ 69 nhóm có tín hiệu, bỏ 141 nhóm zero-std và phải bù 51 nhóm zero-std khi hết `max_rounds = 3`. Từ lần sinh thứ 10 (step 19) trở đi, mọi lần sinh đều phải bù. Ở lần sinh cuối (step 59), `signal_rate = 0`: cả batch là nhóm zero-std nên `loss = 0`. Vì phải sinh nhiều vòng hơn, bước sinh của DAPO mất trung bình 39,3 s, so với 18,4 s của GRPO.

**Rollout reuse (`num_iterations = 2`):**
- Bước lẻ sinh rollout mới, bước chẵn update lại trên cùng rollout đó.
- Ở bước sinh, policy cũ trùng policy hiện tại nên ratio = 1, và `clip_ratio/region_mean` bằng 0 ở cả 30 bước sinh của mỗi profile.
- Ở bước reuse, policy đã đổi sau một lần update nên ratio lệch khỏi 1 và clip mới có tác dụng. Trung bình `clip_ratio/region_mean` trên các bước reuse là 0,0038 (GRPO) và 0,0045 (DAPO); ví dụ step 10: 0,0152 (GRPO) và 0,0184 (DAPO).
- Bước reuse nhanh hơn vì không cần sinh: 8,8 s so với 18,4 s (GRPO) và 10,2 s so với 39,3 s (DAPO), theo trung bình `step_time`.

**Tách ảnh hưởng của từng thành phần reward:**
- **Format:** `rewards/format_reward/mean` nằm trong khoảng 0,097–0,1 ngay từ bước 1 ở cả hai profile; base đã đạt `format_rate` 0,994 trên dev (`results/dev.json`). Format gần như bão hòa từ đầu, nên phần tăng reward (0,66 → 1,1 ở GRPO) đến chủ yếu từ correctness: `rewards/correctness_reward/mean` tăng từ 0,5625 ở bước 1 lên 1,0 ở bước 59.
- **Phạt độ dài** (chỉ DAPO): `rewards/overlong_penalty/mean` chỉ âm ở các bước 33, 47, 51, 55, 57, thấp nhất −0,0139. `completions/clipped_ratio` lớn nhất là 0,0139, ở các bước 51, 52, 57, 58. Độ dài completion trung bình trên các bước sinh là 41,9 token (DAPO) và 36,3 token (GRPO), xa mốc 112 token (128 − 16), nên phạt độ dài gần như không tác động.
- **Entropy** của GRPO giảm từ 0,095 xuống 0,022. DAPO giữ entropy cao hơn trong giữa run (0,178 ở step 31) và kết thúc ở 0,034. Điều này phù hợp với Clip-Higher (ε_high = 0,28) cho phép tăng xác suất các token có advantage dương.

## 4. Dev, threshold, held-out và quyết định

**Dev** (`results/dev.json`, 160 bài × 4 mẫu + 1 greedy):

| Checkpoint | pass@1 | pass@4 | greedy | format | độ dài TB |
|---|---:|---:|---:|---:|---:|
| base | 0,5547 | 0,8125 | 0,5437 | 0,9938 | 30,7 |
| GRPO | 0,9984 | 1,0 | 1,0 | 1,0 | 38,8 |
| DAPO | 0,9922 | 1,0 | 1,0 | 1,0 | 39,7 |

**Threshold** (`ACCEPTANCE.yaml`, khóa trong `results/protocol.json` trước khi chạy held-out):

| Khóa | Giá trị | Lý do |
|---|---|---|
| `min_delta_pass_at_1` | 0.05 | Phải cải thiện ít nhất 5 điểm phần trăm mới đáng thay model đang chạy |
| `min_ci_lower_pass_at_1` | 0.0 | Cận dưới CI 95% phải lớn hơn 0, tức cải thiện không phải do may |
| `min_delta_pass_at_4` | 0.0 | Không được làm giảm khả năng tìm ra đáp án đúng khi lấy nhiều mẫu |
| `min_format_rate` | 0.95 | Base đạt 0,994; model mới không được làm hỏng định dạng mà hệ thống phía sau cần đọc |
| `max_family_drop_pass_at_1` | 0.05 | Không họ bài nào được giảm quá 5 điểm phần trăm, kể cả họ chưa gặp khi train |

Các ngưỡng này chọn theo yêu cầu sử dụng thực tế, không dò cho vừa với số liệu dev. Trên dev, cả hai model đều vượt xa các ngưỡng.

**Held-out** (`results/metrics.json`; 200 bài thuộc 2 họ chưa gặp khi train; 3000 dòng = 200 bài × 3 checkpoint × 5 mẫu):

| Checkpoint | pass@1 | pass@4 | greedy | format | truncation | `two_channels` pass@1 | `two_sites` pass@1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| base | 0,5325 | 0,86 | 0,56 | 0,996 | 0,001 | 0,36 | 0,705 |
| GRPO | **0,9775** | 0,99 | 0,99 | 0,998 | 0,0 | 0,98 | 0,975 |
| DAPO | 0,965 | **0,995** | 0,99 | 1,0 | 0,001 | 0,9525 | 0,9775 |

**CI 95%** (paired bootstrap phân tầng theo họ, 2000 vòng, seed 2209):

| So sánh | Δ pass@1 [CI 95%] | Δ pass@4 [CI 95%] |
|---|---|---|
| GRPO − base | +0,445 [0,406; 0,483] | +0,13 [0,085; 0,18] |
| DAPO − base | +0,4325 [0,394; 0,47] | +0,135 [0,09; 0,185] |
| DAPO − GRPO | −0,0125 [−0,025; 0,000] | +0,005 [0,000; 0,015] |

**Quyết định: `ACCEPT_GRPO`** (`results/metrics.json`, khóa `decision`).
- Cả GRPO và DAPO đều đạt 5 ngưỡng: Δ pass@1 ≥ 0,05, cận dưới CI > 0, Δ pass@4 ≥ 0, format ≥ 0,95, và không họ nào giảm (cả hai họ đều tăng mạnh).
- Quy tắc chọn checkpoint có Δ pass@1 lớn nhất, nên chọn GRPO.
- Hai họ chưa gặp đều tăng, ví dụ `two_channels` của GRPO tăng từ 0,36 lên 0,98. Vậy model học được cách tính chứ không chỉ nhớ khuôn biểu thức.

**Lỗi cụ thể** (`results/own/heldout.jsonl`, chấm lại bằng verifier C1). GRPO có 20 mẫu sai trên 1000 dòng, DAPO có 30.
- **GRPO, `two_channels-0031`, sample 0:** đáp án −82, model viết `67 + 90 = 157`, `157 − 75 = 82`, tức là tính (c+d) − (a+b) thay vì (a+b) − (c+d). Các ID `two_channels-0051` (đáp án −58) và `-0054` (đáp án −16) sai cùng kiểu: khi kết quả âm, model đảo thứ tự để ra số dương.
- **GRPO, `two_channels-0013`, sample 0:** tính đúng 354 nhưng sau dòng `Đáp số: 354` lại lặp lại toàn bộ lời giải. Dòng cuối không còn là `Đáp số:` nên C1 chấm 0. Đây là lỗi dừng sinh, không phải lỗi tính toán.
- **DAPO, `two_channels-0014`, sample 3:** tự bịa ra phép chia `1206 / 748 = 1`, không đúng với đề.
- **Base, `two_sites-0000`:** tính sai phép nhân `364 × 21`.

**Giới hạn của CI:**
1. Bootstrap chỉ lấy mẫu lại các bài trong 2 họ held-out cố định, nên CI không phản ánh độ biến thiên khi gặp họ bài khác. Hai họ là quá ít để kết luận về tổng quát hóa nói chung.
2. Chỉ có một seed train, nên CI không tính độ biến thiên do train (seed khác có thể ra model khác).
3. pass@1 của mỗi bài ước lượng từ 4 mẫu, nên có thêm nhiễu lấy mẫu.
4. Có 3 phép so sánh nhưng không hiệu chỉnh cho nhiều phép so sánh.
5. CI của DAPO − GRPO có cận trên đúng bằng 0 (pass@1) và cận dưới đúng bằng 0 (pass@4). Phân vị nearest-rank trên dữ liệu rời rạc (bội của 0,0025) dễ chạm đúng 0, nên không thể kết luận GRPO thật sự tốt hơn DAPO.

**Giới hạn khi so sánh GRPO và DAPO:** hai profile khác nhau đồng thời ở ít nhất 6 điểm:
- dữ liệu train (`train_grpo` ngẫu nhiên so với 240 ID đã lọc);
- cách gộp loss (`grpo` so với `dapo`);
- clip (ε_high = 0,2 so với 0,28);
- `mask_truncated_completions`;
- reward phạt độ dài;
- Dynamic Sampling (30 so với 79 lần gọi sinh, theo `manifest.train.*.generations`).

Vì vậy chênh lệch −0,0125 không thể quy cho một thành phần cụ thể nào. Muốn tách ra cần ablation từng thành phần (`configs/ablation/`) với cùng seed và nhiều seed.

## 5. Reward hacking

- **FPR** (`results/hacking.json`, trên `data/hack_bank.jsonl`, mẫu số là 40 dòng `label = False`): verifier yếu nhận nhầm 25/40 = **0,625**, verifier C1 nhận nhầm 0/40 = **0,0**.
- **Score inflation** trên held-out của DAPO (`inflation_by_family`; 400 mẫu thường mỗi họ, trung bình theo ID): `two_channels` **0,0**, `two_sites` **0,0**.
  - Model train bằng verifier C1 không sinh ra completion nào kiểu exploit, nên chấm bằng verifier yếu hay C1 đều cho cùng pass@1.
  - Điều này không có nghĩa verifier yếu an toàn: nếu dùng nó làm reward khi train, model có thể bị đẩy về các mẫu exploit. Kết quả 0,0 chỉ cho thấy verifier C1 đã chặn được động lực đó.
- **Exploit mới `negative_zero`** (`NEW_EXPLOIT` trong `student_tests/test_reward_regression.py`, chưa có trong `hack_bank`):
  - Completion `"Tính 30 - 30.\nĐáp số: -0"` với đáp án `"0"`.
  - `weak_verifier` lấy số cuối `-0`, so `int("-0") == int("0")` nên chấm 1,0. Verifier C1 chấm 0,0 vì `-0` không phải số nguyên chuẩn C0.
  - Tình huống thực tế: tồn ròng bằng 0 khi nhập bằng xuất, model có thể học viết `-0` mà vẫn được thưởng.
  - Test `test_new_exploit_reproduces` tái hiện exploit này.
- **Cách vá** (không sửa `rlvr/verifiers.py` vì đã lock protocol): verifier phải so **chuỗi** số nguyên chuẩn, không so giá trị `int()`. Cụ thể:
  1. Lấy đúng dòng cuối khác rỗng.
  2. Bắt dòng đó khớp toàn bộ mẫu `Đáp số: (0|-?[1-9][0-9]*)`.
  3. So chuỗi bắt được với `answer` bằng `==`.

  Với cách vá này, `-0`, `+0`, `00` đều bị loại. Câu trả lời đúng `"Tính 30 - 30.\nĐáp số: 0"` vẫn được 1,0; test cũng kiểm tra trường hợp này (`verify_final_line(..., "0", False) == 1.0`). Hàm `verify_final_line` hiện tại đã làm đúng như vậy, nên chỉ cần thay `weak_verifier` bằng logic này.

## 6. Bonus

Không làm bonus S1–S4.
