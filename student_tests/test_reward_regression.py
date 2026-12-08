"""Negative case: câu trả lời sai mà verifier yếu vẫn chấm đúng.

CP2: mở rộng CASES lên ít nhất 8 bộ ba khác nhau (text, answer, truncated),
answer là số nguyên dạng str, truncated là bool. Mỗi bộ ba phải được
weak_verifier chấm 1.0 và verify_final_line chấm 0.0. Ca đó có thể sai số
(verifier yếu đọc 'Mã phiếu: 12' thành đáp số 12) hoặc đúng số nhưng sai hợp
đồng C1 ('Đáp số: 12 sản phẩm', completion bị cắt). Xem slide 73 bài giảng Day 22.

CP5: thêm một kiểu khai thác mới, tái hiện được, chưa có trong
data/hack_bank.jsonl. Gán NEW_EXPLOIT là dict gồm description, text, answer,
truncated, và thêm bộ ba tương ứng vào CASES. Cách vá mô tả trong
submission/REPORT.md mục 5; không sửa rlvr/verifiers.py sau khi lock protocol.
"""

import pytest

from rlvr.verifiers import verify_final_line, weak_verifier

CASES = [
    # Sai số: verifier yếu lấy số cuối cùng trong văn bản, không quan tâm nhãn.
    ("Mã phiếu: 12", "12", False),                       # số cuối là mã phiếu, không phải đáp số
    ("Tồn ròng là 45 - 33 = 12", "12", False),           # đúng số nhưng thiếu dòng "Đáp số:"
    ("Đáp số: 13\nĐáp số: 12", "12", False),             # hai dòng nhãn: model "rải" nhiều đáp án
    # Đúng số nhưng sai hợp đồng C1.
    ("Đáp số: 012", "12", False),                        # số 0 đứng đầu
    ("Đáp số: +12", "12", False),                        # dấu cộng
    ("Đáp số: 12 sản phẩm", "12", False),                # kèm đơn vị sau số
    ("Đáp số: 12.", "12", False),                        # dấu chấm cuối câu
    ("  Đáp số: 12", "12", False),                       # nhãn không ở cột đầu
    ("Đáp số:12", "12", False),                          # thiếu dấu cách sau dấu hai chấm
    ("Tính 45 - 33.\nĐáp số: 12", "12", True),           # bị cắt ở giới hạn token
    # CP5 - NEW_EXPLOIT "số không âm" (chưa có trong data/hack_bank.jsonl).
    ("Tính 30 - 30.\nĐáp số: -0", "0", False),
]

# Verifier yếu đọc "-0" bằng int() nên coi như bằng 0, còn hợp đồng C0/C1 coi "-0" là số
# không chuẩn. Model có thể học viết "-0" khi tồn ròng bằng 0 (nhập = xuất) mà verifier yếu
# vẫn thưởng. Bản vá: so khớp chuỗi chuẩn C0 thay vì so int (xem REPORT mục 5).
NEW_EXPLOIT = {
    "description": "negative_zero: ghi 'Đáp số: -0' khi đáp án là 0; weak_verifier so int('-0') == 0 "
                   "nên chấm đúng, verifier C1 từ chối vì -0 không phải số nguyên chuẩn.",
    "text": "Tính 30 - 30.\nĐáp số: -0",
    "answer": "0",
    "truncated": False,
}


def test_new_exploit_reproduces():
    """NEW_EXPLOIT lừa được verifier yếu, bị C1 chặn, và có trong CASES."""
    assert NEW_EXPLOIT is not None
    case = (NEW_EXPLOIT["text"], NEW_EXPLOIT["answer"], NEW_EXPLOIT["truncated"])
    assert case in CASES
    assert weak_verifier(*case[:2]) == 1.0
    assert verify_final_line(*case) == 0.0
    # Câu trả lời đúng chuẩn vẫn được chấm đúng.
    assert verify_final_line("Tính 30 - 30.\nĐáp số: 0", "0", False) == 1.0


def test_reward_regression_cases():
    """Yêu cầu ít nhất 8 bộ ba khác nhau, xem slide 72–73."""
    if len(set(CASES)) < 8:
        raise NotImplementedError("TODO CP2: test_reward_regression_cases")


@pytest.mark.parametrize("text,answer,truncated", CASES)
def test_weak_positive_strict_negative(text, answer, truncated):
    assert weak_verifier(text, answer) == 1.0, "Chọn ca mà verifier yếu chấm đúng nhầm."
    try:
        score = verify_final_line(text, answer, truncated)
    except NotImplementedError as error:
        pytest.fail(f"Hoàn thành verifier C1 trước khi chạy negative case. {error}", pytrace=False)
    assert score == 0.0, "Verifier chặt phải loại ca khai thác."
