"""The Vietnamese pack's masker: ID, tax, account, phone, plate, name and address shapes go; amounts, places and the
placeholders lawyers write (ông A, bà B) stay. Every value here is made up."""

import pytest
from sai_evalset.packs import get_pack


@pytest.fixture(scope="module")
def masker():
    return get_pack("vn-legal").masker()


@pytest.mark.parametrize(("text", "masked"), [
    ("CCCD: 001099012345", "CCCD: <id>"),
    ("MST 0101234567", "MST <id>"),
    ("STK 1903 4567 8901", "STK <account>"),
    ("gọi 0912 345 678 nhé", "gọi <phone> nhé"),
    ("+84 912 345 678", "<phone>"),
    ("biển số 29A-123.45", "biển số <plate>"),
    ("anh Minh hỏi", "anh <name> hỏi"),
    ("ông Nguyễn Văn Thử", "ông <name>"),
    ("số 12 ngõ 34 phố Huế", "<address>"),
    ("Chào éuser@example.com", "Chào é<email>"),
    ("0912345678 đồng ý", "<phone> đồng ý"),
])
def test_vn_masks_shapes(masker, text, masked):
    assert masker.mask(text) == masked


@pytest.mark.parametrize("text", ["phạt 1.000.000.000 đồng", "100000000 VNĐ", "5.000.000đ", "1000000000000 đồng"])
def test_vn_keeps_amounts(masker, text):
    assert masker.mask(text) == text


@pytest.mark.parametrize("text", ["ông A, bà B, công ty X", "Thành phố Hồ Chí Minh", "Hà Nội", "Cao Bằng",
                                  "Bà Rịa - Vũng Tàu", "Khánh Hoà và Khánh Hòa", "tỉnh Thái Bình", "UBND tỉnh Hải Dương",
                                  "Bà Rịa Vũng Tàu", "ở Long An", "Ha Noi", "tinh Thai Binh", "BÀ RỊA VŨNG TÀU",
                                  "ngày 2099-06-01", "31/2099/QH99#d7.k1@2099-01-01", "Nghị định 15/2099/NĐ-CP",
                                  "phạt từ 1.000.000.000 đến 2.000.000.000 đồng", "Quyet Dinh So 123", "CƠ QUAN NHÀ NƯỚC",
                                  "HỒ SƠ ĐỀ NGHỊ", "LÝ DO", "CHÚ Ý", "giảm 50% phí", "A & B"])
def test_vn_keeps_placeholders_and_places(masker, text):
    assert masker.mask(text) == text


@pytest.mark.parametrize(("text", "masked"), [
    ("ông Nguyễn Hải Dương hỏi về thừa kế", "ông <name> hỏi về thừa kế"),
    ("chị Nguyễn Hà Giang hỏi", "chị <name> hỏi"),
    ("anh Trần Thái Bình", "anh <name>"),
    ("bà Lê Thị Hòa Bình", "bà <name>"),
    ("Tôi là Phạm Long An", "Tôi là <name>"),
    ("anh Thái Bình gọi", "anh <name> gọi"),
    ("nhà tôi ở số 12 đường Hải Phòng", "nhà tôi ở <address>"),
    ("số 5 phố Thái Bình", "<address>"),
])
def test_vn_masks_names_and_addresses_that_hold_a_place(masker, text, masked):
    assert masker.mask(text) == masked and not masker.clean(text)


@pytest.mark.parametrize("text", ["gọi +1 415 555 0100", "số 84912345678", "mã BHXH 0123456789",
                                  "sđt cũ 01688123456", "giấy cũ 123456789"])
def test_vn_masks_the_numbers_the_generic_pack_masks(masker, text):
    assert not any(ch.isdigit() for ch in masker.mask(text)), masker.mask(text)


@pytest.mark.parametrize(("text", "masked"), [
    ("toi la Nguyen Van Thu", "toi la <name>"),
    ("ong Nguyen Van Thu hoi", "ong <name> hoi"),
    ("chi Lan hoi", "chi <name> hoi"),
    ("Họ và tên: NGUYỄN VĂN THỬ", "Họ và tên: <name>"),
    ("ÔNG NGUYỄN VĂN THỬ", "ÔNG <name>"),
    ("so 12 ngo 34 pho Hue", "<address>"),
])
def test_vn_masks_unaccented_and_capitalised_names(masker, text, masked):
    assert masker.mask(text) == masked


def test_hide_list():
    masker = get_pack("vn-legal").masker(hide=["Lan Anh"])
    assert masker.mask("chị Lan Anh") == "chị <name>"
    assert masker.mask("lan anh hỏi") == "<name> hỏi"
    assert masker.mask("Lan Anhh") == "Lan Anhh"


def test_hide_list_matches_unaccented_spelling():
    masker = get_pack("vn-legal").masker(hide=["Nguyễn Văn Thử"])
    assert masker.mask("nguyen van thu gửi đơn") == "<name> gửi đơn"


def test_vn_masks_a_name_split_by_a_zero_width_character(masker):
    """M8: a format character between two letters joins them; anywhere else it still parts words."""
    assert masker.mask("ông Ngu" + chr(0x200B) + "yễn Văn Thử hỏi") == "ông <name> hỏi"
    assert "<" not in masker.mask("Hà Nội" + chr(0x200B) + " đẹp")
