"""The Vietnamese pack's word lists, all public knowledge: the letters, common surnames, the honorifics written before a
name, and the provincial-level places whose names would otherwise read as a person's (Hà Nội, Cao Bằng, Bà Rịa)."""

_LOWER_EXTRA = "àáảãạăằắẳẵặâầấẩẫậèéẻẽẹêềếểễệìíỉĩịòóỏõọôồốổỗộơờớởỡợùúủũụưừứửữựỳýỷỹỵđ"
LOWER = "a-z" + _LOWER_EXTRA
UPPER = "A-Z" + _LOWER_EXTRA.upper()

SURNAMES: tuple[str, ...] = (
    "Nguyễn", "Trần", "Lê", "Phạm", "Hoàng", "Huỳnh", "Phan", "Vũ", "Võ", "Đặng", "Bùi", "Đỗ", "Hồ", "Ngô", "Dương",
    "Lý", "Đào", "Đoàn", "Vương", "Trịnh", "Đinh", "Lâm", "Phùng", "Mai", "Tô", "Trương", "Hà", "Tạ", "Lương", "Lưu",
    "Cao", "Quách", "Thái", "Châu", "Tăng", "Kiều", "Từ", "La", "Triệu", "Doãn", "Khúc", "Kim", "Mạc", "Nghiêm",
    "Ông", "Quan", "Tống", "Giang", "Lã", "Âu",
)

HONORIFICS: tuple[str, ...] = ("anh", "chị", "ông", "bà", "cô", "chú", "bác", "em", "cháu", "bạn")

# The 63 provincial-level names in use before the 2025 merger, a few of their parts, and both placements of the tone
# mark where both are common (Hòa / Hoà).
PLACES: tuple[str, ...] = (
    "An Giang", "Bà Rịa", "Vũng Tàu", "Bạc Liêu", "Bắc Giang", "Bắc Kạn", "Bắc Ninh", "Bến Tre", "Bình Dương",
    "Bình Định", "Bình Phước", "Bình Thuận", "Cà Mau", "Cao Bằng", "Cần Thơ", "Đà Nẵng", "Đắk Lắk", "Đắk Nông",
    "Điện Biên", "Đồng Nai", "Đồng Tháp", "Gia Lai", "Hà Giang", "Hà Nam", "Hà Nội", "Hà Tĩnh", "Hải Dương",
    "Hải Phòng", "Hậu Giang", "Hòa Bình", "Hoà Bình", "Hưng Yên", "Khánh Hòa", "Khánh Hoà", "Kiên Giang", "Kon Tum",
    "Lai Châu", "Lâm Đồng", "Lạng Sơn", "Lào Cai", "Long An", "Nam Định", "Nghệ An", "Ninh Bình", "Ninh Thuận",
    "Phú Thọ", "Phú Yên", "Quảng Bình", "Quảng Nam", "Quảng Ngãi", "Quảng Ninh", "Quảng Trị", "Sóc Trăng", "Sơn La",
    "Tây Ninh", "Thái Bình", "Thái Nguyên", "Thanh Hóa", "Thanh Hoá", "Thừa Thiên Huế", "Tiền Giang", "Trà Vinh",
    "Tuyên Quang", "Vĩnh Long", "Vĩnh Phúc", "Yên Bái", "Hồ Chí Minh",
)
