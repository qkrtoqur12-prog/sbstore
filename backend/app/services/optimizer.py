import re

from app.services.examples import get_store
from app.services.gemini_optimizer import GeminiOptimizer
from app.services.naver_keywordstool import NaverKeywordsTool

MIN_KEYWORDS = 10
REFINE_CANDIDATE_COUNT = 12
# 2차 정제(검색량 높은 동의어로 핵심 단어 교체)는 실데이터 평가에서 오히려 정확도를 떨어뜨려 기본 비활성화.
# (2026-09-30, 사람이 수정한 상품명 80건 비교: 글자유사도 켬 0.51/0.60 -> 끔 0.57/0.66. 카네이션브로치 -> 꽃브로치, 골드링 -> 금반지처럼 넓은 고검색량어로 바꿈)
USE_REFINE = False
# 대신 핵심 명사를 '완전히 같은 물건의 다른 이름'으로 바꾸는 교체를 맨 마지막에 한다.
# 위탁판매라 같은 상품을 여러 판매자가 같은 이름으로 팔기 때문에, 원래 단어보다 검색량이 적더라도
# 실제로 충분히 검색되는 다른 이름이면 바꿔서 상품명이 겹치지 않게 하는 것이 목적 (사용자 결정, 2026-09-30).
# 후보는 1차 호출에서 같이 받고(추가 AI 호출 없음), 교체 여부는 네이버 검색량으로 코드가 판단한다. (예: 스테이플러 -> 호치키스)
# 2026-11-10: 사용자 피드백으로 기본 비활성화. 검색량만 보고 바꾸면 커터기 -> 절단기, 요거트볼 -> 아이스볼, 다용도꽂이 -> 쟁반처럼
# 이름이 비슷하거나 연관된 '다른 물건'으로 가는 사고가 반복됐다(정확도 > 겹치지 않기). 코드로는 같은 물건인지 확인할 방법이 없다.
# 2026-11-30 사용자 판단: 차별화에는 핵심 명사를 같은 물건의 다른 이름으로 '바꾸는' 것이 가장 효과적이다
# (덧붙이기/순서 변경은 검색결과가 같고, 빼기는 같은 묶음에 남을 수 있음). 정체가 깨지던 문제(커터기 -> 절단기)는 안전장치로 막고 다시 켠다:
# AI가 확신한 동의어만, 월 검색량 500 이상, 형태 단어 유지, 범위 변화 없음, 그리고 원래 단어의 연관검색어에 교체어가 실제로 나타날 때만 바꾼다.
USE_SYNONYM_SWAP = True
# 같은 이유로 상위 모델(Sonnet) 재작명도 기본 비활성화 (커튼링 -> 커튼집게 커튼링처럼 다른 물건 단어를 끼워 넣음)
USE_SONNET_DIFFERENTIATE = False
# 2026-11-30 사용자 피드백: 순서만 바꾸거나 뒤에 키워드 하나만 덧붙이면 네이버 검색결과가 같아서 차별화가 안 된다.
# 차별화는 브랜드/불필요한 수식어를 빼고, 검색량 없는 붙여쓴 단어를 쪼개서(알루미늄흡착기 -> 흡착기) 한다.
# 덧붙이기(대안 이름, 연관어 보강)는 효과가 없고 엉뚱한 단어 위험만 있어 기본 끔. 되살리려면 True.
USE_APPEND_DIFFERENTIATION = False
TRIM_STEM_MAX_VOLUME = 20    # 붙여쓴 단어(알루미늄흡착기)의 월 검색량이 이 미만이면 '검색량 없음'으로 보고 앞부분을 뗀다. (네이버는 '< 10'을 PC 5 + 모바일 5 = 10으로 돌려준다)
TRIM_SUFFIX_MIN_VOLUME = 100  # 앞부분을 뗀 나머지(흡착기)는 월 검색량이 이 이상이어야 쓴다
# 일반 용기/형태 단어는 쓰임이 상품마다 달라서(트레이 = 펜트레이/쟁반) 사전적 동의어라도 교체하지 않는다
_GENERIC_CONTAINER_WORDS = {"트레이", "박스", "케이스", "통", "컵", "병", "상자", "바구니", "접시", "그릇", "볼", "용기", "함", "정리함", "보관함"}
# 교체어로 쓰면 안 되는 상표성 단어 (일반명사처럼 쓰이지만 특정 회사 상표)
_BRAND_LIKE_WORDS = {"포스트잇", "대일밴드", "크리넥스", "스카치테이프", "지퍼락", "에어팟", "다이소"}
SWAP_MAX_VERIFY = 2      # 모델 검증은 검색량 높은 후보부터 최대 이만큼만 (건당 약 1원)
SWAP_MIN_VOLUME = 500    # 후보 월 검색량이 500 이상이면 교체 (원래 단어보다 적어도 됨)
ADDED_WORD_MIN_VOLUME = 100  # 원본과 상관없이 덧붙인 단어는 월 검색량이 이 미만이면 뺀다
ALT_NEW_WORD_MIN_VOLUME = 100  # 대안 상품명에 새로 들어간 단어는 월 검색량이 이 이상이어야 쓴다 (실제 검색어여야 고객에게 도달)
# 대안 상품명의 새 단어로 쓰면 안 되는 성능/수량 과장 표현 (원본에 없는데 넣으면 허위 표시가 될 수 있음)
_CLAIM_WORDS = ("초강력", "강력", "대용량", "고급", "최고급", "프리미엄", "특대", "슈퍼", "명품", "고품질")
# 이 형태 단어로 끝나는 명사는 같은 형태 단어로 끝나는 이름으로만 바꾼다 (스틱 -> 롤러, 젓가락 -> 집게 방지)
_FORM_WORDS = ("스틱", "매트", "커버", "롤러", "스테이션", "패드", "젓가락", "집게", "파우치", "브러쉬", "브러시")


def _is_redundant_with_name(keyword: str, name: str) -> bool:
    """keyword가 name(공백제거)의 부분 문자열이면(=name 안에 포함되는 조각이면) 중복으로 간주.
    반대로 keyword가 name보다 길면서 name을 포함하는 경우(예: 아기+옥노리개)는 새 단어가 추가된 것이므로 허용."""
    kw = keyword.replace(" ", "")
    nm = name.replace(" ", "")
    if not kw or not nm:
        return False
    return len(kw) <= len(nm) and kw in nm


def _normalize(name: str) -> str:
    return name.replace(" ", "").lower()


def _narrows_scope(product_name: str, draft: str, refined: str) -> bool:
    """2차 정제가 초안 단어 앞뒤에 원본에 없던 단어를 붙여 범위를 좁혔는지 확인 (예: 걸이 -> 수건걸이).
    프롬프트로 막아도 검색량 높은 롱테일로 바꾸는 경향이 있어 코드로 한 번 더 거른다."""
    original = _normalize(product_name)
    for rt in refined.split():
        for dt in draft.split():
            if len(dt) >= 2 and dt in rt and rt != dt:
                extra = rt.replace(dt, "", 1).lower()
                if extra and extra not in original:
                    return True
    return False


def _only_deletes(draft: str, refined: str) -> bool:
    """2차 정제 결과가 초안에서 글자만 빼낸 것(부분 수열)인지 확인 (예: 나비 한복노리개 -> 한복노리개, 생일왕관 펠트왕관 -> 생일왕관).
    2차 정제의 역할은 핵심 단어 '교체'이지 삭제가 아니라서, 디자인/소재 단어가 빠지는 걸 막는다."""
    d, r = _normalize(draft), _normalize(refined)
    if len(r) >= len(d):
        return False
    it = iter(d)
    return all(ch in it for ch in r)


def _bigrams(s: str) -> set[str]:
    return {s[i:i + 2] for i in range(len(s) - 1)}


_JUNG_SWAP = {1: 5, 5: 1}  # ㅐ <-> ㅔ (위탁 상품명에서 가장 흔한 오타, 예: 템핑스테이션 -> 탬핑스테이션)


def _spelling_variants(word: str, limit: int = 4) -> list[str]:
    """ㅐ/ㅔ를 한 글자씩 바꾼 표기 변형. 오타 표기는 네이버 연관어가 비어 있어 상품 정체를 추측하게 되므로 올바른 표기로도 조회한다."""
    variants = []
    for i, ch in enumerate(word):
        code = ord(ch) - 0xAC00
        if not 0 <= code < 11172:
            continue
        jung = (code // 28) % 21
        if jung in _JUNG_SWAP:
            swapped = chr(0xAC00 + code + (_JUNG_SWAP[jung] - jung) * 28)
            variants.append(word[:i] + swapped + word[i + 1:])
    return variants[:limit]


# 상품 종류가 아니라 구성/수량을 말하는 끝말 (컬러네임텍 (4색 구성) -> 구성이 아니라 컬러네임텍이 핵심 명사)
_TAIL_WORDS = {"구성", "세트", "묶음", "입", "개입", "수량", "종류", "set"}


def _head_noun(product_name: str, skip: tuple | list | set = ()) -> str:
    """상품명의 마지막 한글/영문 단어 = 보통 상품 종류를 나타내는 핵심 명사 (예: 불꽃 핸들바 -> 핸들바).
    괄호 안 설명, 수량(리필8입), 세트/구성 같은 끝말, 범용 수식어(블루), 빼기로 한 단어(skip)는 건너뛴다."""
    plain = re.sub(r"\([^)]*\)", " ", product_name)
    tokens = []
    for t in plain.split():
        if any(ch.isdigit() for ch in t):
            continue  # 리필8입, 10P 같은 수량 표기는 핵심 명사가 아니다 (알파벳/한글만 남기면 '리필입'처럼 깨진다)
        a = "".join(ch for ch in t if ch.isalpha())
        if a and a.lower() not in _TAIL_WORDS and a.lower() not in _GENERIC_WORDS and a.lower() not in skip:
            tokens.append(a)
    return tokens[-1] if tokens else ""


# 키워드에 '원본에 없는' 모양/규격/색을 멋대로 붙인 것을 거른다 (아크릴박스 -> 하트아크릴박스, 커튼링 -> 45mm커튼링)
_SPEC_UNIT = re.compile(r"\d+(\.\d+)?\s*(mm|cm|m|ml|l|g|kg|인치|inch|호|구|단|cc)", re.I)
_SHAPE_WORDS = (
    "하트", "별모양", "원형", "사각", "네모", "동그라미", "타원", "삼각", "육각", "스퀘어", "라운드",
    "대형", "중형", "소형", "초대형", "미니", "슬림", "투명", "블랙", "화이트", "골드", "실버", "핑크", "레드", "블루", "그린",
    "원목", "우드", "철제", "스텐", "플라스틱", "실리콘", "금속", "메탈",
    "도자기", "세라믹", "유리", "나무", "대리석", "가죽", "크리스탈", "아크릴",
    # 폴백/키워드가 원본에 없는데 끼워 넣던 재질·형태 (니트릴 ..., 고체 홈케어 ...). 한 글자 단어는 오탐이 많아 제외
    "니트릴", "라텍스", "고체", "액체", "분말", "스테인리스", "알루미늄", "나일론", "부직포", "스펀지",
)


APPEND_MIN_VOLUME = 300  # 병기 폴백으로 덧붙이는 용도/장소 단어가 들어간 검색어의 최소 월 검색량


def _modifier_to_append(product_name: str, product_type: str, rows: list[dict]) -> str | None:
    """AI가 대안 이름을 못 냈거나 검증에서 탈락해 이름이 원본과 겹칠 때, 코드로 덧붙일 용도/장소/대상 단어를 고른다.
    네이버에서 실제 검색되는 후보 키워드(검색량 높은 순) 중 핵심 명사를 포함하면서 앞뒤에 단어가 붙은 것(책상연필꽂이 등)에서
    그 붙은 말을 가져온다. 단, 상품 정체 설명(product_type)에도 나오는 말만 쓴다 (서빙트레이처럼 엉뚱한 용도가 붙는 걸 막기 위해).
    핵심 명사는 바꾸지 않고 앞에 말만 붙이므로 상품 종류는 유지된다."""
    if not product_type:
        return None
    original = _normalize(product_name)
    type_text = product_type.replace(" ", "").lower()
    # 마지막 단어가 항상 핵심 명사는 아니므로(스텐 이중컵 무광, 휴지통 5L) 뒤에서부터 구별 단어들을 차례로 핵심 명사 후보로 본다
    for head in [w.lower() for w in reversed(_distinctive_words(product_name))]:
        for row in sorted(rows, key=lambda r: r["total"], reverse=True):
            if row["total"] < APPEND_MIN_VOLUME:
                break
            kw = row["keyword"].replace(" ", "").lower()
            if head not in kw or kw == head:
                continue
            leftover = kw.replace(head, "", 1)
            if len(leftover) < 2 or leftover in original or _invents_spec(leftover, product_name):
                continue
            if leftover in type_text:
                return leftover
    return None


def _strip_invented_attrs(product_name: str, name: str) -> str:
    """상품명에 원본에 없는 재질/모양/색 단어가 통째로 붙었으면 뺀다 (모던오브제 -> 도자기 모던오브제, 아크릴박스 -> 투명 아크릴박스).
    원본에 있는 단어는 건드리지 않고, 다 지우면 비는 경우엔 그대로 둔다."""
    original = _normalize(product_name)
    kept = [t for t in name.split() if not (t.lower() not in original and any(w == t.lower() for w in _SHAPE_WORDS))]
    return " ".join(kept) or name


def _invents_spec(keyword: str, product_name: str) -> bool:
    """키워드가 원본 상품명에 없는 규격(숫자+단위)이나 모양/색/소재 단어를 담고 있으면 True"""
    original = _normalize(product_name)
    kw = keyword.replace(" ", "").lower()
    for m in _SPEC_UNIT.finditer(kw):
        if m.group(0).replace(" ", "") not in original:
            return True
    return any(w in kw and w not in original for w in _SHAPE_WORDS)


def _keeps_head(product_name: str, name: str, skip: tuple | list | set = ()) -> bool:
    head = _head_noun(product_name, skip).lower()
    return len(head) < 2 or head in _normalize(name)


# 프롬프트 규칙 2의 "빼도 되는" 범용 수식어. 이 외의 단어는 상품을 구별하는 단어일 수 있다.
_GENERIC_WORDS = {
    "다용도", "다목적", "차량용", "휴대용", "여행용", "스텐", "플라스틱", "pc", "실리콘", "우드",
    "사각", "원형", "접이식", "부착식", "컬러", "칼라", "블랙", "화이트", "투명", "미니", "소형", "심플", "초간단",
    # 실데이터 4,266건에서 사람이 대부분 지운 단어
    "프리미엄", "클래식", "데일리", "클린", "디자인", "다기능", "캐릭터", "빈티지", "인테리어", "포인트",
    "전설의", "착한", "인기", "고급", "국산", "가정용", "일반", "장식용소품", "소품", "장식품", "장난감",
    "도구", "보관", "모양", "diy", "만들기", "택1", "랜덤", "색상랜덤", "디자인랜덤",
    "구성", "구성품", "세트",  # 수량/구성을 말하는 끝말 (컬러네임텍 (4색 구성))
    # 검색에 쓸모없는 감성 수식어/구성 표기 (2026-11-30 사용자 피드백: 귀여운 강아지 도어스토퍼, 변기세정제 본품)
    "귀여운", "예쁜", "이쁜", "사랑스러운", "감성", "본품", "튼튼한", "편리한", "간편한", "실용적인", "트렌디",
}
_QUANTITY = re.compile(r"^\d+(p|ea|개|개입|장|매|쌍|세트|종|구|색|묶음)?$")


def _dropped_words(product_name: str, name: str, allowed: tuple | list | set = ()) -> list[str]:
    """원본에서 빠진 단어 중 범용 수식어/수량이 아닌 것 (예: 벌레자국 스탬프 -> 곤충자국 스탬프 에서 '벌레자국').
    allowed: AI가 브랜드/불필요한 수식어라고 밝히고 코드가 인정한 제거 단어 (_accepted_removals)"""
    nm = _normalize(name)
    words = ["".join(ch for ch in t if ch.isalnum()).lower() for t in product_name.replace("(", " ").replace(")", " ").split()]
    return [w for w in words if len(w) >= 2 and w not in _GENERIC_WORDS and w not in allowed and not _QUANTITY.match(w) and w not in nm]


def _accepted_removals(product_name: str, removed: list | None, product_type: str) -> set[str]:
    """AI가 '브랜드/불필요한 수식어라서 뺐다'고 한 단어 중 코드가 인정하는 것.
    상품 정체 설명(product_type)에 나오는 단어, 핵심 명사, 원본에 없는 단어는 인정하지 않는다
    (브랜드나 '귀여운' 같은 말은 정체 설명에 안 나오지만 '벌레자국' 같은 상품 구별 단어는 나온다)."""
    type_text = _normalize(product_type or "")
    original = _normalize(product_name)
    reported = {"".join(ch for ch in str(r) if ch.isalnum()).lower() for r in (removed or [])[:6]}
    head = _head_noun(product_name, reported).lower()  # 뺀다고 한 단어들을 제외하고 남은 마지막 단어가 핵심 명사
    out = set()
    for w in reported:
        if w.endswith("용") and w not in _GENERIC_WORDS:
            continue  # 공업용/업소용/산업용처럼 용도를 알려주는 말은 뺄 수 없다 (공업용 캐리어 손잡이 -> 캐리어손잡이 방지)
        if len(w) >= 2 and w in original and w != head and head not in w and w not in type_text:
            out.add(w)
    return out


def _same_as_original(product_name: str, name: str) -> bool:
    """띄어쓰기/순서만 바꾼 이름인지 (글자 구성이 원본과 같음). 단어를 뺀 이름은 달라진 것으로 본다."""
    return sorted(_normalize(name)) == sorted(_normalize(product_name))


_QTY_TOKEN = re.compile(r"^(\d+)(p|P|개|개입|EA|ea|매|장|쌍|세트|SET|set|종|구)$")


def _drop_invented_quantity(product_name: str, name: str) -> str:
    """원본에 없는 숫자로 수량을 지어낸 단어를 뺀다 (예: 강아지풀 조화 -> 강아지풀 조화 5P).
    비슷한 상품 사례에 붙은 수량을 따라 쓰는 경우가 있어서 코드로 막는다. 원본의 숫자를 단위만 바꾼 것(10개 -> 10P)은 유지."""
    original_numbers = set(re.findall(r"\d+", product_name))
    kept = [t for t in name.split() if not ((m := _QTY_TOKEN.match(t)) and m.group(1) not in original_numbers)]
    return " ".join(kept) or name


def _words(s: str) -> list[str]:
    return [w for w in ("".join(ch for ch in t if ch.isalnum()) for t in s.replace("(", " ").replace(")", " ").split()) if w]


def _distinctive_words(product_name: str) -> list[str]:
    """원본에서 범용 수식어/수량을 뺀, 상품을 구별하는 단어들 (순서 유지)"""
    return [w for w in _words(product_name)
            if len(w) >= 2 and w.lower() not in _GENERIC_WORDS and not _QUANTITY.match(w.lower())]


def _keep_jong(product_name: str, name: str) -> str:
    """원본의 'N종'(N가지 종류)이 'NP'(N개)로 바뀌면 뜻이 달라지므로 되돌린다 (소품함 2종 세트 -> 소품함 2P 방지)"""
    for n in set(re.findall(r"(\d+)\s*종", product_name)):
        if f"{n}종" not in name:
            name = re.sub(rf"(?<!\d){n}\s*[pP](?![a-zA-Z])", f"{n}종", name)
    return name


def _added_words(product_name: str, name: str) -> list[str]:
    """원본 단어를 하나도 바꾸지 않았는데 원본과 글자가 전혀 안 겹치는 단어가 새로 붙었으면 그 단어들
    (자전거 벨 -> 자전거 따릉 벨, 자동차 창문 해머 -> 자동차 창문 깨는 해머).
    원본 단어를 지우고 다른 말로 바꾼 경우(네일 파일 -> 손톱줄)는 대체어일 수 있어 대상이 아니다.
    사람도 검색어를 일부러 덧붙이므로(튀김방지, 계수기) 실제로 뺄지는 네이버 검색량으로 정한다."""
    nm = _normalize(name)
    if not all(w.lower() in nm for w in _distinctive_words(product_name)):
        return []
    orig_bigrams = _bigrams(_normalize(product_name))
    return [t for t in name.split()
            if len(t) >= 2 and not _QTY_TOKEN.match(t) and not (_bigrams(t.lower()) & orig_bigrams)]


def _only_original_words(product_name: str, name: str) -> bool:
    """띄어쓰기만 바꾸거나 원본 단어를 지우기만 한 이름인지 (= 다른 판매자의 원본 상품명과 사실상 같음)"""
    original = _normalize(product_name)
    return all(w.lower() in original for w in _words(name) if not _QUANTITY.match(w.lower()))


def _common_suffix_len(a: str, b: str) -> int:
    n = 0
    while n < min(len(a), len(b)) and a[-1 - n] == b[-1 - n]:
        n += 1
    return n


class ProductOptimizer:
    def __init__(self, name_generator: GeminiOptimizer, naver: NaverKeywordsTool):
        self.name_generator = name_generator
        self.naver = naver

    async def _build_context(self, product_name: str) -> tuple[str, bool]:
        """LLM이 상품 정체를 착각하지 않도록(예: 포장용 노리개 -> 치발기), 원본 상품명 기준 네이버 연관검색어를 근거로 붙인다.
        - 상품명 전체로 조회한 연관어는 그대로 사용
        - 띄어쓰기 단위 단어로 조회한 연관어는 무관한 고볼륨어가 많아 원본과 글자(2-gram)가 겹치는 것만 사용"""
        whole = product_name.replace(" ", "")
        # 단어 하나씩 조회하면 수식어가 빠져 엉뚱한 상품으로 유도되므로(정원 딸랑이 -> "딸랑이"는 아기용품,
        # 바벨 펜홀더 -> "바벨"은 헬스용품) 인접한 두 단어를 붙인 조합으로만 보조 조회한다 (예: 데스크오거나이저).
        # 괄호/특수문자가 섞이면 '전구색(오렌지색)(5개' 같은 깨진 조회어가 되므로 단어에서 기호를 뗀다
        words = [w for w in ("".join(ch for ch in t if ch.isalnum()) for t in product_name.replace("(", " ").replace(")", " ").split()) if w]
        pairs = [words[i] + words[i + 1] for i in range(len(words) - 1)]
        pairs = [p for p in pairs if p != whole][:4]
        variants = _spelling_variants(whole)
        try:
            all_whole = await self.naver.get_related_keywords([whole] + variants)
            token_rows = await self.naver.get_related_keywords(pairs) if pairs else []
        except Exception:
            return "", True  # 조회 자체가 실패한 경우는 "데이터 없음"으로 단정하지 않음

        spellings = {whole, *variants}
        volume = {r["keyword"]: r["total"] for r in all_whole if r["keyword"] in spellings}
        spelling_note = ""
        best = max(variants, key=lambda v: volume.get(v, 0), default=None)
        if best and volume.get(best, 0) > volume.get(whole, 0):
            spelling_note = (
                f"\n표기 참고: 원본 '{whole}'(검색량 {volume.get(whole, 0)})보다 '{best}'(검색량 {volume[best]}) 표기가 더 많이 검색됩니다. "
                f"오타일 가능성이 높으니 상품명과 키워드에는 '{best}' 표기를 쓰세요. 이 두 표기 외에 새로운 표기(글자를 바꾼 변형)를 만들지 마세요."
            )

        name_bigrams = _bigrams(whole) | {b for v in variants for b in _bigrams(v)}
        whole_rows = [r for r in all_whole if r["keyword"] not in spellings]
        # 네이버 결과는 검색량 순이라 느슨하게 관련된 고볼륨어(쿨링스틱 -> 다리마사지기)가 위로 온다. 원본과 글자가 겹치는 것부터 보여준다.
        whole_rows.sort(key=lambda r: not (_bigrams(r["keyword"]) & name_bigrams))
        rows = whole_rows[:20]
        seen = {r["keyword"] for r in rows} | spellings
        for r in token_rows:
            if len(rows) >= 30:
                break
            if r["keyword"] not in seen and _bigrams(r["keyword"]) & name_bigrams:
                rows.append(r)
                seen.add(r["keyword"])

        # 연관어가 상품명을 쪼갠 조합뿐이면(초간단 링게이지 -> 링게이지블랙, 초간단링게이지) 쓰임새 정보가 없는 것과 같으므로
        # 데이터 없음과 똑같이 핵심 명사 참고 조회를 붙인다 (단 실제 검색어는 있으니 has_data 판정은 유지)
        if rows and all(r["keyword"].lower() in whole.lower() for r in rows):
            head = _head_noun(product_name)
            if len(head) >= 2 and head != whole:
                try:
                    head_rows = [r for r in await self.naver.get_related_keywords([head]) if head in r["keyword"] and r["keyword"] != head][:15]
                except Exception:
                    head_rows = []
                if head_rows:
                    rows_str = ", ".join(f"{r['keyword']}({r['total']})" for r in rows)
                    return (
                        f"{spelling_note}\n네이버 연관검색어(실제 구매자 검색어, 월 검색량): {rows_str}"
                        f"\n참고 - 핵심 명사 '{head}'가 들어간 검색어(수식어가 빠진 결과라 쓰임새 파악용으로만 참고): "
                        + ", ".join(f"{r['keyword']}({r['total']})" for r in head_rows)
                    ), True

        if not rows:
            # 상품명 전체로는 데이터가 없을 때, 핵심 명사만 조회해서 그 명사가 들어간 검색어로 쓰임새를 짐작하게 한다
            # (예: 삐에로 넥카라 -> 강아지넥카라/고양이넥카라 = 반려동물용). 수식어가 빠진 결과라 '참고용'으로만 준다.
            head = _head_noun(product_name)
            head_hint = ""
            if len(head) >= 2 and head != whole:
                try:
                    head_rows = [r for r in await self.naver.get_related_keywords([head]) if head in r["keyword"] and r["keyword"] != head][:15]
                except Exception:
                    head_rows = []
                if head_rows:
                    head_hint = (
                        f"\n참고 - 핵심 명사 '{head}'가 들어간 검색어(수식어가 빠진 결과라 쓰임새 파악용으로만 참고): "
                        + ", ".join(f"{r['keyword']}({r['total']})" for r in head_rows)
                    )
            return (
                f"{spelling_note}\n네이버 연관검색어: (데이터 없음 - 검색 데이터가 거의 없는 생소한 상품입니다. "
                "상품 정체를 추측해서 다른 상품명으로 바꾸지 말고, 원본의 단어를 그대로 포함한 채 표현만 다듬으세요.)" + head_hint
            ), False
        return spelling_note + "\n네이버 연관검색어(실제 구매자 검색어, 월 검색량): " + ", ".join(f"{r['keyword']}({r['total']})" for r in rows), True

    async def _valid_alt_name(self, product_name: str, name: str, alt: str, has_data: bool, check_narrow: bool = True) -> str | None:
        """원본과 겹치지 않게 만든 대안 이름을 쓸 수 있는지 검증: 새 단어가 실제로 검색되고(월 100 이상), 과장 표현이 아니고,
        근거 데이터 없는 추측이 아니어야 한다. check_narrow면 원본에 없는 용도로 범위를 좁힌 것(커피바 드립매트)도 거른다.
        (Sonnet이 낸 이름은 판단이 더 정확해서 범위 좁힘 검사를 끈다 - 코드로는 열쇠자물쇠와 드립매트를 구별 못 함)"""
        alt = _strip_invented_attrs(product_name, _keep_jong(product_name, _drop_invented_quantity(product_name, (alt or "").strip())))
        if not alt or _only_original_words(product_name, alt):
            return None
        # 상품 종류 명사를 바꾸거나 구별 단어를 지운 대안은 다른 물건일 위험이 커서 쓰지 않는다.
        # 이 두 검사를 통과하면 원본 단어를 다 유지한 채 단어를 덧붙인 것이라, 연관검색어가 적은 상품(has_data=False)도 허용한다
        # (덧붙인 단어의 실제 검색량은 아래에서 확인한다)
        if not _keeps_head(product_name, alt) or _dropped_words(product_name, alt):
            return None
        original = _normalize(product_name)
        new_words = [w for w in _words(alt) if w.lower() not in original and not _QUANTITY.match(w.lower())]
        if not new_words or any(c in w for w in new_words for c in _CLAIM_WORDS):
            return None
        orig_words = _words(product_name)
        if any(w in _spelling_variants(o, limit=20) for w in new_words for o in orig_words):
            return None  # 원본 단어의 ㅐ/ㅔ 오타 표기(종이완충재 -> 종이완충제)는 새 단어가 아니다
        # 원본 단어를 한 글자도 안 바꾸고 별도 단어로 덧붙인 경우(스텐 이중컵 -> 스텐 이중컵 스텐머그컵)엔 범위 좁힘 검사가 맞지 않는다
        kept_intact = set(w.lower() for w in _words(product_name) if len(w) >= 2) <= set(w.lower() for w in _words(alt))
        if check_narrow and not kept_intact and _narrows_scope(product_name, name, alt):
            return None
        rows = await self.naver.get_related_keywords(new_words)
        vol = {r["keyword"].lower(): r["total"] for r in rows}
        # 새 단어 중 하나 이상은 실제로 검색되는 말이어야 한다 (조합어 일부는 검색량이 낮을 수 있음: 스티치마커 코마킹핀)
        if not any(vol.get(w.lower(), 0) >= ALT_NEW_WORD_MIN_VOLUME for w in new_words):
            return None
        return alt

    async def _trim_unsearched_compounds(self, name: str) -> str:
        """붙여 쓴 긴 단어의 검색량이 없으면 앞부분을 떼고, 검색되는 뒷부분만 쓴다 (사용자 요구, 2026-11-30).
        알루미늄흡착기2구 -> 흡착기 2구 / 당나귀점착메모지 클립 -> 점착메모지 클립
        한국어는 핵심 명사가 뒤에 오므로 뒷부분을 남기면 상품 종류는 유지된다. 검색량은 네이버 키워드도구로 확인한다(Claude 호출 없음)."""
        tokens = name.split()
        plans: dict[int, tuple[str, str]] = {}
        for i, t in enumerate(tokens):
            m = re.match(r"^([가-힣]{5,})(\d+[가-힣A-Za-z]{0,2})?$", t)
            if m:
                plans[i] = (m.group(1), m.group(2) or "")
        if not plans:
            return name
        plans = dict(list(plans.items())[:3])  # 조회 횟수 제한
        rows = await self.naver.get_related_keywords([stem for stem, _ in plans.values()])
        vol = {r["keyword"].replace(" ", "").lower(): r["total"] for r in rows}
        weak = {i: p for i, p in plans.items() if vol.get(p[0].lower(), 0) < TRIM_STEM_MAX_VOLUME}
        if not weak:
            return name
        suffixes = {i: [stem[k:] for k in range(1, len(stem) - 2)] for i, (stem, _) in weak.items()}  # 3글자 이상 뒷부분, 긴 것부터
        hints = [sfx for lst in suffixes.values() for sfx in lst[:4]]
        rows = await self.naver.get_related_keywords(hints)
        vol.update({r["keyword"].replace(" ", "").lower(): r["total"] for r in rows})
        out = list(tokens)
        for i, (stem, tail) in weak.items():
            best = next((sfx for sfx in suffixes[i][:4] if vol.get(sfx.lower(), 0) >= TRIM_SUFFIX_MIN_VOLUME), None)
            if best:
                out[i] = f"{best} {tail}".strip()
        return " ".join(out)

    async def _swap_to_popular_synonym(self, name: str, candidates: dict, product_name: str = "") -> tuple[str, dict | None]:
        """상품명의 핵심 명사를, AI가 '완전히 같은 물건'이라고 낸 다른 이름 중 검색량이 확실히 높은 것으로 바꾼다.
        예전 2차 정제는 검색량만 보고 넓은 말/다른 물건으로 바꿔 정확도를 떨어뜨렸으므로(카네이션브로치 -> 꽃브로치, 골드링 -> 금반지)
        후보를 AI가 확신하는 동의어로 한정하고, 월 검색량 500 이상 + 형태 단어 유지 + 범위 변화 없음을 모두 만족할 때만 바꾼다.
        (원래 단어보다 검색량이 적어도 바꾼다 - 다른 판매자와 상품명이 겹치지 않게 하는 것이 목적)"""
        core = (candidates.get("core_noun") or "").strip()
        if len(core) < 2 or core not in name or core in _GENERIC_CONTAINER_WORDS:
            return name, None
        other_words = [w for w in name.replace(core, " ").split() if len(w) >= 2]
        alts = []
        for a in candidates.get("same_item_names") or []:
            a = "".join(str(a).split())
            if not a or a in _BRAND_LIKE_WORDS or a == core or a in name or core in a or a in core:
                continue  # 같은 말이거나, 범위를 좁히거나(걸이 -> 수건걸이) 넓히는 말은 제외
            if any(w in a for w in other_words):
                continue  # 상품명의 다른 단어를 품은 말은 중복·범위 변화 (강아지 샤워목줄 -> 강아지 강아지목줄, 멀티탭 거치대 -> 멀티탭 멀티탭정리함)
            if a in _spelling_variants(core):
                continue  # ㅐ/ㅔ 오타 표기(종이완충재 -> 종이완충제)는 검색량이 있어도 상품명으로 쓰지 않는다
            if _common_suffix_len(core, a) >= 2:
                continue  # 물건 종류(뒷부분)는 같고 앞부분만 다르면 세부가 다른 물건 (디폼블럭 -> 나노블럭, 샤워목줄 -> 강아지목줄)
            form = next((f for f in _FORM_WORDS if core.endswith(f)), None)
            if form and not a.endswith(form):
                continue
            alts.append(a)
        if not alts:
            return name, None
        rows = await self.naver.get_related_keywords([core] + alts[:4])
        vol = {r["keyword"]: r["total"] for r in rows}
        core_vol = vol.get(core, 0)
        # 검색량 순으로 후보를 보되, 최종 관문은 별도 모델 검증이다. 네이버 연관성만으로는 캔들워머 -> 캔들홀더 같은 다른 물건을 못 거른다
        # (2026-11-30 16쌍 측정: 연관검색어 조건은 진짜 동의어 8쌍 중 4쌍만 통과시키고 다른 물건 8쌍 중 1쌍을 통과시킴).
        # 검증은 'same'일 때만 통과시키고, 모델이 검증을 지원하지 않거나 실패하면 교체하지 않는다.
        verify = getattr(self.name_generator, "verify_same_item", None)
        if verify is None:
            return name, None
        ranked = [a for a in sorted(alts[:4], key=lambda a: vol.get(a, 0), reverse=True) if vol.get(a, 0) >= SWAP_MIN_VOLUME]
        for best in ranked[:SWAP_MAX_VERIFY]:
            try:
                verdict = await verify(product_name or name, candidates.get("product_type", ""), core, best)
            except Exception:
                return name, None
            if verdict == "same":
                return name.replace(core, best, 1), {"from": core, "to": best, "from_volume": core_vol, "to_volume": vol.get(best, 0)}
        return name, None

    async def optimize(self, product_name: str) -> dict:
        context, has_data = await self._build_context(product_name)
        context += get_store().context(product_name)  # 비슷한 상품의 실제 수정 사례 (없으면 빈 문자열)
        candidates = await self.name_generator.generate_candidates(product_name, context)

        def allowed_for(cand: dict) -> set[str]:
            return _accepted_removals(product_name, cand.get("removed_words"), cand.get("product_type", ""))

        def guessed(name: str, allowed: set[str] = frozenset()) -> bool:
            # 핵심 명사를 바꾸거나(컬러네임텍 -> 컬러네임펜, 모던오브제 -> 도자기 오브제) 원본 단어를 지운 것 = 상품을 추측한 것.
            # 연관검색어가 있어도 막는다: 데이터가 있는 상품에서도 연관어에 끌려 다른 물건으로 간 사례가 반복됐다 (2026-11-10).
            # 근거 데이터가 없을 때는 원본과 글자가 안 겹치는 경우(손가락못 -> 네일팁)도 추측으로 본다.
            return (
                not _keeps_head(product_name, name, allowed)
                or bool(_dropped_words(product_name, name, allowed))  # 벌레자국 스탬프 -> 벌레 스탬프 (브랜드/수식어로 인정된 제거는 제외)
                or (not has_data and not (_bigrams(_normalize(name)) & _bigrams(_normalize(product_name))))
            )

        if guessed(candidates["optimized_name"], allowed_for(candidates)):
            strict_note = (
                f"{context}\n주의: 이전 응답 '{candidates['optimized_name']}'은 원본과 다른 상품으로 바꾼 것입니다. "
                f"원본 단어 {', '.join(_dropped_words(product_name, candidates['optimized_name'])) or _head_noun(product_name)}를 반드시 그대로 포함하세요."
            )
            retried = await self.name_generator.generate_candidates(product_name, strict_note)
            if not guessed(retried["optimized_name"], allowed_for(retried)):
                candidates = retried
            else:
                candidates = {**retried, "optimized_name": product_name}
        # 원본과 똑같은 이름이 나와도 다시 요청하지 않는다: 재요청해도 대부분 그대로라 비용만 늘었고(20건 중 7번, 건당 약 +1원),
        # 다른 판매자와 이름이 겹치지 않게 하는 역할은 맨 마지막의 동의어 교체가 맡는다 (사용자 결정, 2026-09-30)
        optimized_name = _strip_invented_attrs(
            product_name, _keep_jong(product_name, _drop_invented_quantity(product_name, candidates["optimized_name"]))
        )
        # 원본과 상관없이 덧붙인 단어 중 거의 검색되지 않는 말은 뺀다 (자전거 따릉 벨 -> 자전거 벨).
        # 사람도 검색어를 덧붙이므로(계수기, 물기제거) 월 검색량 100 이상이면 남기고, 숫자가 든 규격(23cm, 64G)은 건드리지 않는다.
        added = [w for w in _added_words(product_name, optimized_name) if not any(ch.isdigit() for ch in w)]
        if added:
            try:
                rows = await self.naver.get_related_keywords(["".join(ch for ch in w if ch.isalnum()) for w in added])
                vol = {r["keyword"].lower(): r["total"] for r in rows}
                drop = {w for w in added if vol.get("".join(ch for ch in w if ch.isalnum()).lower(), 0) < ADDED_WORD_MIN_VOLUME}
                optimized_name = " ".join(t for t in optimized_name.split() if t not in drop) or optimized_name
            except Exception:
                pass
        # 붙여 쓴 단어의 검색량이 없으면 앞부분을 뗀다 (알루미늄흡착기2구 -> 흡착기 2구)
        trimmed = False
        try:
            t_name = await self._trim_unsearched_compounds(optimized_name)
            if t_name != optimized_name:
                optimized_name, trimmed = t_name, True
        except Exception:
            pass  # 조회 실패 시 그대로
        candidate_keywords = [kw for kw in candidates["keywords"] if not _invents_spec(kw, product_name)]
        product_type = candidates.get("product_type", "")

        # 네이버 키워드도구는 hint마다 관련성이 느슨한 키워드를 대량으로 반환하므로(수백~수천개),
        # naver_results 전체가 아니라 "LLM이 실제로 제안한 후보 키워드"만 골라서 신뢰도 있는 후보로 사용한다.
        hint_pool = [optimized_name] + candidate_keywords
        naver_results = await self.naver.get_related_keywords(hint_pool)
        volume_by_keyword = {row["keyword"]: row for row in naver_results}

        relevant_candidates = []
        for kw in candidate_keywords:
            key = kw.replace(" ", "")
            if key in volume_by_keyword:
                relevant_candidates.append(volume_by_keyword[key])
        relevant_candidates.sort(key=lambda x: x["total"], reverse=True)

        # 실제 검색량 데이터를 참고해 상품명의 핵심 단어를 더 검색되는 동의어로 교체 시도
        # (관련성 낮은 naver_results 전체가 아니라 LLM이 제안한 후보 키워드 중 상위만 사용)
        top_for_refine = relevant_candidates[:REFINE_CANDIDATE_COUNT]
        if USE_REFINE:
            try:
                refined = await self.name_generator.refine_name(product_name, optimized_name, top_for_refine, product_type)
                # 2차 정제가 원본으로 되돌려 놓았거나, 범위를 좁혔거나(걸이 -> 수건걸이), 단어만 삭제한 경우엔 1차 초안 유지.
                # 원본 근거 데이터가 없는 상품은 검색량 후보도 추측에서 나온 것이라, 원본과 글자가 하나도 안 겹치는 교체도 막는다.
                if (
                    refined and refined.strip()
                    and _normalize(refined) != _normalize(product_name)
                    and not _narrows_scope(product_name, optimized_name, refined)
                    and not _only_deletes(optimized_name, refined)
                    and (has_data or (_bigrams(_normalize(refined)) & _bigrams(_normalize(product_name)) and _keeps_head(product_name, refined) and not _dropped_words(product_name, refined)))
                ):
                    optimized_name = refined.strip()
            except Exception:
                pass  # 개선 실패 시 1차 초안 이름 그대로 사용

        # 다른 판매자와 겹치지 않기가 1순위인데, 띄어쓰기만 바꾸거나 단어를 지우기만 한 이름은 원본과 사실상 같다.
        # 그럴 때는 AI가 같이 낸 '원본에 없는 단어를 넣은 대안 상품명'을 검증해서 쓴다 (2026-10-09 사용자 요구).
        base_name = optimized_name  # 화면/엑셀에 후보로 보여줄 Haiku 기본 이름
        alt_used = False
        if USE_APPEND_DIFFERENTIATION and _only_original_words(product_name, optimized_name):
            alt = await self._valid_alt_name(product_name, optimized_name, candidates.get("alt_name", ""), has_data)
            if alt:
                optimized_name, alt_used = alt, True

        # 대안 이름이 없거나 탈락해서 아직 원본과 겹치면, 코드로 검증된 용도/장소 단어를 앞에 덧붙인다 (핵심 명사는 그대로)
        appended = False
        if USE_APPEND_DIFFERENTIATION and _only_original_words(product_name, optimized_name):
            modifier = _modifier_to_append(product_name, product_type, relevant_candidates)
            if modifier:
                optimized_name, appended = f"{modifier} {optimized_name}", True

        name_swap = None
        if USE_SYNONYM_SWAP and has_data:
            try:
                optimized_name, name_swap = await self._swap_to_popular_synonym(optimized_name, candidates, product_name)
            except Exception:
                pass  # 교체 실패 시 그대로 사용

        # 그래도 원본과 겹치면 상위 모델(Sonnet)에게 겹치지 않는 이름을 한 번 받는다 (해당 상품만 추가 비용)
        differentiated = False
        # 네이버 데이터가 없는 상품도 부른다: Sonnet이 낸 새 단어는 아래에서 실제 검색량으로 검증하므로 추측 위험이 적다
        if USE_SONNET_DIFFERENTIATE and _only_original_words(product_name, optimized_name) and hasattr(self.name_generator, "differentiate_name"):
            try:
                volumes = ", ".join(f"{r['keyword']}({r['total']})" for r in relevant_candidates[:15])
                synonyms = ", ".join(candidates.get("same_item_names") or [])
                evidence = f"{context}\n같은 물건의 다른 이름 후보: {synonyms or '없음'}\n키워드 검색량: {volumes or '없음'}"
                suggestion = await self.name_generator.differentiate_name(product_name, optimized_name, product_type, evidence)
                checked = await self._valid_alt_name(product_name, optimized_name, suggestion, True, check_narrow=False)
                if checked:
                    optimized_name, differentiated = checked, True
            except Exception:
                pass  # 실패하면 지금 이름 그대로

        # 이름이 교체되어 기존 조회 결과에 없을 수 있으므로 실제 검색량 재조회
        if optimized_name.replace(" ", "") not in volume_by_keyword:
            extra = await self.naver.get_related_keywords([optimized_name])
            for row in extra:
                volume_by_keyword[row["keyword"]] = row
                if row["keyword"] not in {r["keyword"] for r in naver_results}:
                    naver_results.append(row)

        verified: list[dict] = []
        seen = set()
        for kw in candidate_keywords:
            key = kw.replace(" ", "")
            if key in volume_by_keyword and key not in seen and not _is_redundant_with_name(kw, optimized_name):
                verified.append(volume_by_keyword[key])
                seen.add(key)

        verified.sort(key=lambda x: x["total"], reverse=True)

        if len(verified) < MIN_KEYWORDS:
            for row in naver_results:
                if row["keyword"] in seen:
                    continue
                if _is_redundant_with_name(row["keyword"], optimized_name) or _invents_spec(row["keyword"], product_name):
                    continue
                verified.append(row)
                seen.add(row["keyword"])
                if len(verified) >= MIN_KEYWORDS:
                    break

        remaining = [
            kw for kw in candidate_keywords
            if kw.replace(" ", "") not in seen and not _is_redundant_with_name(kw, optimized_name)
        ]
        for kw in remaining:
            if len(verified) >= MIN_KEYWORDS:
                break
            verified.append({"keyword": kw, "pc": 0, "mobile": 0, "total": 0})
            seen.add(kw.replace(" ", ""))

        name_volume = volume_by_keyword.get(optimized_name.replace(" ", ""), {"pc": 0, "mobile": 0, "total": 0})

        # 최종 이름이 어느 단계에서 나왔는지 (화면과 엑셀의 별도 칸에 표시 - 상품명 칸과 섞이지 않게)
        if differentiated:
            name_source = "Sonnet 재작명"
        elif alt_used:
            name_source = "대안 이름" + (" → 동의어 교체" if name_swap else "")
        elif appended:
            name_source = "연관어 보강"
        elif name_swap:
            name_source = "기본 이름 → 동의어 교체"
        elif trimmed:
            name_source = "기본 이름 → 검색량 없는 단어 정리"
        else:
            name_source = "기본 이름"
        if _same_as_original(product_name, optimized_name):  # 순서/띄어쓰기만 바꾼 것도 겹침 (뺀 이름은 달라진 것)
            name_source += " (원본과 겹침)"

        return {
            "product_type": product_type,
            "name_source": name_source,
            "base_name": base_name,
            "alt_name": (candidates.get("alt_name") or "").strip(),
            "name_swap": name_swap,  # 검색량 기준으로 핵심 명사를 바꿨다면 그 내역 (없으면 None)
            "alt_used": alt_used,  # 원본과 겹쳐서 AI의 대안 상품명을 썼는지
            "differentiated": differentiated,  # 원본과 겹쳐서 상위 모델(Sonnet)이 다시 지은 이름인지
            "original_name": product_name,
            "optimized_name": optimized_name,
            "optimized_name_pc": name_volume["pc"],
            "optimized_name_mobile": name_volume["mobile"],
            "keywords": verified[:20],
        }
