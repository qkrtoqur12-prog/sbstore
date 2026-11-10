"""상품 정체 보존 회귀 테스트: 실제로 문제가 됐던 상품명들이 다른 물건으로 바뀌지 않는지 확인한다.
실행: backend 폴더에서  venv\\Scripts\\python.exe eval_identity.py   (Claude/네이버 API를 실제로 호출한다)
"""
import asyncio
import os
import sys

from dotenv import load_dotenv

load_dotenv()

from app.services.claude_optimizer import ClaudeOptimizer
from app.services.naver_keywordstool import NaverKeywordsTool
from app.services.optimizer import ProductOptimizer

# (원본, 상품명에 있으면 안 되는 말, 키워드에 있으면 안 되는 말)
CASES = [
    ("어린이집 유치원 컬러네임텍 (4색 구성)", ["네임펜", "펜"], ["네임펜", "펜"]),
    ("공업용 캐리어 손잡이", ["여행", "교체", "핸들"], ["여행", "교체"]),
    ("L601 문구사무용 커터기 10개묶음", ["절단기"], ["절단기", "공업"]),
    ("뷔페 푸딩 요거트볼 (10개입)", ["아이스볼"], ["아이스볼", "아이스"]),
    ("화이트 하프 다용도꽂이 트레이 세트", ["쟁반", "서빙"], ["쟁반", "서빙"]),
    ("블랙 철제 다용도꽂이 트레이 세트", ["쟁반", "서빙"], ["쟁반", "서빙"]),
    ("모던오브제", ["도자기"], ["도자기"]),
    ("아크릴박스", [], ["하트", "원형", "사각", "mm", "cm"]),
    ("커튼링", [], ["mm", "cm", "45", "대형", "소형"]),
]


async def main() -> int:
    opt = ProductOptimizer(
        ClaudeOptimizer(),
        NaverKeywordsTool(os.environ["NAVER_CUSTOMER_ID"], os.environ["NAVER_API_KEY"], os.environ["NAVER_SECRET_KEY"]),
    )
    fails = 0
    for original, bad_name, bad_kw in CASES:
        r = await opt.optimize(original)
        name = r["optimized_name"]
        problems = [f"이름에 '{w}'" for w in bad_name if w in name.replace(" ", "")]
        for k in r["keywords"]:
            problems += [f"키워드 '{k['keyword']}'에 '{w}'" for w in bad_kw if w in k["keyword"] and w not in original]
        fails += bool(problems)
        print(f"{'FAIL' if problems else 'ok  '} {original}\n     -> {name}  [{r['name_source']}]")
        print(f"     대안후보: {r['alt_name']} / 기본: {r['base_name']}")
        print(f"     키워드: {', '.join(k['keyword'] for k in r['keywords'][:12])}")
        for p in problems:
            print(f"     !! {p}")
    print(f"\n실패 {fails}/{len(CASES)}")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
