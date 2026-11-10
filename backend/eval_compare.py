"""차별화/정확도 전후 비교 평가.
  1) 실행:  python eval_compare.py run   <결과.json> [표본수=60] [seed=7]   (Claude/네이버 API 호출)
  2) 판정:  python eval_compare.py judge <결과.json> [<결과2.json> ...]      (Sonnet이 '다른 상품으로 바뀜' 판정 후 요약)
표본은 사람이 고친 사례(name_examples.json)에서 뽑고, 정답 누출을 막기 위해 같은/거의 같은 사례는 예시에서 뺀다.
"""
import asyncio
import json
import os
import random
import sys

os.environ.setdefault("EXAMPLES_EXCLUDE_EXACT", "1")
os.environ.setdefault("EXAMPLES_EXCLUDE_NEAR", "0.8")

from dotenv import load_dotenv

load_dotenv()

from app.services.claude_optimizer import ClaudeOptimizer
from app.services.naver_keywordstool import NaverKeywordsTool
from app.services.optimizer import ProductOptimizer, _only_original_words

# 사용자가 직접 지적한 문제 상품 (항상 포함)
FIXED = [
    "어린이집 유치원 컬러네임텍 (4색 구성)", "공업용 캐리어 손잡이", "L601 문구사무용 커터기 10개묶음",
    "뷔페 푸딩 요거트볼 (10개입)", "화이트 하프 다용도꽂이 트레이 세트", "블랙 철제 다용도꽂이 트레이 세트",
    "모던오브제", "아크릴박스", "커튼링",
]


def sample_names(n: int, seed: int) -> list[str]:
    path = os.path.join(os.path.dirname(__file__), "app", "data", "name_examples.json")
    rows = json.load(open(path, encoding="utf-8"))
    names = sorted({r["original"] for r in rows if r["original"].strip()} - set(FIXED))
    random.Random(seed).shuffle(names)
    return FIXED + names[:n]


async def run(out: str, n: int, seed: int) -> None:
    opt = ProductOptimizer(
        ClaudeOptimizer(),
        NaverKeywordsTool(os.environ["NAVER_CUSTOMER_ID"], os.environ["NAVER_API_KEY"], os.environ["NAVER_SECRET_KEY"]),
    )
    sem = asyncio.Semaphore(3)

    async def one(name: str) -> dict:
        async with sem:
            try:
                r = await opt.optimize(name)
                return {"original": name, "final": r["optimized_name"], "source": r.get("name_source", ""),
                        "keywords": [k["keyword"] for k in r["keywords"]]}
            except Exception as e:
                return {"original": name, "final": "", "source": f"오류: {e}", "keywords": []}

    results = await asyncio.gather(*[one(x) for x in sample_names(n, seed)])
    json.dump(results, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"{len(results)}건 저장: {out}")


JUDGE_PROMPT = """너는 쇼핑몰 상품 분류 검수자다. 각 항목은 [원본 상품명]과 [변경된 상품명]이다.
변경된 상품명이 원본과 '같은 종류의 물건'을 가리키는지 판정하라.
- same: 같은 물건 (띄어쓰기/수식어/동의어/용도 단어 추가 정도)
- different: 다른 종류의 물건이 됨 (커터기 -> 절단기, 요거트볼 -> 아이스볼, 네임텍 -> 네임펜처럼 사는 사람이 받는 물건이 달라짐)
- related: 같은 계열이지만 범위가 좁아지거나 넓어져 다소 다른 물건
설명 없이 JSON 배열 한 줄만 출력: [{"i":번호,"v":"same|related|different"}, ...]"""


async def judge(paths: list[str]) -> None:
    from anthropic import AsyncAnthropic

    client = AsyncAnthropic(api_key=os.environ["ANTHROPIC_API_KEY"], max_retries=5)
    for path in paths:
        rows = json.load(open(path, encoding="utf-8"))
        verdict: dict[int, str] = {}
        for start in range(0, len(rows), 25):
            chunk = rows[start:start + 25]
            lines = "\n".join(f'{start + i}. 원본: {r["original"]} / 변경: {r["final"] or "(없음)"}' for i, r in enumerate(chunk))
            resp = await client.messages.create(model="claude-sonnet-5-5", max_tokens=2000, system=JUDGE_PROMPT,
                                                messages=[{"role": "user", "content": lines}])
            text = "".join(b.text for b in resp.content if b.type == "text").strip()
            text = text[text.index("["): text.rindex("]") + 1]
            for item in json.loads(text):
                verdict[item["i"]] = item["v"]
        valid = [(i, r) for i, r in enumerate(rows) if r["final"]]
        total = len(valid)
        differs = sum(not _only_original_words(r["original"], r["final"]) for _, r in valid)
        diff_ident = [r for i, r in valid if verdict.get(i) == "different"]
        related = sum(verdict.get(i) == "related" for i, _ in valid)
        print(f"\n== {path} (오류 제외 {total}/{len(rows)}건)")
        print(f"차별화(원본에 없는 단어가 들어간 이름): {differs}/{total} = {differs / total:.0%}")
        print(f"다른 상품으로 바뀜: {len(diff_ident)}/{total} = {len(diff_ident) / total:.0%}   범위가 달라짐(related): {related}/{total} = {related / total:.0%}")
        for r in diff_ident:
            print(f"   다른 상품: {r['original']} -> {r['final']}  [{r['source']}]")


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "run":
        asyncio.run(run(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 60, int(sys.argv[4]) if len(sys.argv) > 4 else 7))
    else:
        asyncio.run(judge(sys.argv[2:]))
