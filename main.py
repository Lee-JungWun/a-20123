from pathlib import Path  # 파일 상단 import에 추가

# 기존 load_raw_data 함수를 아래 두 함수로 교체
def find_diamonds_csv() -> str | None:
    search_roots = [Path(__file__).resolve().parent, Path.cwd()]
    seen = set()
    for root in search_roots:
        if not root.exists():
            continue
        for p in root.rglob("*.csv"):
            resolved = str(p.resolve())
            if resolved in seen:
                continue
            seen.add(resolved)
            if p.name.lower() == "diamonds.csv":
                return resolved
    return None


@st.cache_data
def read_csv_cached(file_path: str, mtime: float) -> pd.DataFrame:
    return pd.read_csv(file_path)


def load_raw_data(file_buffer=None) -> pd.DataFrame:
    if file_buffer is not None:
        return pd.read_csv(file_buffer)
    csv_path = find_diamonds_csv()
    if csv_path is not None:
        return read_csv_cached(csv_path, os.path.getmtime(csv_path))
    return pd.DataFrame()
