import sqlite3

DB_PATH = "C:/Users/User/OneDrive/Desktop/project/news.db"

conn = sqlite3.connect(DB_PATH)
cursor = conn.cursor()

# 언론사 테이블
cursor.execute('''
CREATE TABLE IF NOT EXISTS press (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT UNIQUE
)
''')

# 뉴스 테이블
cursor.execute('''
CREATE TABLE IF NOT EXISTS news (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    title TEXT,
    content TEXT,
    date TEXT,
    link TEXT UNIQUE,
    press_id INTEGER,
    category TEXT,
    collected_at TEXT,
    FOREIGN KEY (press_id) REFERENCES press(id)
)
''')

# 사용자 테이블 (로그인/회원가입)
cursor.execute('''
CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    username TEXT UNIQUE,
    password_hash TEXT,
    full_name TEXT,
    email TEXT,
    created_at TEXT
)
''')

# 사용자 분석 기록 테이블
cursor.execute('''
CREATE TABLE IF NOT EXISTS history (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER,
    input_type TEXT,       -- 'url' 또는 'text'
    input_text TEXT,       -- 사용자가 입력한 URL 또는 뉴스 전문
    result_json TEXT,      -- 분석 결과를 JSON 형태로 저장
    created_at TEXT,
    FOREIGN KEY(user_id) REFERENCES users(id)
)
''')

conn.commit()
conn.close()

print("DB 생성 완료")
