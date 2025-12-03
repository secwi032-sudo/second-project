
import sqlite3

DB_PATH = "C:/Users/User/OneDrive/Desktop/project/news.db"

def clear_news_table():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("DELETE FROM news")
    conn.commit()
    conn.close()
    print("✅ news 테이블 데이터 전체 삭제 완료")

if __name__ == "__main__":
    clear_news_table()
