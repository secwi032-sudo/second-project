import requests
from bs4 import BeautifulSoup
import sqlite3
from datetime import datetime
import time
import re

# DB 경로
DB_PATH = "C:/Users/User/OneDrive/Desktop/project/news.db"

# 기사 본문 정제 함수
def clean_text(html):
    soup = BeautifulSoup(html, 'html.parser')
    content_div = soup.select_one('div#dic_area') or soup.select_one('#newsct_article')
    if not content_div:
        return "본문 없음"

    text = content_div.get_text(separator='\n')
    text = re.sub(r'\(?[가-힣]{2,4}\s?(기자|특파원)[\s\S]{0,30}?(=|\.|입니다)', '', text)
    text = re.sub(r'[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+', '', text)

    ad_patterns = [
        r'▶+.*',
        r'ⓒ.*',
        r'\[[^\]]+\]',
        r'※.*',
        r'무단 전재 및 재배포 금지',
        r'본 기사는 .*',
    ]
    for pattern in ad_patterns:
        text = re.sub(pattern, '', text)

    text = '\n'.join([line.strip() for line in text.splitlines() if line.strip() != ''])
    return text.strip()

# DB 저장 함수
def save_to_db(news):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()

    # 언론사 추가 (중복 방지)
    c.execute("INSERT OR IGNORE INTO press (name) VALUES (?)", (news['press'],))
    c.execute("SELECT id FROM press WHERE name = ?", (news['press'],))
    press_id = c.fetchone()[0]

    try:
        c.execute('''
            INSERT INTO news (title, content, date, link, press_id, category, collected_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        ''', (
            news['title'],
            news['content'],
            news['date'],
            news['link'],
            press_id,
            news['category'],
            datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        ))
        conn.commit()
        print(f"저장됨: [{news['press']}] {news['title']}")
    except sqlite3.IntegrityError:
        print(f"⚠️ 중복 스킵됨: {news['link']}")
    finally:
        conn.close()

# 본문 및 날짜, 카테고리 크롤링
def get_article_content(link):
    try:
        res = requests.get(link, headers={"User-Agent": "Mozilla/5.0"})
        html = res.text
        soup = BeautifulSoup(html, "html.parser")

        date_tag = soup.select_one("span.media_end_head_info_datestamp_time") or soup.select_one("span._ARTICLE_DATE_TIME")
        date = date_tag.get("data-date-time", "") if date_tag else datetime.now().strftime('%Y-%m-%d')

        category_tag = soup.select_one("em.media_end_categorize_item") or soup.select_one("a._CATEGORY")
        category = category_tag.get_text(strip=True) if category_tag else "카테고리 없음"

        # 🆕 언론사 이름 HTML에서 직접 추출
        press_tag = soup.select_one(".media_end_head_top_logo img[alt]")
        press = press_tag["alt"].strip() if press_tag and press_tag.has_attr("alt") else "언론사 없음"

        content = clean_text(html)
        return content, date, category, press
    except Exception as e:
        print(f"❌ 본문 파싱 실패: {link} | {e}")
        return "본문 없음", datetime.now().strftime('%Y-%m-%d'), "카테고리 없음", "언론사 없음"

# 메인 크롤링 함수 (네이버 통합 인기뉴스)
def crawl_news():
    print(f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] 뉴스 수집 시작")

    url = "https://news.naver.com/main/ranking/popularMemo.naver"
    res = requests.get(url, headers={"User-Agent": "Mozilla/5.0"})
    soup = BeautifulSoup(res.text, "html.parser")

    news_blocks = soup.select(".rankingnews_list")
    if not news_blocks:
        print("❌ 뉴스 블록을 찾을 수 없습니다.")
        return

    for block in news_blocks:
        articles = block.select("li")[:10]  # 언론사당 최대 10개 기사
        for li in articles:
            a_tag = li.select_one("a")
            if not a_tag or not a_tag.get("href"):
                continue

            link = a_tag.get("href")
            if not link.startswith("http"):
                link = "https://news.naver.com" + link
            title = a_tag.get_text(strip=True)

            content, date, category, press_name = get_article_content(link)

            news = {
                "title": title,
                "content": content,
                "date": date,
                "link": link,
                "press": press_name,
                "category": category
            }

            save_to_db(news)
            time.sleep(1)

# 실행
if __name__ == "__main__":
    crawl_news()

with open("log.txt", "a", encoding="utf-8") as f:
    f.write(f"[{datetime.now()}] 크롤링 완료\n")
