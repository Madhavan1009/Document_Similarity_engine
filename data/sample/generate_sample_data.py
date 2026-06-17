"""
Generate a sample BBC-style knowledge-base corpus.

This script produces data/sample/sample_articles.csv so the whole pipeline can
run end-to-end WITHOUT downloading the real BBC dataset. Each article has a
title and multi-sentence content, and articles within a category share
vocabulary on purpose so Word2Vec / FastText learn useful embeddings and the
similarity engine returns sensible neighbours.

To regenerate:
    python data/sample/generate_sample_data.py
"""

import csv
import os
import random

random.seed(42)

# Each category has a pool of sentences. Articles are built by sampling and
# shuffling these, so domain vocabulary co-occurs often enough for embeddings.
CATEGORY_SENTENCES = {
    "tech": [
        "Users can reset a forgotten password from the account settings page.",
        "To recover login credentials, follow the email verification link sent to your inbox.",
        "The support team recommends enabling two factor authentication for every account.",
        "A new software update improves security and fixes several login bugs.",
        "Engineers released a patch that protects user data from common attacks.",
        "The mobile application now syncs files automatically across all devices.",
        "Developers published an open source library for processing large datasets.",
        "Cloud storage lets teams share documents and back up important files.",
        "The company launched a faster laptop with a longer battery life.",
        "Artificial intelligence helps the search engine understand user queries.",
        "The database migration reduced page load times across the platform.",
        "A firewall blocks unauthorised access to the internal company network.",
    ],
    "business": [
        "The central bank raised interest rates to control rising inflation.",
        "Quarterly profits grew as the retailer expanded into new markets.",
        "Investors welcomed the merger between the two technology firms.",
        "The government announced a budget with new tax cuts for small businesses.",
        "Stock markets rallied after strong employment figures were released.",
        "The startup raised funding to grow its customer base internationally.",
        "Oil prices fell sharply on news of increased global supply.",
        "The company reported record revenue driven by online sales growth.",
        "Shareholders approved the plan to acquire a rival manufacturer.",
        "Economists warned that high inflation could slow consumer spending.",
        "The bank reduced fees to attract more savings account customers.",
        "Exports rose as a weaker currency made local goods cheaper abroad.",
    ],
    "sport": [
        "The striker scored a late goal to win the championship final.",
        "The football club signed a new midfielder in the transfer window.",
        "The tennis player reached the final after a hard fought semfinal match.",
        "The team celebrated promotion to the top division after a strong season.",
        "The coach praised the squad for their defensive performance on the pitch.",
        "The athlete broke the national record in the one hundred metres sprint.",
        "Fans filled the stadium to watch the derby between the two rivals.",
        "The cricket captain led his side to victory with an unbeaten century.",
        "The goalkeeper made several crucial saves to keep a clean sheet.",
        "The manager confirmed the injured player would miss the next match.",
        "The Olympic swimmer won a gold medal in the freestyle relay.",
        "The rugby team secured a bonus point win away from home.",
    ],
    "politics": [
        "The prime minister announced a new policy on healthcare funding.",
        "Members of parliament debated the proposed immigration reform bill.",
        "The opposition criticised the government over rising living costs.",
        "Voters will head to the polls in next month general election.",
        "The minister defended the decision to increase defence spending.",
        "Negotiators reached a trade agreement after months of talks.",
        "The council approved a plan to build new affordable housing.",
        "The president signed the law to protect workers employment rights.",
        "Campaigners called for stronger action on climate change policy.",
        "The committee published a report on public spending and taxation.",
        "The party leader pledged to reform the education system if elected.",
        "Diplomats met to discuss security cooperation between the nations.",
    ],
    "entertainment": [
        "The film won several awards at the international movie festival.",
        "The singer announced a world tour following the album release.",
        "Critics praised the actor performance in the new drama series.",
        "The streaming service added popular shows to its growing library.",
        "The band reunited for a concert celebrating their thirtieth anniversary.",
        "The novel topped the bestseller list within its first week of release.",
        "The director discussed the inspiration behind the science fiction movie.",
        "Millions watched the season finale of the hit television show.",
        "The museum opened a new exhibition of modern abstract art.",
        "The comedian sold out arenas across the country on the latest tour.",
        "The soundtrack featured collaborations with several famous musicians.",
        "The theatre production received glowing reviews from the audience.",
    ],
}

TITLE_TEMPLATES = {
    "tech": ["How to {kw}", "Guide: {kw}", "{kw} explained", "Steps to {kw}"],
    "business": ["Markets: {kw}", "{kw} report", "Business update: {kw}", "{kw} news"],
    "sport": ["Match report: {kw}", "{kw}", "Sport: {kw}", "{kw} roundup"],
    "politics": ["Politics: {kw}", "{kw}", "Government: {kw}", "{kw} latest"],
    "entertainment": ["Review: {kw}", "{kw}", "Arts: {kw}", "{kw} highlights"],
}

TITLE_KEYWORDS = {
    "tech": ["reset your password", "recover login credentials", "software security update",
             "cloud file storage", "the new laptop launch", "the AI search engine"],
    "business": ["interest rates rise", "record quarterly profits", "the technology merger",
                 "the new budget", "stock market rally", "oil prices fall"],
    "sport": ["championship final win", "the new transfer signing", "the tennis final",
              "promotion secured", "record breaking sprint", "the local derby"],
    "politics": ["healthcare funding policy", "immigration reform bill", "the general election",
                 "defence spending plan", "the new trade deal", "affordable housing plan"],
    "entertainment": ["the award winning film", "the world tour announcement", "the new drama series",
                      "the bestselling novel", "the science fiction movie", "the season finale"],
}


def build_article(category):
    pool = CATEGORY_SENTENCES[category]
    n = random.randint(5, 8)
    sentences = random.sample(pool, min(n, len(pool)))
    random.shuffle(sentences)
    content = " ".join(sentences)
    kw = random.choice(TITLE_KEYWORDS[category])
    title = random.choice(TITLE_TEMPLATES[category]).format(kw=kw).capitalize()
    return title, content


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    out_path = os.path.join(here, "sample_articles.csv")

    rows = []
    article_id = 0
    # 50 articles per category -> 250 documents total
    for category in CATEGORY_SENTENCES:
        for _ in range(50):
            title, content = build_article(category)
            rows.append({
                "article_id": article_id,
                "category": category,
                "title": title,
                "content": content,
            })
            article_id += 1

    random.shuffle(rows)
    # Re-number article_id after shuffle so ids are 0..N-1 in file order
    for new_id, row in enumerate(rows):
        row["article_id"] = new_id

    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["article_id", "category", "title", "content"])
        writer.writeheader()
        writer.writerows(rows)

    print(f"Wrote {len(rows)} articles to {out_path}")


if __name__ == "__main__":
    main()
