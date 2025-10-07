
import os
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
from wordcloud import WordCloud
import pycountry
from dateutil import parser

sns.set(style="whitegrid", context="talk")
plt.rcParams['figure.figsize'] = (12,6)


possible_paths = ["data/netflix_titles.csv","netflix_titles.csv","/mnt/data/netflix_titles.csv"]
for p in possible_paths:
    if Path(p).exists():
        df = pd.read_csv(p)
        print("Loaded:", p)
        break
else:
    raise FileNotFoundError("Couldn't find netflix_titles.csv. Put it in your folder.")

print(df.shape)
print(df.columns)
print(df.head())


df_clean = df.copy()
df_clean.columns = [c.strip().lower().replace(" ", "_") for c in df_clean.columns]

def parse_date(x):
    try:
        return pd.to_datetime(x)
    except:
        return pd.NaT

if 'date_added' in df_clean.columns:
    df_clean['date_added'] = df_clean['date_added'].apply(parse_date)

text_cols = ['director','cast','country','rating','listed_in','description']
for c in text_cols:
    if c in df_clean.columns:
        df_clean[c] = df_clean[c].fillna('').astype(str).str.strip()

if set(['title','type','release_year']).issubset(df_clean.columns):
    df_clean = df_clean.drop_duplicates(subset=['title','type','release_year'])

if 'date_added' in df_clean.columns:
    df_clean['year_added'] = df_clean['date_added'].dt.year
else:
    df_clean['year_added'] = np.nan

if 'release_year' in df_clean.columns:
    df_clean['release_year'] = pd.to_numeric(df_clean['release_year'], errors='coerce')

if 'duration' in df_clean.columns:
    dur = df_clean['duration'].str.extract(r'(?P<number>\d+)\s*(?P<unit>\w+)', expand=True)
    df_clean['duration_minutes'] = pd.to_numeric(dur['number'], errors='coerce')
    df_clean['duration_unit'] = dur['unit'].fillna('')

if 'country' in df_clean.columns:
    df_clean['country'] = df_clean['country'].replace('', np.nan)


if 'listed_in' in df_clean.columns:
    df_clean['genres'] = df_clean['listed_in'].str.split(',').apply(lambda lst: [g.strip() for g in lst] if isinstance(lst, list) else [])
    df_genre = df_clean.explode('genres').reset_index(drop=True)
else:
    df_clean['genres'] = [[]]
    df_genre = df_clean.copy()

if 'country' in df_genre.columns:
    df_genre['countries'] = df_genre['country'].str.split(',').apply(lambda lst: [c.strip() for c in lst] if isinstance(lst, list) else [])
    df_country = df_genre.explode('countries').reset_index(drop=True)
else:
    df_genre['countries'] = [[]]
    df_country = df_genre.copy()


if 'type' in df_clean.columns:
    type_counts = df_clean['type'].value_counts()
    type_counts.plot(kind='bar', rot=0, title='Movies vs TV Shows (count)')
    plt.ylabel('Count')
    plt.show()


if 'year_added' in df_clean.columns:
    yearly = df_clean.dropna(subset=['year_added']).groupby(['year_added','type']).size().reset_index(name='count')
    sns.lineplot(data=yearly, x='year_added', y='count', hue='type', marker='o')
    plt.title('Yearly Additions by Type')
    plt.xlabel('Year Added')
    plt.ylabel('Number Added')
    plt.show()

    cum = yearly.pivot(index='year_added', columns='type', values='count').fillna(0).cumsum()
    cum.plot(kind='area', figsize=(14,6), title='Cumulative count by type (year_added)')
    plt.ylabel('Cumulative count')
    plt.show()


top_genres = df_genre['genres'].value_counts().nlargest(20)
sns.barplot(y=top_genres.index, x=top_genres.values, orient='h')
plt.title("Top Genres (by title count)")
plt.xlabel("Count")
plt.ylabel("Genre")
plt.show()

wc_text = " ".join(df_genre['genres'].dropna().astype(str).tolist())
wordcloud = WordCloud(width=1200, height=400, background_color='white').generate(wc_text)
plt.imshow(wordcloud, interpolation='bilinear')
plt.axis('off')
plt.title("Genres WordCloud")
plt.show()

if 'year_added' in df_genre.columns:
    topN = 8
    topN_genres = df_genre['genres'].value_counts().nlargest(topN).index.tolist()
    gtrend = df_genre[df_genre['genres'].isin(topN_genres)].dropna(subset=['year_added']).groupby(['year_added','genres']).size().reset_index(name='count')
    total_per_year = df_genre.dropna(subset=['year_added']).groupby('year_added').size().reset_index(name='total')
    gtrend = gtrend.merge(total_per_year, on='year_added')
    gtrend['prop'] = gtrend['count'] / gtrend['total']
    sns.lineplot(data=gtrend, x='year_added', y='prop', hue='genres', marker='o')
    plt.title("Genre share over years (top 8)")
    plt.ylabel("Proportion of titles added")
    plt.show()


if 'countries' in df_country.columns:
    top_countries = df_country['countries'].value_counts().nlargest(15)
    sns.barplot(y=top_countries.index, x=top_countries.values)
    plt.title("Top 15 Countries by # Titles")
    plt.xlabel("Count")
    plt.ylabel("Country")
    plt.show()

    if 'year_added' in df_country.columns:
        country_year = df_country.dropna(subset=['year_added']).groupby(['year_added','countries']).size().reset_index(name='count')
        sample_countries = list(top_countries.index[:6])
        country_year_sample = country_year[country_year['countries'].isin(sample_countries)]
        sns.lineplot(data=country_year_sample, x='year_added', y='count', hue='countries', marker='o')
        plt.title("Yearly additions for top countries (sample)")
        plt.show()


if 'rating' in df_clean.columns:
    rating_counts = df_clean['rating'].replace('', np.nan).value_counts().head(20)
    sns.barplot(y=rating_counts.index, x=rating_counts.values)
    plt.title("Top Ratings")
    plt.xlabel("Count")
    plt.ylabel("Rating")
    plt.show()

    if 'type' in df_clean.columns:
        rating_type = df_clean.groupby(['type','rating']).size().reset_index(name='count')
        top_by_type = rating_type.sort_values(['type','count'], ascending=[True, False]).groupby('type').head(10)
        print(top_by_type.head(20))


if 'countries' in df_country.columns and 'genres' in df_country.columns:
    top6_countries = df_country['countries'].value_counts().nlargest(6).index.tolist()
    df_sample = df_country[df_country['countries'].isin(top6_countries)]
    pivot = df_sample.groupby(['countries','genres']).size().reset_index(name='count')
    pivot = pivot.sort_values(['countries','count'], ascending=[True, False]).groupby('countries').head(5)
    print(pivot)

insights = {}
if 'type' in df_clean.columns:
    insights['top_type'] = df_clean['type'].value_counts().idxmax()
insights['top_5_genres'] = df_genre['genres'].value_counts().nlargest(5).to_dict()
insights['top_5_countries'] = df_country['countries'].value_counts().nlargest(5).to_dict()
if 'year_added' in df_clean.columns:
    insights['busiest_year'] = df_clean['year_added'].value_counts().idxmax()
print(insights)

def generate_recommendations(insights):
    recs = []
    if insights.get('top_type') == 'Movie':
        recs.append("Movies dominate — consider investing in more TV series for viewer retention.")
    else:
        recs.append("TV Shows dominate — maintain series growth and explore diverse genres.")
    top_genres = list(insights.get('top_5_genres', {}).keys())
    recs.append(f"Top genres: {', '.join(top_genres)}. Expand less popular but emerging genres.")
    top_countries = list(insights.get('top_5_countries', {}).keys())
    recs.append(f"Top countries: {', '.join(top_countries)}. Explore new regional markets.")
    if insights.get('busiest_year'):
        recs.append(f"Peak addition year: {int(insights['busiest_year'])}. Review strategy from that period for best practices.")
    return recs

recs = generate_recommendations(insights)
for r in recs:
    print("- ", r)
out_dir = Path("output")
out_dir.mkdir(exist_ok=True)
df_clean.to_csv(out_dir / "netflix_cleaned.csv", index=False)
print("Saved cleaned data to output/netflix_cleaned.csv")
plt.figure(figsize=(10,6))
df_clean['type'].value_counts().plot(kind='bar', color='skyblue')
plt.title("Movies vs TV Shows Distribution")
plt.ylabel("Count")
plt.savefig(out_dir / "type_distribution.png", bbox_inches='tight', dpi=150)
plt.close()

def get_country_code(name):
    if pd.isna(name): 
        return None
    try:
        return pycountry.countries.lookup(name).alpha_3
    except:
        try:
            return pycountry.countries.search_fuzzy(name)[0].alpha_3
        except:
            return None

top_countries_df = df_country['countries'].value_counts().reset_index()
top_countries_df.columns = ['country', 'count']
top_countries_df['iso_alpha'] = top_countries_df['country'].apply(get_country_code)
top_countries_df = top_countries_df.dropna(subset=['iso_alpha']).nlargest(50, 'count')

fig = px.choropleth(top_countries_df, locations="iso_alpha", color="count",
                    hover_name="country", title="Top Contributing Countries (Netflix Content)")
fig.show()
